"""Training I/O and multi-rank checkpoint contracts."""

import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest

import torch


class TrainingStorageTests(unittest.TestCase):
    def test_validation_gather_chunks_own_their_storage(self):
        from unittest.mock import patch
        from puzuo.evaluate import gather_validation

        logits = torch.arange(30, dtype=torch.float32).reshape(5, 6)
        counts = torch.full((5,), 6)
        targets = logits == 0
        local = ([0, 2, 4, 6, 8], logits, counts, targets)
        group = object()
        received = []

        def gather(payload, destination, *, dst, group):
            self.assertIsNotNone(group)
            self.assertEqual(dst, 0)
            indices, *values = payload
            for value in values:
                self.assertEqual(
                    value.untyped_storage().nbytes(),
                    value.numel() * value.element_size(),
                )
            received.append(indices)
            destination[:] = [payload, None]

        with (
            patch("puzuo.evaluate.VALIDATION_GATHER_BYTES", 220),
            patch("puzuo.evaluate.dist.get_backend", return_value="gloo"),
            patch("puzuo.evaluate.dist.all_reduce"),
            patch("puzuo.evaluate.dist.gather_object", side_effect=gather),
        ):
            parts = gather_validation(local, SimpleNamespace(rank=0, world=2), group)
        self.assertEqual(received, [[0, 2], [4, 6], [8]])
        for expected, actual in zip(
            local[1:], zip(*(part[1:] for part in parts)), strict=True
        ):
            torch.testing.assert_close(torch.cat(actual), expected)

    def test_batch_reads_preserve_repeats_order_and_paired_views(self):
        from puzuo.training.features import FeatureRows

        class Rows:
            joint_units = None
            metadata = [SimpleNamespace(pair_length=i % 2) for i in range(905)]

            def __getitems__(self, indices):
                raise AssertionError("cached batches must not read token rows")

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "features.sqlite3"
            with sqlite3.connect(path) as db:
                db.execute(
                    "CREATE TABLE features(idx, paired, metadata, value, PRIMARY KEY(idx, paired))"
                )
                db.executemany(
                    "INSERT INTO features VALUES (?, ?, ?, ?)",
                    (
                        (
                            i,
                            paired,
                            "{}",
                            torch.tensor(float(i + paired)).numpy().tobytes(),
                        )
                        for i in range(905)
                        for paired in range(1 + i % 2)
                    ),
                )
            features = FeatureRows(Rows(), path, 1, False)
            indices = [900, 1, *range(904, -1, -1), 1]
            rows = features.__getitems__(indices)
            self.assertEqual([r["feature"].item() for r in rows], indices)
            self.assertEqual(
                [
                    r["choice_pair"]["feature"].item()
                    for r in rows
                    if "choice_pair" in r
                ],
                [i + 1 for i in indices if i % 2],
            )
            self.assertEqual(features.__getitems__([]), [])
            with self.assertRaisesRegex(ValueError, "incomplete feature cache"):
                features[905]

    def test_full_memory_preflight_uses_sharded_lower_bound(self):
        from types import SimpleNamespace
        from puzuo.training.sharding import check_full_memory, use_fsdp
        from transformers import Qwen3Config

        cfg = Qwen3Config(
            vocab_size=32,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
        )
        plan = SimpleNamespace(
            profile={"model_type": "qwen3"},
            backbone_config=cfg,
            spec={"components": {"head": {"type": "linear"}}},
        )
        header = {"label_ids": [0, 1]}
        training = {"backbone_tuning": "full", "trainable": "all"}
        with self.assertRaisesRegex(ValueError, "full tuning needs at least"):
            check_full_memory(plan, header, training, (100000, 1))
        check_full_memory(plan, header, training, (100000, 4))
        self.assertTrue(use_fsdp(training, 2))
        self.assertFalse(use_fsdp({**training, "parallelism": "ddp"}, 2))
        with self.assertRaisesRegex(ValueError, "at least two"):
            use_fsdp({**training, "parallelism": "fsdp"}, 1)

    @unittest.skipUnless(torch.cuda.device_count() >= 2, "requires two CUDA ranks")
    def test_parallel_features_match_serial_and_reuse_complete_cache(self):
        from test_inference import save_tiny_qwen3

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_tiny_qwen3(root / "base")
            questions = {
                "q": {"type": "choice", "criteria": {"a": "left", "b": "right"}}
            }
            for split, count in (("train", 12), ("validation", 5)):
                with (root / f"{split}.jsonl").open("w") as stream:
                    for i in range(count):
                        print(
                            json.dumps(
                                {
                                    "state": f"{split} material {i}",
                                    "questions": questions,
                                    "targets": {"q": "a"},
                                }
                            ),
                            file=stream,
                        )
            recipe = root / "model.yaml"
            recipe.write_text(
                json.dumps(
                    {
                        "output": "runs",
                        "backbone": {"path": "base"},
                        "types": ["choice"],
                        "data": {
                            "train": "train.jsonl",
                            "validation": "validation.jsonl",
                            "choice_pair_fraction": 1,
                        },
                        "training": {
                            "trainable": "head",
                            "batch_size": 2,
                            "max_steps": 1,
                            "gradient_accumulation": 1,
                            "eval_steps": 1,
                            "eval_batch_size": 2,
                        },
                    }
                )
            )

            def train(cache, distributed):
                launcher = (
                    [
                        "-m",
                        "torch.distributed.run",
                        "--standalone",
                        "--nproc-per-node=2",
                    ]
                    if distributed
                    else []
                )
                env = {
                    **os.environ,
                    "PUZUO_CACHE": str(root / cache),
                    "OMP_NUM_THREADS": "1",
                }
                result = subprocess.run(
                    [sys.executable, *launcher, "-m", "puzuo", "train", str(recipe)],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=150,
                )
                self.assertEqual(result.returncode, 0, result.stderr[-6000:])
                return Path(result.stdout.strip().splitlines()[-1]), result.stderr

            first, log = train("parallel", True)
            self.assertIn("Extracting frozen readout features on 2 GPUs", log)
            _, log = train("parallel", True)
            self.assertIn("Frozen readout features: reused (train)", log)
            train("serial", False)
            records = []
            for cache in ("parallel", "serial"):
                all_rows = []
                for path in sorted((root / cache / "features").glob("*.sqlite3")):
                    with sqlite3.connect(path) as db:
                        all_rows.append(
                            db.execute(
                                "SELECT * FROM features ORDER BY idx, paired"
                            ).fetchall()
                        )
                records.append(all_rows)
            self.assertEqual(sorted(map(len, records[0])), [5, 24])
            self.assertEqual(records[0], records[1])
            metrics = [
                json.loads(line)
                for line in (first / "logs/metrics.jsonl").read_text().splitlines()
            ]
            (inline,) = [
                row["metrics"]["choice"]
                for row in metrics
                if row["event"] == "validation"
            ]
            external = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "puzuo",
                    "evaluate",
                    str(first),
                    "--device",
                    "cuda:0",
                    "--batch-size",
                    "2",
                ],
                capture_output=True,
                text=True,
                env={**os.environ, "PUZUO_CACHE": str(root / "parallel")},
                timeout=150,
            )
            self.assertEqual(external.returncode, 0, external.stderr[-6000:])
            expected = json.loads(external.stdout)["metrics"]["choice"]
            self.assertEqual(inline["count"], 5)
            self.assertEqual(
                expected.keys() - inline.keys(),
                {"confidence_coverage", "by_option_count"},
            )
            self.assertLessEqual(inline.keys(), expected.keys())
            for key in ("accuracy", "nll", "brier", "f1", "ece", "weighted_f1"):
                self.assertAlmostEqual(inline[key], expected[key], delta=1e-4)
            self.assertEqual(inline["confusion"], expected["confusion"])

    def test_background_checkpoint_requires_compute_to_overlap_write(self):
        from puzuo.training.sharding import checkpoint_can_overlap

        snapshot = 12 * 2**30
        self.assertFalse(checkpoint_can_overlap(2, snapshot, None))
        self.assertTrue(checkpoint_can_overlap(15, snapshot, None))
        self.assertFalse(checkpoint_can_overlap(15, snapshot, 40))
        self.assertTrue(checkpoint_can_overlap(25, snapshot, 40))

    @unittest.skipUnless(torch.cuda.device_count() >= 2, "requires two CUDA ranks")
    def test_fsdp_checkpoint_resume_evaluation_and_standalone_export(self):
        from torch.distributed.checkpoint.format_utils import dcp_to_torch_save
        from test_inference import load_checked_int8_export, save_tiny_qwen3
        from puzuo.inference import DecisionModel

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_tiny_qwen3(root / "base")
            questions = {
                "q": {"type": "choice", "criteria": {"a": "left", "b": "right"}}
            }
            for split in ("train", "validation", "calibration"):
                with (root / f"{split}.jsonl").open("w") as stream:
                    for i in range(8 if split == "train" else 3):
                        print(
                            json.dumps(
                                {
                                    "state": f"{split} {i}",
                                    "questions": questions,
                                    "targets": {"q": "a" if i % 2 else "b"},
                                }
                            ),
                            file=stream,
                        )
            recipe = root / "model.yaml"
            recipe.write_text(
                json.dumps(
                    {
                        "name": "full",
                        "output": "runs",
                        "backbone": {"path": "base"},
                        "types": ["choice"],
                        "data": {
                            s: s + ".jsonl"
                            for s in ("train", "validation", "calibration")
                        },
                        "training": {
                            "backbone_tuning": "full",
                            "batch_size": 1,
                            "gradient_accumulation": 2,
                            "max_steps": 2,
                            "save_steps": 1,
                            "save_total_limit": 2,
                            "eval_steps": 1,
                            "export_on_finish": True,
                            "optimize_for": "balanced",
                            "attention_backend": "sdpa",
                        },
                    }
                )
            )
            env = {
                **os.environ,
                "PUZUO_CACHE": str(root / "cache"),
                "OMP_NUM_THREADS": "1",
            }

            def run(args, distributed=False):
                launcher = (
                    [
                        "-m",
                        "torch.distributed.run",
                        "--standalone",
                        "--nproc-per-node=2",
                    ]
                    if distributed
                    else []
                )
                result = subprocess.run(
                    [sys.executable, *launcher, "-m", "puzuo", *map(str, args)],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=150,
                )
                self.assertEqual(result.returncode, 0, result.stderr[-6000:])
                return result.stdout

            run(["train", recipe], distributed=True)
            first, resumed = (root / "runs" / v for v in ("v1", "v2"))
            summary = json.loads(
                (first / "logs/metrics.jsonl").read_text().splitlines()[-1]
            )
            events = [
                json.loads(line)
                for line in (first / "logs/events.jsonl").read_text().splitlines()
            ]
            self.assertEqual(
                [e["step"] for e in events if e["event"] == "checkpoint_saved"], [1, 2]
            )
            self.assertEqual(events[-1]["event"], "run_completed")
            for event in (e for e in events if e["event"] == "train"):
                self.assertGreater(event["allocated_bytes"], 0)
                self.assertGreaterEqual(event["grad_norm"], 0)
            self.assertEqual(len(summary["peak_allocated_bytes_by_rank"]), 2)
            self.assertEqual(
                summary["peak_allocated_bytes"],
                summary["peak_allocated_bytes_by_rank"][0],
            )
            from puzuo.training.sharding import host_memory_available

            if (
                torch.distributed.is_gloo_available()
                and host_memory_available() > 2**30 + 2**20
            ):
                self.assertIn(
                    "Writing sharded checkpoint in background",
                    (first / "logs/train.log").read_text(),
                )
            if torch.cuda.is_bf16_supported():
                self.assertIn(
                    "BF16 parameter gathering, FP32 gradient reduction",
                    (first / "logs/train.log").read_text(),
                )
            run(
                [
                    "train",
                    "--resume",
                    first / "checkpoints/step-00000001",
                    "--max-steps",
                    "2",
                ],
                distributed=True,
            )
            states = []
            for version in (first, resumed):
                shard_dir = version / "checkpoints/step-00000002/shards"
                self.assertGreaterEqual(len(list(shard_dir.glob("*.distcp"))), 2)
                local = root / "weights.pt"
                dcp_to_torch_save(shard_dir, local)
                states.append(torch.load(local, map_location="cpu", weights_only=True))
            a, b = states
            torch.testing.assert_close(a["model"], b["model"])
            torch.testing.assert_close(a["optimizer"]["state"], b["optimizer"]["state"])
            self.assertEqual(
                a["optimizer"]["param_groups"], b["optimizer"]["param_groups"]
            )
            predictions = root / "predictions.jsonl"
            run(
                [
                    "evaluate",
                    resumed,
                    "--split",
                    "validation",
                    "--device",
                    "cpu",
                    "--predictions",
                    predictions,
                ]
            )
            request = {"state": "validation 0", "questions": questions}
            answer = DecisionModel(resumed / "export", device="cpu").predict(request)[
                "answers"
            ]["q"]
            expected = json.loads(predictions.read_text().splitlines()[0])[
                "probabilities"
            ]
            for key, probability in expected.items():
                self.assertAlmostEqual(
                    answer["probabilities"][key], probability, places=5
                )
            run(["export", resumed, "--device", "cuda:0", "--quantization", "int8"])
            checkpoint_head = {
                k.removeprefix("head."): v
                for k, v in b["model"].items()
                if k.startswith("head.")
            }
            quantized = load_checked_int8_export(
                resumed / "export-int8", checkpoint_head
            )
            probabilities = quantized.predict(request)["answers"]["q"]["probabilities"]
            self.assertEqual(probabilities.keys(), expected.keys())
            self.assertTrue(all(0 <= p <= 1 for p in probabilities.values()))
            self.assertAlmostEqual(sum(probabilities.values()), 1, places=5)
            # A partial copy must not be advertised as resumable.
            shard_dir = resumed / "checkpoints/step-00000002/shards"
            next(shard_dir.glob("*.distcp")).unlink()
            info = json.loads(run(["runs", "show", resumed, "--json"]))
            self.assertFalse(info["resumable"])
            self.assertEqual(info["last_training_step"]["step"], 2)


class BranchShardingTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.device_count() >= 2, "requires two CUDA ranks")
    def test_routed_lora_offload_and_native_launch(self):
        from test_inference import save_tiny_qwen3
        from puzuo.inference import DecisionModel

        source = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as temp:
            root = Path(temp)
            save_tiny_qwen3(root / "base")
            recipe = root / "model.yaml"
            recipe.write_text(
                json.dumps(
                    {
                        "name": "branches",
                        "backbone": {"path": "base"},
                        "output": "runs",
                        "data": {"train": str(source / "data/example/train.jsonl")},
                        "tuner": {
                            "name": "lora",
                            "rank": 4,
                            "target_modules": ["q_proj", "v_proj"],
                        },
                        "features": {"layers": [-1]},
                        "projector": [{"name": "linear", "output_size": 24}, "rmsnorm"],
                        "heads": {
                            "choice": "mlp",
                            "score": "ordinal",
                            "noul": "linear",
                        },
                        "task_losses": {"choice": "focal"},
                        "training": {
                            "batch_size": 1,
                            "gradient_accumulation": 1,
                            "save_steps": 1,
                        },
                        "distributed": {
                            "strategy": "fsdp",
                            "devices": [0, 1],
                            "cpu_offload": True,
                        },
                    }
                )
            )

            def cli(*args):
                result = subprocess.run(
                    [sys.executable, "-m", "puzuo", *map(str, args)],
                    env={
                        **os.environ,
                        "PUZUO_CACHE": str(root / "cache"),
                        "OMP_NUM_THREADS": "1",
                    },
                    capture_output=True,
                    text=True,
                    timeout=180,
                )
                self.assertEqual(result.returncode, 0, result.stderr[-4000:])
                return Path(result.stdout.strip())

            first = cli("train", recipe, "--max-steps", 1)
            second = cli("train", "--resume", first, "--gpus", "0,1", "--max-steps", 3)
            self.assertTrue(
                (second / "checkpoints/step-00000003/shards/.metadata").is_file()
            )
            cli("export", second, "--device", "cpu")
            request = json.loads((source / "recipes/example/request.json").read_text())
            output = DecisionModel(second / "export", device="cpu").predict(request)
            self.assertEqual(set(output["answers"]), set(request["questions"]))


class OptionalAccelerationTests(unittest.TestCase):
    def roundtrip(self, project, *, devices, export_device):
        from test_inference import save_tiny_qwen3
        from puzuo.workflow import train, export, load_model

        source = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as temp:
            root = Path(temp)
            save_tiny_qwen3(root / "base")
            recipe = root / "model.yaml"
            recipe.write_text(
                json.dumps(
                    {
                        "name": "accelerated",
                        "backbone": {"path": "base"},
                        "output": "runs",
                        "data": {"train": str(source / "data/example/train.jsonl")},
                        "training": {"gradient_accumulation": 2},
                        **project,
                    }
                )
            )
            from unittest.mock import patch

            with patch.dict(os.environ, {"PUZUO_CACHE": str(root / "cache")}):
                first = train(recipe, gpus=devices, max_steps=1, save_steps=1)
                resumed = train(resume=first, gpus=devices, max_steps=2, save_steps=1)
                bundle = export(resumed, device=export_device)
                request = json.loads(
                    (source / "recipes/example/request.json").read_text()
                )
                answers = load_model(bundle, device="cpu").predict(request)["answers"]
                self.assertEqual(set(answers), set(request["questions"]))

    @unittest.skipUnless(torch.cuda.device_count() >= 2, "requires two CUDA ranks")
    def test_deepspeed_zero(self):
        from importlib.util import find_spec

        if not find_spec("deepspeed"):
            self.skipTest("install puzuo[deepspeed]")
        for stage in (1, 2, 3):
            with self.subTest(stage=stage):
                self.roundtrip(
                    {
                        "distributed": {"strategy": "deepspeed", "zero_stage": stage},
                        "training": {"gradient_accumulation": 2, "eval_steps": 1},
                        "data": {
                            k: str(
                                Path(__file__).resolve().parents[1]
                                / "data/example"
                                / f"{k}.jsonl"
                            )
                            for k in ("train", "validation")
                        },
                    },
                    devices=[0, 1],
                    export_device="cpu",
                )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_low_bit_resume(self):
        from importlib.util import find_spec

        if not find_spec("bitsandbytes"):
            self.skipTest("install puzuo[lowbit]")
        self.roundtrip(
            {
                "tuner": {
                    "name": "qlora",
                    "rank": 4,
                    "target_modules": ["q_proj", "v_proj"],
                },
                "optimizer": "adamw8bit",
            },
            devices=[0],
            export_device="cuda:0",
        )
