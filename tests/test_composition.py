"""Composition invariants with small, local, deterministic checkpoints."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import yaml

from puzuo.cli.launch import launch, visible_devices
from puzuo.recipe.distributed import gpu_indices
from puzuo.recipe.model_directory import load_model
from puzuo.core.catalog import using_components
from puzuo.core.tuning import Lifecycle
from puzuo.workflow import check
from test_inference import save_tiny_qwen3


class LaunchTests(unittest.TestCase):
    def test_recipe_learning_rates_round_trip_without_rounding(self):
        from puzuo.recipe.configuration import definition
        from puzuo.recipe.formatting import recipe_yaml
        from puzuo.sweeps.planning import recipe_bytes

        raw = {
            "name": "1e-4",
            "optimizer": {"lr": 0.0001, "weight_decay": 0.0001},
            "tuner": {"lr_pattern": {"q_proj": 0.00008}, "plus_lr_ratio": 1.5},
            "training": {
                "lora_lr": 0.00005,
                "head_lr": 0.00012345678901234567,
                "backbone_lr": 0.00001,
                "parameter_groups": {"heads.choice": {"learning_rate": 0.0002}},
                "warmup_ratio": 0.1,
            },
            "combinations": {"training.head_lr": [0.0001, 0.0003]},
        }
        text = recipe_yaml(raw)
        for field in (
            "lr: 1e-4",
            "weight_decay: 0.0001",
            "q_proj: 8e-5",
            "plus_lr_ratio: 1.5",
            "lora_lr: 5e-5",
            "backbone_lr: 1e-5",
            "learning_rate: 2e-4",
            "warmup_ratio: 0.1",
            "- 3e-4",
        ):
            self.assertIn(field, text)
        self.assertNotIn("!!float", text)
        self.assertEqual(definition("recipe", content=text.encode()), raw)
        self.assertEqual(recipe_bytes(raw), text.encode())
        self.assertIn("lr: 0.0001", yaml.safe_dump(raw))

    def test_overrides_preserve_numeric_types_and_reject_lost_edits(self):
        from puzuo.recipe.configuration import definition
        from puzuo.recipe.pipeline import overrides

        document = b'head_lr: 1e-5\nname: "1e-5"\nvalues: [1.25E3, -2e-4]'
        self.assertEqual(
            definition("recipe", content=document),
            {
                "head_lr": 1e-5,
                "name": "1e-5",
                "values": [1250.0, -0.0002],
            },
        )
        items = ['training={"head_lr":1e-5}', "training.epochs=2"]
        expected = {"training": {"head_lr": 1e-5, "epochs": 2}}
        self.assertEqual(overrides(items), expected)
        flat = overrides(items, flat=True)
        self.assertEqual(
            overrides([key + "=" + json.dumps(value) for key, value in flat.items()]),
            expected,
        )
        for pair in (
            ["training.epochs=2", "training=false"],
            ["training=false", "training.epochs=2"],
        ):
            with self.assertRaisesRegex(ValueError, "inconsistent override"):
                overrides(pair)

    def test_scalar_export_drift_uses_target_units(self):
        from puzuo.artifacts.verification import differences
        from puzuo.recipe.controls import verification

        limits = verification({"max_prediction_drift": 2.5})
        self.assertEqual(limits["max_probability_drift"], 0.05)
        for invalid in (-1, True, float("nan"), float("inf"), "1"):
            with self.assertRaisesRegex(ValueError, "max_prediction_drift"):
                verification({"max_prediction_drift": invalid})
        with self.assertRaisesRegex(ValueError, "max_probability_drift"):
            verification({"max_probability_drift": 2.5})
        with TemporaryDirectory() as folder:
            paths = [Path(folder) / f"{i}.jsonl" for i in range(2)]
            for path, score in zip(paths, (1000.0, 1001.5), strict=True):
                row = dict(
                    source_sha256="sample",
                    line=1,
                    question_id="value",
                    candidate_id=None,
                    type="regression",
                    targets=1000.0,
                    prediction=score,
                )
                path.write_text(json.dumps(row) + "\n")
            reports = [{"metrics": {"regression": {}}} for _ in paths]
            self.assertEqual(differences(*paths, reports, limits)[1], [])
            self.assertEqual(
                differences(*paths, reports, verification(True))[1],
                ["regression.max_prediction_drift=1.5"],
            )

    def test_export_reservation_rolls_back_without_removing_other_records(self):
        from puzuo.artifacts.deployment import publish_export, provenance_path

        with TemporaryDirectory() as folder:
            staged = Path(folder) / "temp/model"
            staged.mkdir(parents=True)
            provenance_path(staged).parent.mkdir()
            provenance_path(staged).write_text("new")
            output = Path(folder) / "export"
            record = provenance_path(output)
            with (
                patch.object(Path, "rename", side_effect=OSError("interrupted")),
                self.assertRaises(OSError),
            ):
                publish_export(staged, output)
            self.assertFalse(record.exists())
            self.assertFalse(output.exists())
            record.write_text("previous")
            with self.assertRaises(FileExistsError):
                publish_export(staged, output)
            self.assertEqual(record.read_text(), "previous")
            self.assertTrue(staged.exists())

    def test_portable_precision_is_checked_before_conversion(self):
        from puzuo.artifacts.delivery import prepare_format

        definition = {
            "decision": {
                "components": {
                    "backbone": {"profile": {"model_type": "qwen3"}},
                    "head": {"type": "linear"},
                },
                "attention": "causal",
                "readout": "question-mean",
            },
            "training": {},
            "data": {},
        }
        with self.assertRaisesRegex(ValueError, "data.calibration"):
            prepare_format(definition, "onnx", "awq", False)
        with (
            patch("importlib.import_module", side_effect=ImportError("not installed")),
            self.assertRaisesRegex(RuntimeError, r"puzuo\[onnx\]"),
        ):
            prepare_format(definition, "onnx", "fp32", False)
        self.assertEqual(definition["training"], {})

    def test_visible_mapping(self):
        self.assertEqual(visible_devices("1,0", 2, "3,6"), ["6", "3"])
        self.assertEqual(visible_devices("auto", 2, "GPU-A,GPU-B"), ["GPU-A", "GPU-B"])
        self.assertEqual(visible_devices([1], 2, None), ["1"])
        for value in ("0,0", [], [True], "1,-1", "0,,1", "", "0;true"):
            with self.assertRaises(ValueError):
                gpu_indices(value)
        with self.assertRaisesRegex(ValueError, "visible"):
            visible_devices("auto", 0, "")

    @patch("torch.cuda.device_count", return_value=2)
    @patch("puzuo.cli.launch.subprocess.run")
    def test_launch(self, run, count):
        args = SimpleNamespace(device=None, gpus="0,1", model=None)
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "4,3"}, clear=True):
            run.return_value.returncode = 0
            self.assertTrue(launch(args, ["demo.yaml"]))
            self.assertEqual(run.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "4,3")
            self.assertIn("--nproc-per-node=2", run.call_args.args[0])
            os.environ["LOCAL_RANK"] = "0"
            with self.assertRaisesRegex(ValueError, "torchrun"):
                launch(args, [])
            del os.environ["LOCAL_RANK"]
            args.nodes = 2
            args.node_rank = 0
            args.master_addr = "localhost"
            args.master_port = 29871
            args.max_restarts = 1
            args.run_id = None
            with self.assertRaisesRegex(ValueError, "run-id"):
                launch(args, [])
            args.run_id = "unique"
            launch(args, [])
            self.assertIn("--rdzv-backend=c10d", run.call_args.args[0])
            self.assertEqual(
                run.call_args.kwargs["env"]["TORCH_DISABLE_SHARE_RDZV_TCP_STORE"], "1"
            )
            args.max_restarts = 0
            launch(args, [])
            self.assertIn("--node-rank=0", run.call_args.args[0])
            args.nodes = 1
            args.gpus = "1"
            launch(args, [])
            self.assertEqual(args.device, "cuda:1")
            with self.assertRaisesRegex(ValueError, "--device"):
                launch(args, [])


class CompositionTests(unittest.TestCase):
    def setUp(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM

        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.addCleanup(os.chdir, Path.cwd())
        self.source = Path(__file__).resolve().parents[1]
        os.chdir(self.root)
        env = patch.dict(
            os.environ,
            {"PUZUO_CACHE": str(self.root / "cache"), "CUDA_VISIBLE_DEVICES": ""},
        )
        env.start()
        self.addCleanup(env.stop)
        save_tiny_qwen3(self.root / "weights")
        config = self.config = Qwen3Config.from_pretrained("weights")
        config.num_hidden_layers = 3
        config.layer_types = ["full_attention"] * 3
        Qwen3ForCausalLM(config).save_pretrained("weights")
        self.path = self.root / "model.yaml"
        self.data = self.source / "data/example/train.jsonl"
        self.recipe = {
            "name": "assembled",
            "backbone": {"path": "weights"},
            "data": {"train": str(self.data)},
            "output": "outputs/demo",
            "training": {"epochs": 2, "gradient_accumulation": 1},
        }
        self.path.write_text(yaml.safe_dump(self.recipe))
        self.request = json.loads(
            (self.source / "recipes/example/request.json").read_text()
        )

    def test_parallel_estimates(self):
        from puzuo.analysis import analyze

        ddp = analyze(
            self.path, device="cpu", settings={"distributed": {"devices": [0, 1]}}
        )
        self.assertEqual(ddp["steps"], 10)
        self.assertEqual(ddp["parallelism"]["strategy"], "ddp")
        sharded = analyze(
            self.path,
            device="cpu",
            settings={
                "distributed": {
                    "strategy": "fsdp",
                    "devices": [0, 1],
                    "cpu_offload": True,
                }
            },
        )
        info = sharded["architecture"]
        self.assertEqual(info["frozen_parameter_bytes"], 4)
        self.assertGreater(
            sharded["memory_bytes"]["cpu_shards"], info["parameters"] * 2
        )
        self.assertGreater(
            sharded["memory_bytes"]["gather"], info["head_parameters"] * 4
        )
        self.assertEqual(sharded["memory_bytes"]["optimizer"], 0)
        self.assertGreater(ddp["memory_bytes"]["optimizer"], 0)

    def test_adapter_selection(self):
        from transformers import Qwen3Model

        tuner = {
            "name": "lora",
            "target_modules": ["q_proj", "k_proj", "v_proj"],
            "exclude_modules": ["k_proj"],
            "layers": {"last": 2},
            "rank": 2,
            "rank_pattern": {"q_proj": 3, "layers.2.self_attn.q_proj": 4},
            "alpha_pattern": {"v_proj": 8},
            "lr_pattern": {"q_proj": 0.003, "embed_tokens": 0.001},
            "modules_to_save": ["embed_tokens"],
        }
        exp = load_model(self.path, changes={"tuner": tuner}).experiment
        with using_components(exp.component_code):
            lifecycle = Lifecycle("lora")
            model, _ = lifecycle.call(
                "apply",
                Qwen3Model(self.config),
                (exp.training, {"lora_target_modules": []}, None, None, None),
            )
            layers = model.base_model.model.layers
            self.assertFalse(hasattr(layers[0].self_attn.q_proj, "lora_A"))
            self.assertFalse(hasattr(layers[1].self_attn.k_proj, "lora_A"))
            self.assertEqual(layers[1].self_attn.q_proj.r["default"], 3)
            self.assertEqual(layers[2].self_attn.q_proj.r["default"], 4)
            self.assertEqual(layers[2].self_attn.v_proj.lora_alpha["default"], 8)
            groups = lifecycle.call("groups", model, exp.training)
            self.assertEqual(
                {group["lr"] for group in groups},
                {0.003, 0.001, exp.training["lora_lr"]},
            )
            self.assertTrue(
                any(
                    p.requires_grad and "embed_tokens" in n
                    for n, p in model.named_parameters()
                )
            )
        for invalid in (
            {"layers": {"last": 4}},
            {"rank_pattern": {"missing": 3}},
            {"lr_pattern": {"v_proj": -1}},
            {"modules_to_save": ["q_proj"]},
        ):
            report = check(
                self.path, device="cpu", changes={"tuner": {**tuner, **invalid}}
            )
            self.assertFalse(report["ok"], invalid)

    def test_adapter_roundtrip(self):
        from puzuo.cli.conformance import verify
        from puzuo.inference import DecisionModel

        for tuner in [
            {"name": "prompt-tuning", "tokens": 3},
            {"name": "prefix-tuning", "tokens": 4},
            {"name": "adapter", "width": 8, "layers": {"last": 2}},
            {"name": "ia3", "target_modules": ["k_proj", "v_proj", "down_proj"]},
            {"name": "vera", "rank": 4, "target_modules": ["q_proj", "v_proj"]},
            {
                "name": "adalora",
                "init_rank": 4,
                "target_rank": 2,
                "steps": 3,
                "target_modules": ["q_proj", "v_proj"],
            },
            {
                "name": "lora",
                "modules_to_save": ["embed_tokens"],
                "layers_to_transform": [1],
                "target_modules": ["v_proj"],
            },
            {
                "name": "lora",
                "rank": 2,
                "rank_pattern": {"q_proj": 3},
                "alpha_pattern": {"v_proj": 4},
                "init": "pissa",
                "target_modules": ["q_proj", "v_proj"],
                "layers": {"last": 1},
            },
            {"name": "layers", "layers": {"indices": [0, 2]}, "decay": 0.8},
        ]:
            with self.subTest(tuner=tuner):
                self.path.write_text(yaml.safe_dump({**self.recipe, "tuner": tuner}))
                first = self.cmd(
                    "train",
                    self.path,
                    "--device",
                    "cpu",
                    "--max-steps",
                    1,
                    "--save-steps",
                    1,
                )
                resumed = self.cmd(
                    "train", "--resume", first, "--device", "cpu", "--max-steps", 2
                )
                full = self.cmd("train", self.path, "--device", "cpu", "--max-steps", 2)
                predictions = []
                for run in (resumed, full):
                    self.cmd("export", run, "--device", "cpu")
                    predictions.append(
                        DecisionModel(Path(run) / "export", device="cpu").predict(
                            self.request
                        )["answers"]
                    )
                verify(*predictions)

    def cmd(self, *args):
        from test_platform import Project

        return Project.cmd(self, *args)

    def test_repeated_resolution_keeps_caller_settings(self):
        changes = {"export": {"format": "adapter", "bundle": True}, "tuner": "lora"}
        for _ in range(2):
            config = load_model(self.path, changes=changes).experiment.training
            self.assertEqual(config["export_target"], "adapter")
            self.assertTrue(config["export_bundle"])
        self.assertEqual(changes["export"]["format"], "adapter")

    def test_preflight_reports_training_and_delivery_conflicts(self):
        for changes, code, field in (
            (
                {"tuner": "frozen", "export": {"format": "adapter"}},
                "export.adapter",
                "export.format",
            ),
            (
                {"training": {"lora_init": "pissa"}, "export": {"format": "adapter"}},
                "export.adapter",
                "export.format",
            ),
            (
                {"export": {"average": "ema"}},
                "export.average_state",
                "training.ema_decay",
            ),
            (
                {"export": {"average": "swa"}},
                "export.average_state",
                "training.swa_start",
            ),
            (
                {"export": {"average": "last:3"}},
                "export.retention",
                "training.save_total_limit",
            ),
            (
                {"distributed": {"devices": [0, 1]}, "training": {"ema_decay": 0.9}},
                "training.single_device",
                "training.ema_decay",
            ),
        ):
            with self.subTest(changes=changes):
                report = check(self.path, changes=changes)
                self.assertFalse(report["ok"])
                self.assertEqual(report["conflicts"][0]["code"], code)
                self.assertIn(field, report["conflicts"][0]["fields"])
        self.assertFalse((self.root / "outputs").exists())
        self.assertTrue(
            check(
                self.path,
                changes={"export": {"average": "ema"}, "training": {"ema_decay": 0.9}},
            )["ok"]
        )

    def test_delivery_overrides_and_sample_replay(self):
        from puzuo.inference import DecisionModel
        from puzuo.workflow import export

        self.recipe["data"]["validation"] = str(self.data.with_name("validation.jsonl"))
        self.recipe["export"] = {"verify": True, "bundle": True}
        self.path.write_text(yaml.safe_dump(self.recipe))
        run = Path(self.cmd("train", self.path, "--max-steps", 1))
        with patch.object(
            DecisionModel, "predict", autospec=True, side_effect=DecisionModel.predict
        ) as predict:
            self.cmd(
                "export", run, "--sample", self.source / "recipes/example/request.json"
            )
            self.assertEqual(predict.call_count, 1)
        self.assertTrue((run / "export/response.json").exists())
        usage = (run / "export/README.md").read_text()
        self.assertIn("from puzuo import api", usage)
        self.assertIn("api.load_model(path)", usage)
        self.assertTrue((run / "export/reports/verification.json").exists())
        with patch("puzuo.workflow.subprocess.run") as process:
            export(run, output=run / "plain", verify=False, bundle=False)
            args = process.call_args.args[0]
            self.assertIn("--no-verify", args)
            self.assertIn("--no-bundle", args)
        self.cmd(*args[3:])
        self.assertTrue((run / "plain/decision_config.json").exists())
        self.assertFalse((run / "plain/model_card.json").exists())
        self.assertFalse((run / "plain/reports").exists())

    def test_recovery_and_verified_export(self):
        from puzuo.training.session import TrainingSession
        from puzuo.training.checkpoints import read_checkpoint
        from puzuo.runs.checkpoints import run_checkpoint
        from puzuo.export import export_checkpoint
        from puzuo.runs.snapshot import read_definition, run_components, run_base
        import torch

        self.recipe["data"]["validation"] = str(self.data.with_name("validation.jsonl"))
        self.recipe["training"].update(
            strategy="auto",
            batch_size=4,
            gradient_accumulation=1,
            ema_decay=0.9,
            swa_start=1,
            save_steps=1,
            save_total_limit=3,
            diagnostics=True,
            multi_task="pcgrad",
            parameter_groups={"head": {"learning_rate": 0.002, "start_step": 2}},
        )
        self.path.write_text(yaml.safe_dump(self.recipe))
        original = TrainingSession.step
        calls = []

        def step(session, group, index):
            calls.append((index, sum(b.question_count for b in group)))
            if len(calls) == 2:
                raise RuntimeError("CUDA out of memory (injected)")
            return original(session, group, index)

        with patch.object(TrainingSession, "step", step):
            run = Path(self.cmd("train", self.path, "--max-steps", 3))
        self.assertEqual([i for i, _ in calls], [1, 2, 2, 3])
        self.assertEqual(calls[1], calls[2])
        _, ckpt = run_checkpoint(run)
        state = read_checkpoint(ckpt)["progress"]
        self.assertEqual(state["micro_limit"], 2)
        self.assertEqual(set(state["averages"]), {"ema", "swa"})
        self.assertTrue((run / "reports/planning.json").exists())
        self.cmd(
            "export",
            run,
            "--bundle",
            "--verify",
            "--average",
            "ema",
            "--sample",
            self.source / "recipes/example/request.json",
        )
        out = run / "export"
        report = json.loads((out / "reports/verification.json").read_text())
        self.assertTrue(report["passed"])
        self.assertTrue((out / "response.json").is_file())
        self.cmd("export", run, "--format", "adapter", "--output", run / "adapter")
        self.assertTrue((run / "adapter/adapter_model.safetensors").is_file())
        self.assertFalse((run / "adapter/training_state.pt").exists())
        self.cmd("export", run, "--average", "last:2", "--output", run / "avg")
        lock = read_definition(run)
        lock["training"]["export_verify"] = {
            "enabled": True,
            "max_probability_drift": 0,
        }
        with self.assertRaisesRegex(ValueError, "verification failed"):
            export_checkpoint(
                ckpt,
                run_base(lock, None),
                run / "failed",
                torch.device("cpu"),
                lock,
                run_components(run, lock),
                quantization="fp16",
            )
        self.assertFalse((run / "failed").exists())
        self.assertFalse((run / "provenance/failed.json").exists())

    def test_projector_routes_and_averages(self):
        from puzuo.inference import DecisionModel

        self.recipe.update(
            projector=[
                {"name": "residual", "hidden_size": 12},
                {"share": 0, "from": "input", "add": 0, "when": ["choice"]},
            ],
            heads={"choice": "linear", "score": "linear", "noul": "linear"},
        )
        self.recipe["training"].update(
            batch_size=3,
            multi_task="gradnorm",
            parameter_groups={
                "projector": {"weight_decay": 0},
                "heads.choice": {"learning_rate": 0.001},
            },
        )
        self.path.write_text(yaml.safe_dump(self.recipe))
        run = Path(self.cmd("train", self.path, "--max-steps", 2))
        self.cmd("export", run)
        artifact = DecisionModel(run / "export", device="cpu")
        self.assertIs(artifact.head.projector[0], artifact.head.projector[1])
        self.assertIn("choice", artifact.head.branches)
        self.assertEqual(
            set(artifact.predict(self.request)["answers"]),
            set(self.request["questions"]),
        )

    def test_portable_formats(self):
        from importlib.util import find_spec

        self.recipe["data"]["validation"] = str(self.data.with_name("validation.jsonl"))
        self.recipe["readout"] = "question-last"
        self.path.write_text(yaml.safe_dump(self.recipe))
        run = Path(self.cmd("train", self.path, "--max-steps", 1))
        self.cmd("export", run, "--format", "hf", "--verify")
        self.assertTrue((run / "export-hf/hf/config.json").is_file())
        if find_spec("onnxruntime") and find_spec("onnx"):
            self.cmd("export", run, "--format", "onnx", "--verify")
            report = json.loads(
                (run / "export-onnx/reports/verification.json").read_text()
            )
            self.assertEqual(report["export"]["engine"], "onnx")
            self.assertTrue((run / "export-onnx/onnx/model.onnx").is_file())

    def test_plan_quality_and_invalid_assembly(self):
        from puzuo.analysis import analyze
        from puzuo.recipe.connections import connections
        from puzuo.recipe.controls import verification
        from puzuo.recipe.quality import quality
        from puzuo.recipe.pipeline import overrides

        self.assertEqual(
            overrides(["training.head_lr=1e-06"])["training"]["head_lr"], 1e-6
        )

        data = self.data.read_text().splitlines()
        a, b = self.root / "a.jsonl", self.root / "b.jsonl"
        a.write_text(data[0] + "\n" + data[0] + "\n")
        b.write_text(data[0] + "\n")
        report = quality({"train": a, "validation": b}, {})
        self.assertGreater(report["duplicate_questions"]["train"], 0)
        self.assertGreater(report["cross_split_questions"]["train/validation"], 0)
        with self.assertRaisesRegex(ValueError, "previous layer"):
            connections([{"name": "linear", "add": 1}])
        with self.assertRaisesRegex(ValueError, "min_agreement"):
            verification({"min_agreement": 1.2})
        self.recipe["training"].update(
            strategy="auto",
            parameter_groups={"backbone.layers.98-99": {"trainable": False}},
        )
        self.path.write_text(yaml.safe_dump(self.recipe))
        with self.assertRaisesRegex(ValueError, "matched no trainable"):
            analyze(self.path, device="cpu")

    def test_routed_graph(self):
        from puzuo.inference import DecisionModel
        from puzuo.cli.conformance import verify
        from safetensors.torch import load_file
        from puzuo.artifacts import HEAD_FILE

        graph = {
            "features": {"layers": [-1, 0], "fusion": "weighted-sum"},
            "projector": [
                {"name": "linear", "output_size": 16},
                "rmsnorm",
                {"name": "residual", "hidden_size": 12},
                {"name": "linear", "output_size": 20},
                "layernorm",
            ],
            "heads": {
                "choice": {"name": "mlp", "hidden_size": 15},
                "score": "ordinal",
                "noul": "linear",
            },
            "task_losses": {"choice": {"name": "focal", "gamma": 2}, "score": "nll"},
        }
        self.recipe.update(graph)
        self.recipe["training"].update(batch_size=3)
        self.path.write_text(yaml.safe_dump(self.recipe))
        report = check(self.path, device="cpu")
        self.assertTrue(report["ok"], report.get("conflicts"))
        first = Path(
            self.cmd(
                "train",
                self.path,
                "--max-steps",
                1,
                "--save-steps",
                1,
                "--device",
                "cpu",
            )
        )
        second = Path(
            self.cmd("train", "--resume", first, "--max-steps", 2, "--device", "cpu")
        )
        full = Path(self.cmd("train", self.path, "--max-steps", 2, "--device", "cpu"))
        for run in (second, full):
            self.cmd("export", run, "--device", "cpu")
        state = load_file(full / "export" / HEAD_FILE)
        self.assertEqual(state["branches.noul.weight"].shape, (2, 20))
        self.assertIn("branches.score.thresholds.weight", state)
        self.assertEqual(state["projector.3.weight"].shape, (20, 16))
        self.assertTrue(state["fusion.weights"].abs().sum() > 0)
        a = DecisionModel(second / "export", device="cpu")
        b = DecisionModel(full / "export", device="cpu")
        verify(a.predict(self.request)["answers"], b.predict(self.request)["answers"])
        verify(
            a.predict(self.request)["answers"],
            a.predict_batch([self.request] * 2)[1]["answers"],
        )
        self.cmd("evaluate", second, "--split", "train", "--device", "cpu")

    def test_crf_teacher_preserves_sentence_lengths(self):
        from puzuo.training.distillation import cached_targets

        self.recipe.update(
            types=["sequence"],
            decoder={"name": "crf", "tags": ["O", "PER", "LOC"]},
            data={
                "train": str(self.source / "recipes/sequence/train.jsonl"),
                "processors": ["token-labels"],
            },
            training={"batch_size": 2, "gradient_accumulation": 1},
        )
        self.path.write_text(yaml.safe_dump(self.recipe))
        train = ("train", self.path, "--device", "cpu", "--max-steps", 1)
        teacher = Path(self.cmd(*train))
        self.cmd("export", teacher, "--device", "cpu")
        self.recipe["distillation"] = {
            "name": "kl",
            "teachers": [{"path": str(teacher / "export")}],
            "cache": True,
        }
        self.path.write_text(yaml.safe_dump(self.recipe))
        self.assertTrue(check(self.path, device="cpu")["ok"])
        with patch(
            "puzuo.training.distillation.cached_targets", wraps=cached_targets
        ) as cache:
            self.cmd(*train)
            cache.assert_not_called()
            self.cmd(*train)
            cache.assert_called_once()

    def test_word_decoders(self):
        from puzuo.inference import DecisionModel

        request = {
            "tokens": ["A", "B", "C"],
            "labels": {"city": "place", "O": "outside", "person": "name"},
        }
        source = self.root / "sentence.jsonl"
        source.write_text(
            "".join(
                json.dumps(
                    {
                        **request,
                        "tokens": request["tokens"][:n],
                        "tags": ["person", "O", "city"][:n],
                    }
                )
                + "\n"
                for n in (1, 3, 2, 3)
            )
        )
        for decoder in ("independent", "crf"):
            with self.subTest(decoder=decoder):
                self.recipe.update(
                    types=["sequence"],
                    decoder={"name": decoder, "tags": ["O", "person", "city"]},
                    data={"train": str(source), "processors": ["token-labels"]},
                    training={"batch_size": 2, "gradient_accumulation": 1},
                )
                self.path.write_text(yaml.safe_dump(self.recipe))
                first = Path(
                    self.cmd("train", self.path, "--device", "cpu", "--max-steps", 1)
                )
                run = Path(
                    self.cmd(
                        "train", "--resume", first, "--device", "cpu", "--max-steps", 2
                    )
                )
                self.cmd("evaluate", run, "--split", "train", "--device", "cpu")
                self.cmd("export", run, "--device", "cpu")
                model = DecisionModel(run / "export", device="cpu")
                output = model.tag(**request)
                self.assertEqual(output, model.tag(request["tokens"]))
                self.assertEqual(len(output["tags"]), 3)
                self.assertEqual(output["usage"]["input_tokens"], 3)
                if decoder == "crf":
                    from puzuo.cli.conformance import verify

                    self.assertGreater(
                        model.head.decoder.transitions.abs().sum().item(), 0
                    )
                    full = Path(
                        self.cmd(
                            "train", self.path, "--device", "cpu", "--max-steps", 2
                        )
                    )
                    self.cmd("export", full, "--device", "cpu")
                    reference = DecisionModel(full / "export", device="cpu")
                    verify(
                        reference.tag(**request)["probabilities"],
                        output["probabilities"],
                    )
                    self.assertEqual(
                        len(model.tag(**request, decoding="viterbi")["tags"]), 3
                    )
                with self.assertRaisesRegex(ValueError, "decoder.tags"):
                    model.tag(request["tokens"], {"x": "bad", "y": "wrong"})

    def test_token_labels_and_embeddings(self):
        from puzuo.inference import DecisionModel
        import math

        request = {
            "tokens": ["Ada", "visits", "Paris"],
            "labels": {"person": "person", "city": "place", "O": "other"},
        }
        record = {**request, "tags": ["person", "O", "city"]}
        source = self.root / "sentence.jsonl"
        source.write_text((json.dumps(record) + "\n") * 4)
        self.recipe.update(
            types=["sequence"],
            loss=["nll", {"name": "supervised-contrastive", "weight": 0.2}],
            readout="weighted-mean",
            data={
                "train": str(source),
                "preprocess_workers": 2,
                "processors": ["token-labels"],
            },
            projector=[{"name": "linear", "output_size": 12}],
            training={"batch_size": 6},
        )
        self.path.write_text(yaml.safe_dump(self.recipe))
        run = Path(self.cmd("train", self.path, "--device", "cpu", "--max-steps", 1))
        self.cmd("export", run, "--device", "cpu")
        model = DecisionModel(run / "export", device="cpu")
        out = model.tag(**request)
        self.assertEqual(len(out["tags"]), 3)
        self.assertTrue(set(out["tags"]) <= request["labels"].keys())
        from puzuo.data.sequence import sequence_request

        vectors = model.embed(sequence_request(**request))
        self.assertEqual(list(vectors), ["0", "1", "2"])
        self.assertEqual(len(vectors["0"]), 12)
        self.assertAlmostEqual(math.hypot(*vectors["0"]), 1.0, places=5)
        req = self.root / "sentence.json"
        req.write_text(json.dumps(request))
        self.assertEqual(
            json.loads(
                self.cmd(
                    "infer", "--model", run / "export", "--request", req, "--sequence"
                )
            )["tags"],
            out["tags"],
        )

    def test_runnable_recipes(self):
        import shutil

        for name in ("assembly", "mixed-decisions", "sequence"):
            with self.subTest(recipe=name):
                root = self.root / "recipes" / name
                shutil.copytree(self.source / "recipes" / name, root)
                recipe = root / "model.yaml"
                raw = yaml.safe_load(recipe.read_text())
                raw["extends"] = str(self.source / "recipes/example/model.yaml")
                raw["backbone"] = {"path": str(self.root / "weights")}
                recipe.write_text(yaml.safe_dump(raw))
                report = check(recipe, device="cpu")
                self.assertTrue(report["ok"], report["conflicts"])
                run = Path(
                    self.cmd("train", recipe, "--max-steps", 1, "--device", "cpu")
                )
                self.cmd("evaluate", run, "--split", "validation", "--device", "cpu")
                self.cmd("export", run, "--device", "cpu")
                args = [
                    "infer",
                    "--model",
                    run / "export",
                    "--request",
                    root / "request.json",
                    "--device",
                    "cpu",
                ]
                result = json.loads(
                    self.cmd(*args, *(["--sequence"] if name == "sequence" else []))
                )
                self.assertIn("usage", result)
                if name == "assembly":
                    vectors = json.loads(self.cmd(*args, "--embeddings"))["embeddings"]
                    self.assertEqual(len(vectors["priority"]), 128)

    def test_extract_only_reads_the_indexed_embedding_shard(self):
        import torch
        from safetensors.torch import save_file
        from puzuo.cli.embeddings import table

        folder = self.root / "sharded"
        folder.mkdir()
        index = folder / "model.safetensors.index.json"
        key = "model.language_model.embed_tokens.weight"
        mapping = {key: "table.safetensors", "decoder.weight": "absent.safetensors"}
        weight = torch.randn(12, 8)
        save_file({key: weight}, folder / mapping[key])
        index.write_text(json.dumps({"weight_map": mapping}))
        torch.testing.assert_close(table(folder), weight)
        mapping[key] = "../escape.safetensors"
        index.write_text(json.dumps({"weight_map": mapping}))
        with self.assertRaisesRegex(ValueError, "local safetensors"):
            table(folder)

    def test_embedding_table_training_and_portable_export(self):
        from puzuo.cli.embeddings import extract
        from puzuo.inference import DecisionModel
        from puzuo.analysis import analyze

        table = extract(Path("weights"), Path("table"))
        with self.assertRaisesRegex(ValueError, "already exists"):
            extract(Path("weights"), table)
        self.recipe.update(backbone={"path": str(table)}, tuner="frozen")
        self.path.write_text(yaml.safe_dump(self.recipe))
        self.assertFalse(check(self.path, device="cpu")["ok"])
        self.recipe["network"] = {
            "inputs": [{"id": "text", "source": "prompt", "encoder": "embedding"}],
            "nodes": [{"id": "features", "from": "text", "block": "transformer"}],
            "output": "features",
        }
        self.path.write_text(yaml.safe_dump(self.recipe))
        self.assertTrue(check(self.path, device="cpu")["ok"])
        params = analyze(self.path, device="cpu")["architecture"]["stages"]["backbone"]
        self.assertEqual(
            params["parameters"], self.config.vocab_size * self.config.hidden_size
        )
        run = Path(self.cmd("train", self.path, "--max-steps", 1, "--device", "cpu"))
        self.cmd("export", run, "--device", "cpu")
        table.rename("original-table")
        model = DecisionModel(run / "export", device="cpu")
        self.assertEqual(
            set(model.predict(self.request)["answers"]), set(self.request["questions"])
        )

    def test_network_recipes(self):
        from puzuo.analysis import analyze
        from puzuo.inference import DecisionModel
        from copy import deepcopy

        for recipe in ("dual-tower", "hybrid"):
            with self.subTest(recipe=recipe):
                root = self.source / "recipes" / recipe
                path = root / "model.yaml"
                raw = yaml.safe_load(path.read_bytes())
                raw["extends"] = str(self.source / "recipes/example/model.yaml")
                raw["backbone"] = {"path": "weights"}
                raw["output"] = "outputs/" + recipe
                if "data" in raw:
                    raw["data"] = {k: str(root / v) for k, v in raw["data"].items()}
                self.path.write_text(yaml.safe_dump(raw))
                report = check(self.path, device="cpu")
                self.assertTrue(report["ok"], report["conflicts"])
                stages = analyze(self.path, device="cpu")["architecture"]["stages"]
                self.assertIn("network." + raw["network"]["output"], stages)
                run = Path(
                    self.cmd("train", self.path, "--max-steps", 1, "--device", "cpu")
                )
                self.cmd("evaluate", run, "--split", "validation", "--device", "cpu")
                self.cmd("export", run, "--device", "cpu", "--verify")
                model = DecisionModel(run / "export", device="cpu")
                request = json.loads((root / "request.json").read_text())
                single = model.predict(request)
                other = deepcopy(request)
                if recipe == "dual-tower":
                    other["state"]["query"] = "Order"
                    q = model.embed_tower("q", [request["state"]["query"]])[0]
                    d = model.embed_tower("d", [request["state"]["document"], "Hi"])[0]
                    self.assertEqual(len(q), 64)
                    self.assertAlmostEqual(
                        sum(a * b for a, b in zip(q, d)),
                        model.embed(request, normalize=False)["relevant"][0],
                        places=5,
                    )
                    with self.assertRaisesRegex(ValueError, "single raw text"):
                        model.embed_tower("similarity", ["one input"])
                else:
                    other["state"] = "Hi"
                    self.assertEqual(len(model.embed(request)["priority"]), 64)
                batches = model.predict_batch([request, other])
                for key, answer in single["answers"].items():
                    for field, value in answer.items():
                        if type(value) is float:
                            self.assertAlmostEqual(
                                value, batches[0]["answers"][key][field], places=5
                            )

    def test_retrieval_training_and_export(self):
        from puzuo.cli.conformance import smoke_batch_size
        from puzuo.inference import DecisionModel
        from puzuo.recipe.model_directory import load_model

        root = self.source / "recipes/siamese-retrieval"
        configuration = {
            "extends": str(root / "model.yaml"),
            "backbone": {"path": "weights"},
            "output": "outputs/retrieval",
        }
        self.path.write_text(
            yaml.safe_dump(dict(configuration, training={"batch_size": 1}))
        )
        report = check(self.path, device="cpu")
        self.assertFalse(report["ok"])
        self.assertIn("training.batch_size", str(report["conflicts"]))
        self.path.write_text(yaml.safe_dump(configuration))
        self.assertEqual(smoke_batch_size(load_model(self.path).experiment), 8)
        run = Path(self.cmd("train", self.path, "--max-steps", 1, "--device", "cpu"))
        self.cmd("export", run, "--device", "cpu", "--verify")
        model = DecisionModel(run / "export", device="cpu")
        request = json.loads((root / "request.json").read_text())
        q = model.embed_tower("q", [request["state"]["query"]])[0]
        d = model.embed_tower("d", [request["state"]["document"]])[0]
        self.assertAlmostEqual(
            sum(a * b for a, b in zip(q, d, strict=True)),
            model.embed(request, normalize=False)["relevant"][0],
            places=5,
        )

    def test_network_auxiliary(self):
        import shutil
        from transformers import Qwen3ForCausalLM
        from puzuo.inference import DecisionModel

        shutil.copytree("weights", "aux")
        self.config.hidden_size = 24
        Qwen3ForCausalLM(self.config).save_pretrained("aux")
        self.recipe.update(
            tuner="frozen",
            features={"backbones": ["aux"]},
            network={
                "inputs": [
                    {"id": "q", "source": "question"},
                    {"id": "d", "source": "state", "encoder": "aux.0"},
                ],
                "nodes": [
                    {"id": "result", "from": ["q", "d"], "block": "cross-attention"}
                ],
                "output": "result",
            },
        )
        self.path.write_text(yaml.safe_dump(self.recipe))
        run = Path(self.cmd("train", self.path, "--max-steps", 1, "--device", "cpu"))
        self.cmd("export", run, "--device", "cpu")
        shutil.rmtree("aux")
        model = DecisionModel(run / "export", device="cpu")
        self.assertEqual(len(model.embed(self.request)["priority"]), 32)
        self.assertEqual(
            set(model.predict(self.request)["answers"]), set(self.request["questions"])
        )

    def test_ensemble(self):
        import shutil
        from transformers import Qwen3ForCausalLM
        from puzuo.inference import DecisionModel

        for tuner in ("lora", "frozen"):
            shutil.copytree("weights", "aux")
            self.config.hidden_size = 24
            Qwen3ForCausalLM(self.config).save_pretrained("aux")
            self.recipe.update(
                tuner=tuner,
                features={
                    "backbones": ["aux"],
                    "layers": [-1, 0],
                    "fusion": "weighted-sum",
                },
            )
            self.path.write_text(yaml.safe_dump(self.recipe))
            run = Path(
                self.cmd("train", self.path, "--max-steps", 1, "--device", "cpu")
            )
            self.cmd("export", run, "--device", "cpu")
            from puzuo.analysis import analyze

            self.assertGreater(
                analyze(self.path)["architecture"]["auxiliary_parameters"], 0
            )
            shutil.rmtree("aux")
            bundle = run / "export"
            model = DecisionModel(bundle, device="cpu")
            self.assertEqual(model.head.input_widths, [32, 32, 24])
            self.assertEqual(
                set(model.predict(self.request)["answers"]),
                set(self.request["questions"]),
            )
            (bundle / "backbones/0/model.safetensors").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                DecisionModel(bundle, device="cpu")

    def test_frozen_graph(self):
        from puzuo.inference import DecisionModel

        self.recipe.update(
            tuner="frozen",
            readout="attention-pooling",
            features={"layers": [-1, 0], "fusion": "concat"},
            projector=["activation", "dropout"],
        )
        self.path.write_text(yaml.safe_dump(self.recipe))
        run = Path(self.cmd("train", self.path, "--max-steps", 1, "--device", "cpu"))
        self.cmd("export", run, "--device", "cpu")
        model = DecisionModel(run / "export", device="cpu")
        self.assertEqual(model.head.head.weight.shape[1], 64)
        self.assertEqual(
            set(model.predict(self.request)["answers"]), set(self.request["questions"])
        )

    def test_invalid_graph(self):
        for variant in [
            {"features": {"layers": [0, -3]}},
            {"projector": [{"name": "linear", "output_size": 0}]},
            {"heads": {"choice": "ordinal", "noul": "linear", "score": "linear"}},
            {"heads": {"score": "linear"}},
            {"task_losses": {"unknown": "nll"}},
        ]:
            self.assertFalse(
                check(self.path, device="cpu", changes=variant)["ok"], variant
            )

    def test_optimizer_and_schedule_resume(self):
        from safetensors.torch import load_file
        from puzuo.artifacts import HEAD_FILE
        import torch

        for optimizer, schedule in [
            ("lion", "cosine-restarts"),
            ("adafactor", "polynomial"),
            ("muon", "onecycle"),
            ("galore", "wsd"),
            ("adamw", {"name": "multistage", "milestones": [1, 2]}),
            ("sgd", {"name": "plateau", "patience": 0}),
        ]:
            with self.subTest(optimizer=optimizer):
                recipe = dict(
                    self.recipe,
                    optimizer={"name": optimizer, "layer_decay": 0.85},
                    scheduler={
                        "steps": 4,
                        **(
                            schedule
                            if isinstance(schedule, dict)
                            else {"name": schedule}
                        ),
                    },
                    tuner={"name": "lora-fa", "rank": 12},
                )
                recipe["data"]["validation"] = str(
                    self.data.with_name("validation.jsonl")
                )
                recipe["training"]["eval_steps"] = 1
                self.path.write_text(yaml.safe_dump(recipe))
                first = self.cmd(
                    "train",
                    self.path,
                    "--device",
                    "cpu",
                    "--max-steps",
                    1,
                    "--save-steps",
                    1,
                )
                second = self.cmd(
                    "train", "--resume", first, "--device", "cpu", "--max-steps", 3
                )
                full = self.cmd("train", self.path, "--device", "cpu", "--max-steps", 3)
                files = [
                    load_file(Path(run) / "checkpoints/step-00000003" / HEAD_FILE)
                    for run in (second, full)
                ]
                for k, value in files[0].items():
                    torch.testing.assert_close(value, files[1][k])

    def test_mixed_targets(self):
        from puzuo.inference import DecisionModel

        candidates = {"first": "start", "second": "middle", "last": "end"}
        questions = {
            "regression": {"criteria": "Estimated hours"},
            "multilabel": {"criteria": candidates},
            "ranking": {"criteria": candidates},
            "pairwise": {"criteria": {"first": "one", "second": "two"}},
            "matching": {"criteria": "a related item"},
            "anomaly": {"criteria": "an unusual event"},
            "choice": {"criteria": candidates},
        }
        for kind, question in questions.items():
            question.update(type=kind, instructions="Decide")
        request = {"state": "a small task", "questions": questions}
        truth = {
            "regression": -1.75,
            "multilabel": ["first", "last"],
            "ranking": ["second", "last"],
            "pairwise": "first",
            "matching": True,
            "anomaly": False,
            "choice": "second",
        }
        records = [
            {**request, "targets": truth},
            {
                **request,
                "state": "another task",
                "targets": {**truth, "multilabel": [], "regression": 0.0},
            },
        ]
        (self.root / "mixed.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in records)
        )
        recipe = dict(
            self.recipe,
            types=list(questions),
            heads=dict.fromkeys(questions, "linear"),
            data={"train": "mixed.jsonl"},
            training={"batch_size": 14, "gradient_accumulation": 1},
            task_losses={
                "regression": ["huber", {"name": "mse", "weight": 0.1}],
                "multilabel": ["bce", "dice"],
                "ranking": ["triplet", "pairwise-ranking"],
                "pairwise": "contrastive",
                "choice": [
                    "label-smoothing",
                    {"name": "class-balanced", "counts": [2, 3, 5]},
                ],
            },
        )
        self.path.write_text(yaml.safe_dump(recipe))
        run = Path(self.cmd("train", self.path, "--device", "cpu", "--max-steps", 1))
        self.cmd(
            "evaluate",
            run,
            "--split",
            "train",
            "--device",
            "cpu",
            "--predictions",
            "rows.jsonl",
            "--output",
            "measures.json",
        )
        rows = [
            json.loads(line) for line in Path("rows.jsonl").read_text().splitlines()
        ]
        self.assertEqual(len(rows), 14)
        self.assertEqual(
            {r["targets"] for r in rows if r["type"] == "regression"}, {-1.75, 0}
        )
        self.assertTrue(
            any(r["targets"] == [] for r in rows if r["type"] == "multilabel")
        )
        self.cmd("export", run, "--device", "cpu")
        model = DecisionModel(run / "export", device="cpu")
        output = model.predict(request)["answers"]
        self.assertIsInstance(output["regression"]["value"], float)
        self.assertIsInstance(output["multilabel"]["labels"], list)
        self.assertEqual(set(output["ranking"]["ranking"]), set(candidates))
        self.assertIsInstance(output["matching"]["match"], bool)
        self.assertIsInstance(output["anomaly"]["anomaly"], bool)
        self.assertFalse(
            check(
                self.path, device="cpu", changes={"task_losses": {"choice": "huber"}}
            )["ok"]
        )

    def test_online_hard_resume(self):
        import torch
        from safetensors.torch import load_file
        from puzuo.artifacts import HEAD_FILE

        self.recipe["data"]["sampler"] = "online-hard"
        self.recipe["training"]["batch_size"] = 2
        self.path.write_text(yaml.safe_dump(self.recipe))
        run = Path(
            self.cmd(
                "train",
                self.path,
                "--device",
                "cpu",
                "--max-steps",
                6,
                "--save-steps",
                1,
            )
        )
        resumed = Path(
            self.cmd("train", "--resume", run, "--device", "cpu", "--max-steps", 9)
        )
        full = Path(self.cmd("train", self.path, "--device", "cpu", "--max-steps", 9))
        a, b = [
            load_file(root / "checkpoints/step-00000009" / HEAD_FILE)
            for root in (resumed, full)
        ]
        for name, t in a.items():
            torch.testing.assert_close(t, b[name], atol=0, rtol=0)

    def test_weighted_stream_resume(self):
        from puzuo.data.splits import check_data_files
        from puzuo.data.sources import read_records
        from puzuo.artifacts import HEAD_FILE
        from safetensors.torch import load_file
        import torch

        records = [json.loads(row) for row in self.data.read_text().splitlines()]
        first = self.root / "main.jsonl"
        second = self.root / "extra.json"
        first.write_text(
            "".join(
                json.dumps({**r, "weight": 0.5, "difficulty": i}) + "\n"
                for i, r in enumerate(records)
            )
        )
        second.write_text(json.dumps([{**records[0], "state": "secondary"}]))
        inputs = [{"path": first.name, "weight": 1}, {"path": second.name, "weight": 3}]
        recipe = {
            **self.recipe,
            "data": {
                "train": inputs,
                "sampler": {"name": "streaming", "buffer_size": 3},
            },
        }
        self.path.write_text(yaml.safe_dump(recipe))
        exp = load_model(self.path).experiment
        before = check_data_files(exp, fingerprint=True)["train"]
        self.assertEqual(len(before["files"]), 2)
        with using_components(exp.component_code):
            rows = [r for _, r in read_records(first, exp.data["readers"]["train"])]
            self.assertEqual([r["state"] == "secondary" for r in rows].count(True), 3)
        run = Path(
            self.cmd(
                "train",
                self.path,
                "--max-steps",
                2,
                "--device",
                "cpu",
                "--save-steps",
                1,
            )
        )
        resumed = Path(
            self.cmd("train", "--resume", run, "--max-steps", 5, "--device", "cpu")
        )
        full = Path(self.cmd("train", self.path, "--max-steps", 5, "--device", "cpu"))
        states = [
            load_file(path / "checkpoints/step-00000005" / HEAD_FILE)
            for path in (resumed, full)
        ]
        for name, value in states[0].items():
            torch.testing.assert_close(value, states[1][name], atol=0, rtol=0)
        second.write_text(second.read_text().replace("secondary", "another"))
        self.assertNotEqual(
            check_data_files(exp, fingerprint=True)["train"]["sha256"], before["sha256"]
        )
        second.write_bytes(first.read_bytes())
        self.assertFalse(check(self.path, device="cpu")["ok"])

    def test_distillation(self):
        import torch
        from puzuo.artifacts import HEAD_FILE
        from safetensors.torch import load_file

        def train(config, steps):
            self.path.write_text(yaml.safe_dump({**self.recipe, **config}))
            return Path(
                self.cmd(
                    "train",
                    self.path,
                    "--max-steps",
                    steps,
                    "--device",
                    "cpu",
                    "--save-steps",
                    1,
                )
            )

        def weights(run):
            return load_file(run / "checkpoints/step-00000002" / HEAD_FILE)

        teacher = train({}, 2)
        self.cmd("export", teacher, "--device", "cpu")
        other = train({"tuner": "frozen"}, 2)
        self.cmd("export", other, "--device", "cpu")
        online = {
            "distillation": {
                "name": "kl",
                "teachers": [
                    {"path": str(teacher / "export"), "weight": 2},
                    {"path": str(other / "export")},
                ],
                "hidden_weight": 0.2,
            }
        }
        self.path.write_text(yaml.safe_dump(self.recipe))
        self.assertFalse(
            check(self.path, device="cpu", changes={"distillation": "kl"})["ok"]
        )
        self.assertTrue(check(self.path, device="cpu", changes=online)["ok"])
        first = train(online, 1)
        self.assertEqual(len(list((self.root / "cache/teachers").glob("*.pt"))), 2)
        resumed = Path(
            self.cmd("train", "--resume", first, "--device", "cpu", "--max-steps", 2)
        )
        continuous = train(online, 2)
        for key, value in weights(continuous).items():
            torch.testing.assert_close(value, weights(resumed)[key], atol=0, rtol=0)
        raw = json.loads(self.data.read_text().splitlines()[0])
        raw["teacher_logits"] = {
            "needs_review": [-1, 1],
            "next_action": {"review": 0, "return": 1, "process": 2},
            "priority": [0, 2, 1],
        }
        offline = self.root / "offline.jsonl"
        offline.write_text(json.dumps(raw) + "\n")
        run = train(
            {
                "tuner": "frozen",
                "distillation": "kl",
                "data": {"train": "offline.jsonl"},
            },
            2,
        )
        self.assertTrue(weights(run))
        from puzuo.cli.health import audit_cache

        self.assertTrue(audit_cache()["ok"])
        next((self.root / "cache/teachers").glob("*.pt")).write_bytes(b"broken")
        self.assertFalse(audit_cache()["ok"])
