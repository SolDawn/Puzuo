"""Verify model-directory training, snapshots, and exported inference offline."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from puzuo.cli import main


def standard_choice_labels():
    from puzuo.core.catalog import BUNDLED_COMPONENTS

    defaults = (BUNDLED_COMPONENTS / "labels/standard.json").read_text(encoding="utf-8")
    return json.loads(defaults)["labels"]["choice"]


def tiny_qwen_tokenizer(labels):
    from tokenizers.pre_tokenizers import ByteLevel
    from transformers import Qwen2Tokenizer

    pairs = [label for label in labels if len(label) == 2]
    tokens = [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<|fim_suffix|>",
        *sorted(ByteLevel.alphabet()),
        *pairs,
        "No",
        "Ye",
        "Yes",
    ]
    tokenizer = Qwen2Tokenizer(
        vocab={token: i for i, token in enumerate(tokens)},
        merges=[*(tuple(pair) for pair in pairs), ("N", "o"), ("Y", "e"), ("Ye", "s")],
        eos_token="<|im_end|>",
        extra_special_tokens=["<|im_start|>", "<|fim_suffix|>"],
    )
    tokenizer.chat_template = "{% for msg in messages %}{{ msg.content }}\n{% endfor %}"
    return tokenizer


def save_tiny_qwen3(directory):
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(73)
    labels = standard_choice_labels()
    tokenizer = tiny_qwen_tokenizer(labels)
    config = Qwen3Config(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    Qwen3ForCausalLM(config).save_pretrained(directory)
    tokenizer.save_pretrained(directory)


def load_checked_int8_export(directory, checkpoint_head):
    import torch
    from safetensors.torch import load_file
    from puzuo.artifacts import HEAD_FILE
    from puzuo.inference import DecisionModel

    model = DecisionModel(directory, device="cpu")
    for state in (load_file(directory / HEAD_FILE), model.head.state_dict()):
        torch.testing.assert_close(
            state, checkpoint_head, rtol=0, atol=0, check_dtype=True
        )
    if model.backbone.layers[0].self_attn.q_proj.weight.qdata.dtype != torch.int8:
        raise AssertionError("expected INT8 backbone projection weights")
    return model


def inspection_template(body):
    return "{# puzuo\nname: inspection-prompt\nsyntax: jinja\n-#}\n" + body


class LocalInferenceTests(unittest.TestCase):
    def test_infer_points_unexported_runs_to_the_default_export(self):
        from puzuo.formats import RUN_FILE
        from puzuo.inference import DecisionModel, command_path

        run = self.root / "training run"
        run.mkdir()
        (run / RUN_FILE).touch()
        with self.assertRaises(ValueError) as cause:
            DecisionModel(run)
        self.assertIn(f"puzuo export {command_path(run)}", str(cause.exception))
        self.assertIn(f"--model {command_path(run / 'export')}", str(cause.exception))
        (run / "export-int8").mkdir()
        (run / "export-int8" / "decision_config.json").touch()
        with self.assertRaises(ValueError) as cause:
            DecisionModel(run)
        self.assertIn(
            f"--model {command_path(run / 'export-int8')}", str(cause.exception)
        )

    def test_check_distinguishes_missing_dependencies_from_invalid_shapes(self):
        from puzuo.check import preview

        save_tiny_qwen3(self.base)
        with patch(
            "puzuo.recipe.assembly.Assembly.inspect_model",
            side_effect=ModuleNotFoundError("No module named 'peft'"),
        ):
            (conflict,) = preview(self.model)["conflicts"]
        self.assertEqual(conflict["code"], "deps.missing")
        self.assertIn("pip install -e .", conflict["message"])

    def test_check_runs_only_the_original_recipe_once(self):
        from puzuo.check import preview

        initial = {"ok": False, "conflicts": [{"code": "deps.missing"}]}
        with patch("puzuo.check.check_recipe", return_value=initial) as check:
            report = preview(self.model)
        check.assert_called_once()
        self.assertIsNone(check.call_args.kwargs["changes"])
        self.assertEqual(report, initial)

    def setUp(self):
        resource = TemporaryDirectory()
        self.addCleanup(resource.cleanup)
        self.root = Path(resource.name)
        (self.root / "pyproject.toml").touch()
        cache_env = patch.dict(
            os.environ,
            {"PUZUO_CACHE": "", "XDG_CACHE_HOME": str(self.root / "cache")},
        )
        cache_env.start()
        self.addCleanup(cache_env.stop)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.root)
        self.model = self.root / "recipe"
        self.model.mkdir()
        self.base = self.root / "base"
        self.output = self.root / "outputs/inspection-review"
        from puzuo.core.catalog import BUNDLED_COMPONENTS

        self.prompt_components = self.root / "components"
        from puzuo.core.component_manifest import init_components

        init_components(self.prompt_components, BUNDLED_COMPONENTS)
        self.config = {
            "name": "inspection-review",
            "backbone": {"path": "../base"},
            "template": "inspection-prompt",
            "readout": "question-last",
            "head": "linear",
            "data": {
                "train": "train.jsonl",
                "validation": "validation.jsonl",
                "test": "test.jsonl",
            },
            "training": {"max_steps": 1, "lora_rank": 2, "gradient_accumulation": 1},
        }
        self.prompt = self.prompt_components / "templates/independent/prompt.jinja"
        self.anchor = "<|fim_suffix|>"
        self.prompt.write_text(
            inspection_template(
                "<|im_start|>user\nMaterial: {{ input.material }}\n"
                "{{ markers.material_separator }} {{ question.text }}\nOptions:\n"
                "{% for option in options %}{{ option.label }}. {{ option.text }}"
                "{% if not loop.last %}\n{% endif %}{% endfor %}\n"
                "<|im_end|>\n<|im_start|>assistant\n"
                "{% if question_last %}{{ question.anchor }}{% endif %}"
            )
        )
        self.record = {
            "state": "The checks all succeeded.",
            "questions": {
                "q": {
                    "type": "noul",
                    "instructions": "Did it pass?",
                    "criteria": {"false": "Failed", "true": "Passed"},
                }
            },
            "targets": {"q": True},
        }
        for split in ("train", "validation", "test"):
            row = {**self.record, "state": f"{split} status: all checks succeeded."}
            (self.model / f"{split}.jsonl").write_text(json.dumps(row) + "\n")
        self.write_model()

    def write_model(self):
        config = dict(self.config)
        if config.get("template") == "inspection-prompt":
            config["prompt"] = {
                "material_separator": "Question:",
                "score_anchor": self.anchor,
                "chat_system": None,
                **config.get("prompt", {}),
            }
        (self.model / "model.yaml").write_text(json.dumps(config), encoding="utf-8")

    def command(self, *args):
        with redirect_stdout(StringIO()) as output:
            main(list(map(str, args)))
        return output.getvalue()

    def train(self, *args, device="cpu"):
        previous = set(self.output.glob("v[0-9]*"))
        self.command("train", self.model / "model.yaml", "--device", device, *args)
        (run,) = set(self.output.glob("v[0-9]*")) - previous
        return run

    def test_int8_export_round_trip_preserves_head_and_calibrates_quantized_decoder(
        self,
    ):
        import torch
        from safetensors.torch import load_file
        from puzuo.artifacts import HEAD_FILE

        save_tiny_qwen3(self.base)
        self.config["data"]["calibration"] = "calibration.jsonl"
        (self.model / "calibration.jsonl").write_text(
            json.dumps({**self.record, "state": "Calibration example"}) + "\n"
        )
        training = self.config["training"]
        for options in (
            {"backbone_tuning": "lora"},
            {"backbone_tuning": "full"},
            {"trainable": "head"},
            {"lora_init": "pissa"},
        ):
            with self.subTest(options=options):
                self.config["training"] = {**training, **options}
                self.write_model()
                run = self.train()
                self.command("export", run, "--device", "cpu")
                self.command("export", run, "--device", "cpu", "--quantization", "int8")
                original, quantized = run / "export", run / "export-int8"
                (checkpoint,) = (run / "checkpoints").iterdir()
                expected = load_file(checkpoint / HEAD_FILE)
                torch.testing.assert_close(
                    load_file(original / HEAD_FILE), expected, rtol=0, atol=0
                )
                model = load_checked_int8_export(quantized, expected)
                self.assertTrue(model.backbone.embed_tokens.weight.is_floating_point())
                spec = json.loads((quantized / "decision_config.json").read_text())
                provenance = json.loads(
                    (run / "provenance/export-int8.json").read_text()
                )
                self.assertEqual(provenance["calibration"]["method"], "fitted")
                self.assertIn("noul", spec["temperature"])
                answer = model.predict(self.record)["answers"]["q"]["noul"]
                self.assertTrue(0 <= answer <= 1)

    def test_export_evaluation_uses_deployed_probabilities_and_compares_exports(self):
        save_tiny_qwen3(self.base)
        self.config["training"]["task_weights"] = {"noul": 2}
        self.write_model()
        run = self.train()
        summary = json.loads((run / "logs/metrics.jsonl").read_text().splitlines()[-1])
        self.assertEqual(summary["task_weights"], {"noul": 2})
        self.assertEqual(summary["by_task"]["noul"]["count"], 1)
        self.assertGreater(summary["total_seconds"], summary["training_seconds"])
        self.command("export", run, "--device", "cpu")
        self.command("export", run, "--device", "cpu", "--quantization", "int8")
        original, quantized = run / "export", run / "export-int8"
        dataset = self.model / "validation.jsonl"
        predictions = self.root / "predictions.jsonl"
        export_report = self.root / "export-report.json"
        with patch(
            "puzuo.evaluate.run_checkpoint",
            side_effect=AssertionError("export must be standalone"),
        ):
            report = json.loads(
                self.command(
                    "evaluate",
                    original,
                    "--compare",
                    quantized,
                    "--data",
                    dataset,
                    "--predictions",
                    predictions,
                    "--output",
                    export_report,
                    "--device",
                    "cpu",
                )
            )
        with redirect_stderr(StringIO()) as error, self.assertRaises(SystemExit):
            self.command(
                "export",
                run,
                "--evaluation",
                export_report,
                "--output",
                run / "extra-export",
                "--device",
                "cpu",
            )
        self.assertIn("report from the training checkpoint", error.getvalue())
        self.assertEqual(report["comparison"]["quantization"], "int8")
        self.assertEqual(report["comparison"]["agreement"]["noul"]["count"], 1)
        self.assertEqual(
            report["metrics"]["noul"]["confidence_coverage"][0]["accepted"], 1
        )
        row = json.loads(predictions.read_text())
        request = self.root / "request.json"
        request.write_text(dataset.read_text(), encoding="utf-8")
        answer = json.loads(
            self.command(
                "infer", "--model", original, "--request", request, "--device", "cpu"
            )
        )
        self.assertAlmostEqual(
            row["probabilities"]["true"], answer["answers"]["q"]["noul"], places=6
        )

    def test_int8_dependency_failure_precedes_model_loading(self):
        import sys

        save_tiny_qwen3(self.base)
        run = self.train()
        with patch("puzuo.export.load_checkpoint_model") as load_model:
            for failure in (
                patch.dict(sys.modules, {"torchao.quantization": None}),
                patch(
                    "torchao.quantization.Int8WeightOnlyConfig",
                    side_effect=TypeError("incompatible API"),
                ),
            ):
                with (
                    failure,
                    redirect_stderr(StringIO()) as err,
                    self.assertRaises(SystemExit),
                ):
                    self.command(
                        "export", run, "--device", "cpu", "--quantization", "int8"
                    )
                self.assertIn("INT8 export requires", err.getvalue())
                self.assertIn("pip install -e .", err.getvalue())
                load_model.assert_not_called()
                self.assertFalse((run / "export-int8").exists())

    def test_full_checkpoint_and_frozen_head_survive_resume_and_export(self):
        import torch
        from safetensors.torch import load_file
        from transformers import AutoModel
        from puzuo.inference import DecisionModel

        save_tiny_qwen3(self.base)
        self.config["training"].update(
            trainable="backbone", backbone_tuning="full", backbone_lr=1e-4
        )
        self.write_model()
        initial = AutoModel.from_pretrained(self.base).state_dict()
        run = self.train()
        self.assertTrue(
            json.loads(self.command("runs", "show", run, "--json"))["resumable"]
        )
        child = Path(
            self.command(
                "train", "--resume", run, "--device", "cpu", "--max-steps", 2
            ).strip()
        )
        repeat = self.train("--max-steps", 2)
        checkpoints = [
            next((path / "checkpoints").iterdir()) for path in (run, child, repeat)
        ]
        saved = [load_file(path / "backbone.safetensors") for path in checkpoints]
        self.assertTrue(
            any(
                not torch.equal(initial[key], tensor)
                for key, tensor in saved[0].items()
            )
        )
        for key, value in saved[1].items():
            self.assertEqual(value.dtype, torch.float32)
            self.assertTrue(torch.equal(value, saved[2][key]), key)
        heads = [load_file(cp / "decision_head.safetensors") for cp in checkpoints]
        self.assertTrue(torch.equal(heads[0]["weight"], heads[1]["weight"]))
        report = json.loads(self.command("evaluate", child, "--device", "cpu"))
        self.assertEqual(report["backbone_tuning"], "full")
        self.command("export", child, "--device", "cpu")
        exported = DecisionModel(child / "export", device="cpu")
        for key, value in exported.backbone.state_dict().items():
            self.assertTrue(torch.equal(value, saved[1][key]), key)
        self.assertIn("q", exported.predict(self.record)["answers"])

    def test_head_only_reuses_features_for_new_head_and_resumes_after_prune(self):
        from puzuo.inference import DecisionModel

        save_tiny_qwen3(self.base)
        self.config["training"].update(
            trainable="head", optimize_for="balanced", eval_steps=1
        )
        self.write_model()
        run = self.train()

        def summary(path):
            return json.loads(
                (path / "logs/metrics.jsonl").read_text().splitlines()[-1]
            )

        self.assertFalse(summary(run)["feature_cache_hit"])
        cp = next((run / "checkpoints").iterdir())
        self.assertEqual(
            {p.name for p in cp.iterdir()},
            {"training_state.pt", "decision_head.safetensors", "checksums.json"},
        )
        self.config["head"] = "mlp"
        self.write_model()
        with (
            patch(
                "puzuo.training.runner.load_backbone",
                side_effect=AssertionError("unexpected backbone load"),
            ),
            patch(
                "puzuo.training.resources.load_backbone",
                side_effect=AssertionError("unexpected backbone load"),
            ),
            patch(
                "puzuo.data.prepared.PreparedRows.__getitems__",
                side_effect=AssertionError("unexpected token read"),
            ),
        ):
            cached = summary(self.train())
            self.assertTrue(cached["feature_cache_hit"])
            self.assertTrue(cached["validation_feature_cache_hit"])
        self.command("cache", "prune", "--kind", "features", "--older-than", 0)
        child = Path(
            self.command(
                "train", "--resume", run, "--device", "cpu", "--max-steps", 2
            ).strip()
        )
        self.assertFalse(summary(child)["feature_cache_hit"])
        self.assertIsNone(
            json.loads(self.command("evaluate", child, "--device", "cpu"))[
                "backbone_tuning"
            ]
        )
        self.command("export", child, "--device", "cpu")
        self.assertIn(
            "q",
            DecisionModel(child / "export", device="cpu").predict(self.record)[
                "answers"
            ],
        )
        self.config["backbone"]["path"] = str(child / "export")
        self.write_model()
        self.assertFalse(summary(self.train())["feature_cache_hit"])

    def test_lora_methods_resume_and_export_the_training_logits(self):
        import torch
        from safetensors.torch import load_file
        from puzuo.artifacts.adapter import load_checkpoint_model
        from puzuo.inference import DecisionModel
        from puzuo.runs.snapshot import read_definition
        from puzuo.training.checkpoints import save_checkpoint

        save_tiny_qwen3(self.base)
        inputs = torch.tensor([[1, 3, 5], [2, 4, 6]])
        original = self.config["training"]
        cases = (
            {"lora_plus_lr_ratio": 8},
            {"lora_variant": "dora"},
            {"lora_scaling": "rslora"},
            {"trainable": "backbone", "lora_init": "pissa_niter_2"},
            {"lora_init": "pissa"},
            {
                "lora_init": "pissa_niter_4",
                "lora_plus_lr_ratio": 8,
                "lora_scaling": "rslora",
            },
            {"lora_variant": "dora", "lora_scaling": "rslora"},
        )

        @torch.no_grad()
        def logits(model, head):
            return head(
                model.eval()(inputs, use_cache=False).last_hidden_state[:, -1].float()
            )

        for options in cases:
            with self.subTest(options=options):
                self.config["training"] = {**original, "lora_lr": 0.001, **options}
                self.write_model()
                observed = []

                def capture(output, model, head, *args, **kwargs):
                    observed.append(logits(model, head))
                    return save_checkpoint(output, model, head, *args, **kwargs)

                with patch(
                    "puzuo.training.recorder.save_checkpoint", side_effect=capture
                ):
                    baseline = self.train("--max-steps", 2)
                start = self.train()
                with patch(
                    "puzuo.artifacts.pissa.save_initial",
                    side_effect=AssertionError("repeated SVD"),
                ):
                    resumed = Path(
                        self.command(
                            "train",
                            "--resume",
                            start,
                            "--max-steps",
                            2,
                            "--device",
                            "cpu",
                        ).strip()
                    )
                if "lora_init" in options:
                    resumed = resumed.rename(self.root / ("moved-" + resumed.name))
                cp = resumed / "checkpoints/step-00000002"
                weights = load_file(cp / "adapter_model.safetensors")
                torch.testing.assert_close(
                    weights,
                    load_file(
                        baseline / "checkpoints" / cp.name / "adapter_model.safetensors"
                    ),
                    rtol=0,
                    atol=0,
                )
                if options.get("trainable") == "backbone":
                    head_file = "decision_head.safetensors"
                    torch.testing.assert_close(
                        load_file(cp / head_file),
                        load_file(start / "checkpoints/step-00000001" / head_file),
                        rtol=0,
                        atol=0,
                    )
                if "lora_variant" in options:
                    initial = load_file(
                        start / "checkpoints/step-00000001/adapter_model.safetensors"
                    )
                    self.assertTrue(
                        any(
                            "magnitude" in key and not torch.equal(value, initial[key])
                            for key, value in weights.items()
                        )
                    )
                rates = json.loads(
                    (resumed / "logs/metrics.jsonl").read_text().splitlines()[0]
                )["learning_rates"]
                if "lora_plus_lr_ratio" in options:
                    self.assertEqual(
                        rates, {"lora_A": 0.001, "lora_B": 0.008, "head": 0.0001}
                    )
                adapter, head, _ = load_checkpoint_model(
                    cp, read_definition(resumed), torch.device("cpu"), self.base
                )
                scale = next(
                    layer.scaling["default"]
                    for layer in adapter.modules()
                    if hasattr(layer, "lora_A")
                )
                self.assertAlmostEqual(
                    scale, 32 / (2**0.5 if "lora_scaling" in options else 2)
                )
                torch.testing.assert_close(
                    logits(adapter, head.module), observed[0], rtol=0, atol=0
                )
                self.command("export", resumed, "--device", "cpu")
                deployed = DecisionModel(resumed / "export", device="cpu")
                torch.testing.assert_close(
                    logits(deployed.backbone, deployed.head),
                    observed[0],
                    rtol=0.02,
                    atol=0.02,
                )
                if options.get("lora_init") == "pissa":
                    (resumed / "pissa-initial.safetensors").write_bytes(
                        b"wrong factors"
                    )
                    with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                        load_checkpoint_model(
                            cp, read_definition(resumed), torch.device("cpu"), self.base
                        )

    def test_lora_recipe_conflicts_and_pissa_rank(self):
        from puzuo.check import preview

        save_tiny_qwen3(self.base)
        original = self.config["training"]
        for options, message in [
            ({"trainable": "head", "lora_init": "pissa"}, "lora_init requires"),
            ({"backbone_tuning": "full", "lora_init": "pissa"}, "lora_init requires"),
            (
                {"backbone_tuning": "full", "lora_scaling": "rslora"},
                "lora_scaling requires",
            ),
            ({"lora_variant": "dora", "lora_init": "pissa"}, "dora requires"),
            ({"lora_variant": "dora", "lora_plus_lr_ratio": 8}, "dora requires"),
            ({"lora_init": "pissa_niter_0"}, "training.lora_init"),
            ({"lora_plus_lr_ratio": True}, "finite positive"),
            (
                {"lora_init": "pissa", "lora_rank": 128},
                "smaller PiSSA projection dimension",
            ),
        ]:
            with self.subTest(options=options):
                self.config["training"] = {**original, **options}
                self.write_model()
                report = preview(self.model)
                self.assertFalse(report["ok"])
                self.assertIn(message, report["conflicts"][0]["message"])

    def test_only_selected_parameter_groups_change(self):
        import torch
        from puzuo.training.runner import training_optimizer

        save_tiny_qwen3(self.base)
        for target, tuning, expected in [
            ("all", "lora", {"lora", "head"}),
            ("backbone", "lora", {"lora"}),
            ("all", "full", {"backbone", "head"}),
            ("backbone", "full", {"backbone"}),
            ("head", None, {"head"}),
        ]:
            with self.subTest(target=target, tuning=tuning):
                config = self.config["training"]
                config["trainable"] = target
                if tuning is None:
                    config.pop("backbone_tuning")
                else:
                    config["backbone_tuning"] = tuning
                self.write_model()
                before = {}

                def capture(decider, settings):
                    for name, parameter in decider.named_parameters():
                        group = (
                            "head"
                            if name.startswith("head.")
                            else "lora"
                            if "lora_" in name
                            else "backbone"
                        )
                        before[name] = (group, parameter, parameter.detach().clone())
                    return training_optimizer(decider, settings)

                with patch(
                    "puzuo.training.runner.training_optimizer", side_effect=capture
                ):
                    self.train()
                changed = {
                    group
                    for group, param, old in before.values()
                    if not torch.equal(param.detach(), old)
                }
                self.assertEqual(changed, expected)

    def test_head_only_rejects_explicit_backbone_tuning(self):
        self.config["training"].update(trainable="head", backbone_tuning="full")
        self.write_model()
        with (
            self.assertRaises(SystemExit),
            redirect_stderr(StringIO()),
            redirect_stdout(StringIO()) as out,
        ):
            main(["check", str(self.model), "--json"])
        self.assertIn("omit training.backbone_tuning", out.getvalue())

    def assert_frozen_cache_hit(self, expected, *, device="cpu"):
        from puzuo.training.features import extract_features

        self.write_model()
        with patch(
            "puzuo.training.features.extract_features", wraps=extract_features
        ) as extract:
            run = self.train(device=device)
        summary = json.loads((run / "logs/metrics.jsonl").read_text().splitlines()[-1])
        self.assertIs(summary["feature_cache_hit"], expected)
        self.assertEqual(extract.call_count, 0 if expected else 1)

    def test_frozen_features_follow_template_readout_and_backend(self):
        save_tiny_qwen3(self.base)
        self.config["training"]["trainable"] = "head"
        self.assert_frozen_cache_hit(False)
        self.assert_frozen_cache_hit(True)

        prompt = self.prompt.read_text()
        self.prompt.write_text(prompt.replace("Material:", "Context:"))
        self.assert_frozen_cache_hit(False)
        self.prompt.write_text(prompt)
        self.config["readout"] = "question-mean"
        self.assert_frozen_cache_hit(False)
        self.config["readout"] = "question-last"
        self.config["training"]["attention_backend"] = "eager"
        self.assert_frozen_cache_hit(False)

        self.config["training"]["attention_backend"] = "sdpa"
        self.assert_frozen_cache_hit(True)

    def test_frozen_features_follow_device(self):
        import torch

        if not torch.cuda.is_available():
            self.skipTest("CPU/CUDA feature cache isolation requires a CUDA device")
        save_tiny_qwen3(self.base)
        self.config["training"]["trainable"] = "head"
        self.assert_frozen_cache_hit(False)
        self.assert_frozen_cache_hit(False, device="cuda:0")
        self.assert_frozen_cache_hit(True, device="cuda:0")
        self.assert_frozen_cache_hit(True)

    def test_print_run_dir_only_reports_completed_training(self):
        from puzuo.runs.snapshot import read_definition

        save_tiny_qwen3(self.base)
        self.config["training"]["trainable"] = "backbone"
        self.write_model()
        with redirect_stderr(StringIO()) as progress:
            output = self.command("train", self.model, "--device", "cpu")
        run = self.output / "v1"
        self.assertEqual(output, f"{run}\n")
        self.assertIn("checkpoints/step-", progress.getvalue())
        self.assertNotIn("ETA ", progress.getvalue())
        self.assertNotIn("\r", progress.getvalue())
        self.assertNotIn(b"\r", (run / "logs/train.log").read_bytes())
        row = json.loads((run / "logs/metrics.jsonl").read_text().splitlines()[0])
        self.assertEqual(set(row["learning_rates"]), {"lora"})
        self.assertEqual(row["loss_mean"], row["loss"])
        self.assertGreater(row["grad_norm"], 0)
        self.assertIsNone(row["allocated_bytes"])
        self.assertIn("Training plan", progress.getvalue())
        self.assertIn("Training complete", progress.getvalue())
        self.assertIn("puzuo evaluate", progress.getvalue())
        from puzuo.inference import DecisionModel
        from puzuo.recipe.model_directory import load_model

        with self.assertRaisesRegex(ValueError, "puzuo export"):
            DecisionModel(run, device="cpu")
        with self.assertRaisesRegex(ValueError, "run snapshot"):
            load_model(run / "run.yaml")
        self.assertEqual(read_definition(run)["training"]["trainable"], "backbone")
        external_report = self.root / "ci" / "evaluation.json"
        report = json.loads(
            self.command(
                "evaluate", run, "--device", "cpu", "--output", external_report
            )
        )
        summary = json.loads(self.command("runs", "show", run, "--json"))
        self.assertEqual(summary["reports"], [str(external_report)])
        self.assertTrue(summary["resumable"])
        self.assertEqual(report["head"], "linear")
        self.assertEqual(report["trainable"], "backbone")
        self.config["data"]["group_material"] = False
        self.write_model()
        with (
            redirect_stderr(StringIO()) as errors,
            redirect_stdout(StringIO()) as output,
            self.assertRaises(SystemExit),
        ):
            main(["train", str(self.model), "--device", "cpu"])
        self.assertEqual(output.getvalue(), "")
        self.assertIn("unknown data options: group_material", errors.getvalue())

    def test_relative_inputs_and_output_resolution_from_a_model_directory(self):
        from puzuo.recipe.model_directory import load_model

        os.chdir(self.model)
        self.assertEqual(load_model(Path(".")).experiment.output_dir, self.output)
        self.config.pop("name")
        self.write_model()
        self.assertEqual(
            load_model(Path(".")).experiment.output_dir,
            self.root / "outputs" / self.model.name,
        )
        self.config["output"] = "../custom-output"
        self.write_model()
        settings = load_model(Path(".")).experiment
        self.assertEqual(settings.output_dir, self.root / "custom-output")
        self.assertEqual(settings.data_files["train"], self.model / "train.jsonl")

    def test_recipes_share_project_outputs_at_any_depth(self):
        from puzuo.recipe.model_directory import load_model

        recipes = self.root / "recipes"
        flat = recipes / "review.yaml"
        nested = recipes / "experiments" / "review" / "model.yaml"
        for manifest in (flat, nested):
            manifest.parent.mkdir(parents=True, exist_ok=True)
            manifest.write_text("{}\n")
        os.chdir(nested.parent)
        for path in (flat, Path("."), Path("model.yaml")):
            settings = load_model(path, require_train=False).experiment
            self.assertEqual(settings.output_dir, self.root / "outputs" / "review")
        nested.write_text("output: ./custom-output\n")
        settings = load_model(nested, require_train=False).experiment
        self.assertEqual(settings.output_dir, nested.parent / "custom-output")

    def test_full_check_counts_all_splits_and_sample_needs_no_train(self):
        from puzuo.check import preview
        from puzuo.recipe.model_directory import load_model

        save_tiny_qwen3(self.base)
        expected = load_model(self.model).experiment.output_dir
        os.chdir(self.model)
        self.assertEqual(
            load_model(self.model / "model.yaml").experiment.output_dir, expected
        )
        train = self.model / "train.jsonl"
        train.write_text(train.read_text() * 3 + "{}\n")
        full = preview(self.model)
        self.assertFalse(full["ok"])
        self.assertIn("train.jsonl:4", full["conflicts"][0]["message"])
        self.assertEqual(full["coverage"]["splits"]["train"]["records"], 3)
        train.unlink()
        sample = self.model / "request.json"
        sample.write_text(json.dumps(self.record))
        self.config.pop("data")
        self.config["training"]["eval_steps"] = 1
        self.write_model()
        report = preview(self.model, sample)
        self.assertTrue(report["ok"], report["conflicts"])
        self.assertEqual(report["coverage"]["scope"], "sample")
        self.assertFalse(report["coverage"]["model_shapes"])
        self.assertEqual(report["coverage"]["splits"], {})

    def test_preview_line_and_inspect_report(self):
        save_tiny_qwen3(self.base)
        path = self.model / "validation.jsonl"
        path.write_text("\n" + path.read_text())
        report = json.loads(
            self.command(
                "check", self.model, "--split", "validation", "--line", 2, "--json"
            )
        )
        self.assertEqual(
            report["coverage"]["splits"], {"validation": {"records": 1, "views": 1}}
        )
        self.assertIn("validation status", report["samples"][0]["q"]["prompt"])
        self.assertEqual(
            report["component_sources"]["labels/standard"]["selection"], "default"
        )
        self.assertEqual(
            report["component_sources"]["templates/inspection-prompt"]["selection"],
            "explicit",
        )
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self.command("check", self.model, "--split", "validation", "--line", 1)
        output = self.root / "inspect.json"
        data = json.loads(self.command("inspect", self.model, "--output", output))
        self.assertEqual(data, json.loads(output.read_text()))
        self.assertEqual(data["components"], str(self.prompt_components))
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self.command("inspect", self.model, "--output", output)

    def test_external_and_multiple_evaluation_sets(self):
        from puzuo.recipe.configuration import file_sha256

        save_tiny_qwen3(self.base)
        run = self.train()
        self.prompt_components.rename(self.root / "retired-components")
        fresh = self.root / "unseen.jsonl"
        fresh.write_text(json.dumps(self.record) + "\n")
        with patch("torch.cuda.is_available", return_value=False):
            ext = json.loads(self.command("evaluate", run, "--data", fresh))
        self.assertEqual(
            (ext["split"], ext["source_sha256"], ext["device"]),
            ("external", file_sha256(fresh), "cpu"),
        )
        moved = (self.model / "validation.jsonl").rename(self.root / "moved.jsonl")
        relocated = json.loads(
            self.command("evaluate", run, "--device", "cpu", "--data", moved)
        )
        pattern = self.root / "{split}.predictions.jsonl"
        destination = self.root / "scores.json"
        multiple = json.loads(
            self.command(
                "evaluate",
                run,
                "--device",
                "cpu",
                "--split",
                "validation,test",
                "--predictions",
                pattern,
                "--output",
                destination,
            )
        )
        self.assertEqual(multiple, json.loads(destination.read_text()))
        self.assertEqual(set(multiple["splits"]), {"validation", "test"})
        self.assertEqual(
            multiple["splits"]["validation"]["metrics"], relocated["metrics"]
        )
        for name, item in multiple["splits"].items():
            prediction = json.loads(
                (self.root / f"{name}.predictions.jsonl").read_text()
            )
            self.assertEqual(prediction["source_sha256"], item["source_sha256"])
        for flags in (
            ("--split", "test", "--data", fresh),
            ("--split", "validation,test", "--predictions", fresh),
            (
                "--split",
                "validation,test",
                "--predictions",
                pattern,
                "--output",
                self.root / "new.json",
            ),
        ):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.command("evaluate", run, *flags)
        self.assertFalse((self.root / "new.json").exists())
        with (
            patch("puzuo.evaluate.run_base") as weights,
            redirect_stderr(StringIO()) as error,
            self.assertRaises(SystemExit),
        ):
            self.command("evaluate", run, "--split", "calibration")
        weights.assert_not_called()
        self.assertIn("no recorded calibration split", error.getvalue())
        self.assertIn("--data FILE", error.getvalue())

    def test_project_can_mix_local_and_bundled_components(self):
        from puzuo.core.catalog import BUNDLED_COMPONENTS
        from puzuo.recipe.model_directory import load_model

        self.prompt_components.rename(self.root / "retired-components")
        self.config.update(template="independent", head="linear")
        self.write_model()
        self.assertEqual(load_model(self.model).component_dir, BUNDLED_COMPONENTS)
        self.command("components", "new", "head", "local-head")
        self.config.update(head="local-head")
        self.write_model()
        model = load_model(self.model)
        self.assertEqual(
            model.sources["head"], self.prompt_components / "heads/local_head.py"
        )
        self.assertEqual(
            model.sources["template"],
            self.prompt_components / "templates/independent/independent.jinja",
        )
        model.sources["template"].unlink()
        self.assertTrue(
            load_model(self.model)
            .sources["template"]
            .is_relative_to(BUNDLED_COMPONENTS)
        )

    def test_output_collision_precedes_loading_and_keeps_both_destinations(self):
        output = self.root / "summary.json"
        pred = self.root / "predictions.jsonl"
        output.write_text("previous results")
        with redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit):
            self.command(
                "evaluate",
                self.root / "missing-run",
                "--output",
                output,
                "--predictions",
                pred,
            )
        self.assertIn("output already exists", errors.getvalue())
        self.assertEqual(output.read_text(), "previous results")
        self.assertFalse(pred.exists())

    def test_resume_uses_frozen_components_and_content_identified_data(self):
        from puzuo.cache import cache_root
        from puzuo.runs.snapshot import read_definition

        save_tiny_qwen3(self.base)
        run = self.train()
        manifest = read_definition(run)
        self.prompt_components.rename(self.root / "retired-components")
        self.model.rename(self.root / "retired-recipe")
        self.base.rename(self.root / "relocated-base")
        self.command(
            "train",
            "--resume",
            run,
            "--base",
            self.root / "relocated-base",
            "--device",
            "cpu",
            "--max-steps",
            2,
        )
        successor = self.output / "v2"
        self.assertTrue((successor / "checkpoints/step-00000002").is_dir())
        self.assertEqual(read_definition(successor)["data"], manifest["data"])
        self.assertEqual(
            len(list(cache_root().glob("prepared/*/data.jsonl"))),
            len(manifest["prepared"]),
        )

    def test_run_views_survive_prune_missing_sources_and_parent_relocation(self):
        from puzuo.data.prepared import read_prepared

        save_tiny_qwen3(self.base)
        self.config.update(template="independent", readout="question-mean")
        self.config["data"].update(
            calibration="calibration.jsonl",
            choice_strategy="both",
            snapshot_prepared=True,
        )
        self.write_model()
        for split in ("train", "validation", "test", "calibration"):
            row = {
                "state": f"{split} case",
                "questions": {
                    "q": {
                        "type": "choice",
                        "instructions": "Which?",
                        "criteria": {"left": "Left", "right": "Right"},
                    }
                },
                "targets": {"q": "left"},
            }
            (self.model / f"{split}.jsonl").write_text(json.dumps(row) + "\n")
        run = self.train()
        views = {p.stem: p.stat().st_size for p in (run / "prepared").glob("*.jsonl")}
        self.assertEqual(
            set(views),
            {"train", "train-evaluation", "validation", "test", "calibration"},
        )
        training, evaluated = [
            read_prepared(run / "prepared" / name)[1]
            for name in ("train.jsonl", "train-evaluation.jsonl")
        ]
        self.assertGreater(len(training), len(evaluated))
        self.model.rename(self.root / "moved-sources")
        pruned = json.loads(self.command("cache", "prune", "--older-than", 0, "--json"))
        self.assertGreater(pruned["groups"]["prepared"]["entries"], 0)
        self.assertEqual(
            json.loads(self.command("cache", "size", "--json"))["groups"]["prepared"][
                "entries"
            ],
            0,
        )
        output = self.root / "outside/report.json"
        report = json.loads(
            self.command(
                "evaluate",
                run,
                "--split",
                "train,validation,test,calibration",
                "--output",
                output,
                "--device",
                "cpu",
            )
        )
        summary = json.loads(self.command("runs", "show", run, "--json"))
        self.assertEqual(summary["prepared_bytes"], views)
        latest = summary["latest_evaluation"]
        self.assertEqual(
            (latest["path"], latest["step"], latest["saved_at"]),
            (str(output), 1, report["saved_at"]),
        )
        for split, part in report["splits"].items():
            metrics = latest["splits"][split]["choice"]
            self.assertEqual(metrics["count"], 1)
            self.assertEqual(metrics["accuracy"], part["metrics"]["choice"]["accuracy"])
            self.assertEqual(
                metrics["temperature"], part["temperature"].get("choice", 1.0)
            )
        self.command("export", run, "--device", "cpu")
        deployed = json.loads((run / "export/decision_config.json").read_text())
        provenance = json.loads((run / "provenance/export.json").read_text())
        self.assertEqual(provenance["calibration"]["method"], "fitted")
        self.assertEqual(
            deployed["temperature"], report["splits"]["validation"]["temperature"]
        )
        child = Path(
            self.command(
                "train", "--resume", run, "--max-steps", 2, "--device", "cpu"
            ).strip()
        )
        run.rename(self.root / "archived-parent")
        self.assertTrue((child / "checkpoints/step-00000002").is_dir())
        child_summary = json.loads(self.command("runs", "show", child, "--json"))
        self.assertEqual(child_summary["prepared_bytes"], views)
        step = json.loads((child / "logs/metrics.jsonl").read_text().splitlines()[0])
        self.assertEqual((step["step"], step["total_steps"]), (2, 2))
        resumed_events = [
            json.loads(line)
            for line in (child / "logs/events.jsonl").read_text().splitlines()
        ]
        self.assertEqual(resumed_events[1]["event"], "training_started")
        self.assertEqual(resumed_events[1]["step"], 1)
        self.assertEqual(step["loss_mean"], step["loss"])
        parent_step = json.loads(
            (self.root / "archived-parent/logs/metrics.jsonl")
            .read_text()
            .splitlines()[0]
        )
        self.assertGreater(step["questions_seen"], parent_step["questions_seen"])
        self.assertAlmostEqual(
            step["tokens_per_second"] * step["elapsed_seconds"],
            step["forward_tokens"] - parent_step["forward_tokens"],
        )
        self.command("evaluate", child, "--split", "test", "--device", "cpu")
        self.assertEqual(
            json.loads(self.command("cache", "size", "--json"))["groups"]["prepared"][
                "entries"
            ],
            0,
        )

    def test_cache_only_prepared_views_rebuild_when_needed(self):
        from puzuo.runs.snapshot import read_definition, run_split

        save_tiny_qwen3(self.base)
        run = self.train()
        saved = read_definition(run)
        self.assertFalse(saved["snapshot_prepared"])
        self.assertFalse((run / "prepared").exists())
        cached = run_split(run, saved, "validation")
        before = cached.read_bytes()
        cached.unlink()
        cached.with_name("preparation.json").unlink()
        cached.parent.rmdir()
        self.command("evaluate", run, "--device", "cpu")
        self.assertEqual(cached.read_bytes(), before)
        child = Path(
            self.command(
                "train", "--resume", run, "--max-steps", 2, "--device", "cpu"
            ).strip()
        )
        self.assertFalse((child / "prepared").exists())
        self.assertTrue((child / "checkpoints/step-00000002").is_dir())

    def test_export_contract_and_file_fingerprints(self):
        from puzuo.artifacts.deployment import load_deployment, write_json
        from puzuo.inference import DecisionModel

        save_tiny_qwen3(self.base)
        self.config["template"] = "independent"
        self.config["types"] = ["noul"]
        self.config["prompt"] = {
            "score_anchor": self.anchor,
            "binary_text": {"false": "Reject", "true": "Accept"},
        }
        self.write_model()
        run = self.train()
        self.command("export", run, "--device", "cpu")
        portable = (run / "export").rename(self.root / "portable")
        config_file = portable / "decision_config.json"
        config_bytes = config_file.read_bytes()
        spec = json.loads(config_bytes)
        self.assertEqual(spec["format_id"], "puzuo-decision-v1")
        self.assertNotIn("schema_version", spec)
        self.assertEqual(spec["prompt"]["score_anchor"], self.anchor)
        self.assertNotIn("binary_text", spec["prompt"])
        self.assertNotIn("material_separator", spec["prompt"])
        self.assertNotIn("model_type", (portable / "prompt.jinja").read_text())
        self.assertEqual(spec["tasks"], {"noul": {"start": 0, "count": 2}})
        self.assertEqual(spec["head"]["rows"], ["A", "B"])
        self.assertRegex(spec["head"]["implementation_sha256"], r"^[0-9a-f]{64}$")
        self.assertFalse({"body", "question_schema", "calibration"} & set(spec))
        self.assertNotIn("initialization", spec["head"])
        self.assertNotIn("lora_target_modules", spec["backbone"])
        self.assertFalse((portable / "components").exists())
        model = DecisionModel(portable, device="cpu")
        result = model.predict(self.record)
        self.assertIn("q", result["answers"])
        self.assertEqual(result["model"], spec["name"])

        source = self.prompt_components / "heads/linear.py"
        original = source.read_bytes()
        self.assertEqual(
            (run / "components/heads/linear/__init__.py").read_bytes(), original
        )
        source.write_bytes(original + b"\n# Changed head\n")
        with self.assertRaisesRegex(
            ValueError, "implementation differs from the exported fingerprint"
        ):
            DecisionModel(portable, device="cpu")
        (portable / "pyproject.toml").touch()
        (portable / "components").mkdir()
        with (
            patch.object(Path, "cwd", return_value=portable),
            self.assertRaisesRegex(ValueError, "project directory outside the export"),
        ):
            load_deployment(portable, trust_export_code=False)
        (portable / "components").rmdir()
        (portable / "pyproject.toml").unlink()
        with (
            TemporaryDirectory() as deployment_host,
            patch.object(Path, "cwd", return_value=Path(deployment_host)),
        ):
            self.assertEqual(
                DecisionModel(portable, device="cpu").predict(self.record), result
            )

        question = dict(self.record["questions"]["q"])
        del question["criteria"]
        with self.assertRaisesRegex(
            ValueError, "noul criteria must provide both false and true"
        ):
            model.predict({**self.record, "questions": {"q": question}})

        write_json(config_file, {**spec, "format_id": "other-framework"})
        with self.assertRaisesRegex(ValueError, "unsupported deployment format_id"):
            load_deployment(portable, trust_export_code=False)

        unmarked = dict(spec)
        del unmarked["format_id"]
        for previous in (
            {**unmarked, "schema_version": 2},
            {**spec, "format_id": "puzuo-decision", "schema_version": 2},
        ):
            with self.subTest(format_id=previous.get("format_id")):
                write_json(config_file, previous)
                with self.assertRaisesRegex(
                    ValueError, "unsupported deployment format_id"
                ):
                    load_deployment(portable, trust_export_code=False)

        config_file.write_bytes(config_bytes)

        weights = portable / "model.safetensors"
        weights.rename(weights.with_suffix(".backup"))
        with self.assertRaisesRegex(ValueError, "model.safetensors: expected a file"):
            DecisionModel(portable, device="cpu")
        weights.with_suffix(".backup").rename(weights)
        size = weights.stat().st_size
        with weights.open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "model.safetensors: SHA-256 differs"):
            DecisionModel(portable, device="cpu")
        with weights.open("r+b") as stream:
            stream.truncate(size)

        tokenizer = portable / "tokenizer.json"
        tokenizer.write_text(tokenizer.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "tokenizer files differ"):
            DecisionModel(portable, device="cpu")

    def test_export_integrity_covers_weight_index_and_all_referenced_shards(self):
        from puzuo.artifacts.deployment import (
            INTEGRITY_FILES,
            check_integrity,
            write_integrity,
        )

        directory = self.root / "sharded-export"
        directory.mkdir()
        for filename in (*INTEGRITY_FILES, "tokenizer.json"):
            (directory / filename).write_bytes(b"{}")
        first = directory / "model-00001-of-00002.safetensors"
        second = directory / "model-00002-of-00002.safetensors"
        first.write_bytes(b"first")
        second.write_bytes(b"second")
        index = directory / "model.safetensors.index.json"
        content = json.dumps(
            {"weight_map": {"q": first.name, "k": first.name, "v": second.name}}
        )
        index.write_text(content)
        write_integrity(directory)
        files = json.loads((directory / "integrity.json").read_text())["files_sha256"]
        self.assertEqual(
            set(files), {*INTEGRITY_FILES, index.name, first.name, second.name}
        )
        check_integrity(directory)

        index.write_text(content + "\n")
        with self.assertRaisesRegex(
            ValueError, "model.safetensors.index.json: SHA-256 differs"
        ):
            check_integrity(directory)
        index.write_text(content)
        second.write_bytes(b"edited")
        with self.assertRaisesRegex(
            ValueError, "model-00002-of-00002.safetensors: SHA-256 differs"
        ):
            check_integrity(directory)

    def test_specialized_pointwise_prompt_keeps_rendering_for_active_views(self):
        from puzuo.core.pointwise import deployment_views
        from puzuo.core.templates import DecisionPrompt
        from puzuo.inference import DecisionModel
        from puzuo.runs.snapshot import read_definition

        save_tiny_qwen3(self.base)
        self.config.update(
            template="independent",
            readout="question-mean",
            types=["noul", "choice"],
            deployment={"choice_strategy": "pointwise"},
            prompt={"binary_text": {"false": "Reject", "true": "Accept"}},
        )
        self.config["data"]["choice_strategy"] = "both"
        self.write_model()
        run = self.train()
        self.command("export", run, "--device", "cpu")
        export = run / "export"
        model = DecisionModel(export, device="cpu")
        original = DecisionPrompt(
            model.prompt.tokenizer, read_definition(run)["decision"]
        )
        request = {
            "state": self.record["state"],
            "questions": {
                **self.record["questions"],
                "pick": {
                    "type": "choice",
                    "instructions": "Choose",
                    "criteria": {"x": "one", "y": "two"},
                },
            },
        }
        expanded, _ = deployment_views(request, "pointwise", model.prompt)
        for key, question in expanded["questions"].items():
            before = original.render(request["state"], key, question)
            after = model.prompt.render(request["state"], key, question)
            self.assertEqual(
                (before.text, before.input_ids), (after.text, after.input_ids)
            )
            if "_candidate" in question:
                self.assertIn("A. Reject\nB. Accept", after.text)
        self.assertEqual(set(model.predict(request)["answers"]), {"q", "pick"})
        template = (export / "prompt.jinja").read_text()
        self.assertNotIn("model_type", template)
        self.assertNotIn("question.anchor", template)
        with self.assertRaisesRegex(ValueError, "this export uses pointwise"):
            model.predict(request, choice_strategy="listwise")

    def test_deployment_noncontiguous_rows_keep_the_exact_order(self):
        from types import SimpleNamespace

        from puzuo.artifacts.deployment import deployment_tasks, row_selection

        rows = ["A", "B", "C", "D"]
        prompt = SimpleNamespace(
            row_of={label: i for i, label in enumerate(rows)},
            view_labels={"noul": ["C", "A"], "choice": rows},
        )
        tasks = {kind: row_selection(prompt, kind) for kind in prompt.view_labels}
        self.assertEqual(
            tasks,
            {
                "noul": {"indices": [2, 0]},
                "choice": {"start": 0, "count": 4},
            },
        )
        spec = {"tasks": tasks, "choice_strategy": "listwise"}
        self.assertEqual(
            deployment_tasks(spec, rows)["labels"],
            prompt.view_labels,
        )
        tasks["noul"] = {"indices": [2, 2]}
        with self.assertRaisesRegex(ValueError, "distinct valid head row indices"):
            deployment_tasks(spec, rows)

    def test_yaml_configurations_share_a_directory_and_keep_only_requested_checkpoints(
        self,
    ):
        from puzuo.inference import DecisionModel
        from puzuo.cache import cache_root
        from puzuo.runs.snapshot import read_definition

        save_tiny_qwen3(self.base)
        first = self.model / "quick.yaml"
        second = self.model / "long.yaml"
        self.config["training"].update(
            epochs=3,
            max_steps=3,
            save_steps=1,
            save_total_limit=2,
            eval_steps=1,
            export_on_finish=True,
        )
        first.write_text(json.dumps({**self.config, "name": "quick"}))
        second.write_text(
            json.dumps(
                {
                    **self.config,
                    "name": "long",
                    "training": {
                        **self.config["training"],
                        "save_total_limit": 0,
                        "export_on_finish": False,
                    },
                }
            )
        )
        for manifest in (first, second):
            check = json.loads(self.command("check", manifest, "--json"))
            self.assertTrue(check["ok"])
            self.assertEqual(check["model"], str(manifest))
            self.command("train", manifest, "--device", "cpu")
        run = self.root / "outputs/quick/v1"
        self.assertEqual(
            {path.name for path in run.iterdir()},
            {
                "run.yaml",
                "logs",
                "checkpoints",
                "components",
                "export",
                "provenance",
            },
        )
        self.assertEqual(read_definition(run)["model"], str(first))
        self.assertIn("Validation  /  step 3", (run / "logs/train.log").read_text())
        history = [
            json.loads(line)
            for line in (run / "logs/metrics.jsonl").read_text().splitlines()
        ]
        self.assertEqual(history.pop()["event"], "training_summary")
        self.assertEqual(
            [(row["event"], row["step"]) for row in history],
            [(event, step) for step in (1, 2, 3) for event in ("train", "validation")],
        )
        self.assertEqual(set(history[0]["learning_rates"]), {"head", "lora"})
        self.assertEqual(history[-1]["metrics"]["noul"]["count"], 1)
        self.assertEqual(history[-1]["choice_strategy"], "listwise")
        self.assertEqual(
            sorted(path.name for path in (run / "checkpoints").iterdir()),
            ["step-00000002", "step-00000003"],
        )
        latest = run / "checkpoints/step-00000003"
        self.assertEqual(
            {path.name for path in latest.iterdir()},
            {
                "adapter_config.json",
                "adapter_model.safetensors",
                "decision_head.safetensors",
                "training_state.pt",
                "checksums.json",
            },
        )
        self.assertTrue((run / "components/heads/linear/__init__.py").is_file())
        self.assertFalse((run / "export/components").exists())
        self.assertEqual(
            {path.name for path in (run / "logs").iterdir()},
            {"train.log", "metrics.jsonl", "events.jsonl"},
        )
        self.assertIn(
            "q",
            DecisionModel(run / "export", device="cpu").predict(self.record)["answers"],
        )
        with self.assertRaisesRegex(ValueError, "--model .*export"):
            DecisionModel(run, device="cpu")
        self.assertFalse((run / "reports").exists())
        other = self.root / "outputs/long/v1"
        (final,) = (other / "checkpoints").iterdir()
        self.assertEqual(final.name, latest.name)
        self.assertFalse((final / "training_state.pt").exists())
        self.assertFalse((other / "export").exists())
        prepared = cache_root() / "prepared"
        self.assertEqual(len(list(prepared.glob("*/data.jsonl"))), 3)
        report = json.loads(
            self.command("evaluate", run, "--split", "test", "--device", "cpu")
        )
        self.assertEqual(Path(report["checkpoint"]), latest)
        self.assertEqual(len(list(prepared.glob("*/data.jsonl"))), 3)
        previous = run / "checkpoints/step-00000002"
        report = json.loads(
            self.command("evaluate", previous, "--split", "test", "--device", "cpu")
        )
        self.assertEqual(Path(report["checkpoint"]), previous)
        self.assertFalse((run / "reports").exists())

    def test_terminal_reports_and_machine_output(self):
        from puzuo.cli.terminal import unstyled

        class Terminal(StringIO):
            def isatty(self):
                return True

        def terminal(*args):
            with redirect_stdout(Terminal()) as output:
                main(list(map(str, args)))
            return output.getvalue()

        save_tiny_qwen3(self.base)
        checked = unstyled(terminal("check", self.model))
        self.assertIn("Puzuo  /  Check", checked)
        self.assertIn("Training preview", checked)
        self.assertNotIn("train status:", checked)
        self.assertIn(
            "train status:",
            terminal("check", self.model, "--split", "train", "--line", 1),
        )
        self.assertTrue(json.loads(terminal("check", self.model, "--json"))["ok"])
        self.assertFalse(self.output.exists())

        run = self.train()
        self.assertEqual(
            {f.name for f in (run / "logs").iterdir()},
            {"events.jsonl", "metrics.jsonl", "train.log"},
        )
        args = ("evaluate", run, "--device", "cpu")
        result = json.loads(terminal(*args, "--json"))
        self.assertFalse((run / "reports").exists())
        report = run / "reports" / "scores.json"
        summary = unstyled(
            terminal(*args, "--split", "validation,test", "--output", report)
        )
        self.assertIn("Puzuo  /  Evaluate", summary)
        self.assertEqual(summary.count("Accuracy"), 2)
        self.assertIn("scores.json", summary)
        saved = json.loads(report.read_text())
        self.assertEqual(saved["splits"]["validation"]["metrics"], result["metrics"])
        self.assertNotIn("source_sha256", summary)

        exported = unstyled(terminal("export", run, "--device", "cpu"))
        self.assertIn("Puzuo  /  Export", exported)
        self.assertIn("Export complete", exported)
        self.assertIn("Calibration", exported)
        comparison = terminal(
            "evaluate",
            run / "export",
            "--data",
            self.model / "test.jsonl",
            "--compare",
            run / "export",
            "--device",
            "cpu",
        )
        self.assertIn("Answer agreement", comparison)
        self.assertIn("100.00%", comparison)
        listing = unstyled(terminal("runs", "list", self.output))
        self.assertIn("Puzuo  /  Runs", listing)
        self.assertIn("Completed", listing)
        details = terminal("runs", "show", run)
        self.assertIn("Latest evaluation", details)
        self.assertIn("Accuracy", details)
        self.assertIn("events.jsonl", details)
        self.assertEqual(json.loads(terminal("runs", "show", run, "--json"))["step"], 1)

    @patch.dict(os.environ, TERM="xterm-256color")
    def test_interactive_progress_is_separate_from_saved_history(self):
        class Terminal(StringIO):
            def isatty(self):
                return True

        save_tiny_qwen3(self.base)
        self.config["training"].update(
            epochs=3, max_steps=3, logging_steps=10, eval_steps=2
        )
        self.write_model()
        with redirect_stderr(Terminal()) as terminal:
            run = Path(self.command("train", self.model, "--device", "cpu").strip())
        self.assertIn("\r", terminal.getvalue())
        self.assertIn("100% 3/3", terminal.getvalue())
        log = (run / "logs/train.log").read_bytes()
        self.assertNotIn(b"\r", log)
        self.assertNotIn(b"\x1b", log)
        self.assertIn(b"100% 3/3", log)
        history = [
            json.loads(line)
            for line in (run / "logs/metrics.jsonl").read_text().splitlines()
        ]
        self.assertEqual(history.pop()["event"], "training_summary")
        self.assertEqual(
            [(row["event"], row["step"]) for row in history],
            [("train", 1), ("validation", 2), ("train", 3), ("validation", 3)],
        )
        info = json.loads(self.command("runs", "show", run, "--json"))
        self.assertEqual(info["metrics_file"], str(run / "logs/metrics.jsonl"))
        self.assertEqual(info["train_log"], str(run / "logs/train.log"))
        self.assertEqual(info["events_file"], str(run / "logs/events.jsonl"))
        events = [
            json.loads(line)
            for line in Path(info["events_file"]).read_text().splitlines()
        ]
        self.assertEqual(
            [e["event"] for e in events],
            [
                "run_started",
                "training_started",
                "train",
                "validation_started",
                "validation",
                "train",
                "validation_started",
                "validation",
                "checkpoint_started",
                "checkpoint_saved",
                "training_summary",
                "run_completed",
            ],
        )
        self.assertEqual({e["schema_version"] for e in events}, {1})
        self.assertEqual(len({e["run_id"] for e in events}), 1)
        self.assertEqual(
            [e for e in events if e["event"] in ("train", "validation")], history
        )
        self.assertEqual(events[-1]["checkpoint"], info["checkpoint"])
        self.assertEqual(events[-2]["status"], "completed")
        with redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit):
            self.train("--progress", "plain")
        self.assertIn("unrecognized arguments", errors.getvalue())

    def test_run_events_preserve_checkpoint_on_failed_export(self):
        save_tiny_qwen3(self.base)
        self.config["training"]["export_on_finish"] = True
        self.write_model()
        with (
            patch(
                "puzuo.training.runner.export_checkpoint",
                side_effect=ValueError("test export error"),
            ),
            redirect_stderr(StringIO()) as errors,
            self.assertRaises(SystemExit),
        ):
            self.train()
        run = self.output / "v1"
        events = [
            json.loads(line)
            for line in (run / "logs/events.jsonl").read_text().splitlines()
        ]
        self.assertEqual(
            [e["event"] for e in events[-4:]],
            ["checkpoint_saved", "export_started", "training_summary", "run_failed"],
        )
        self.assertEqual(events[-2]["status"], "export_failed")
        self.assertEqual(events[-1]["phase"], "export")
        self.assertTrue(Path(events[-1]["checkpoint"]).is_dir())
        self.assertIn("test export error", events[-1]["message"])
        self.assertNotIn("Training complete", errors.getvalue())

    def test_interrupt_records_last_completed_step(self):
        save_tiny_qwen3(self.base)
        self.config["training"]["eval_steps"] = 1
        self.write_model()
        with (
            patch(
                "puzuo.training.recorder.collect_questions",
                side_effect=KeyboardInterrupt,
            ),
            redirect_stderr(StringIO()),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.train()
        last = json.loads(
            (self.output / "v1/logs/events.jsonl").read_text().splitlines()[-1]
        )
        self.assertEqual(
            (last["event"], last["phase"], last["step"]),
            ("run_interrupted", "validation", 1),
        )

    def test_parallel_runs_publish_distinct_versions(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier

        from puzuo.formats import DEFINITION_FORMAT
        from puzuo.runs.snapshot import publish_run, read_definition

        existing = self.output / "v10"
        existing.mkdir(parents=True)
        (existing / "definition.lock").write_text("previous run")
        (self.output / "v2").mkdir()
        (self.output / "prepared").mkdir()
        pending = [self.root / f"pending-{index}" for index in range(2)]
        for path in pending:
            path.mkdir()
        ready = Barrier(2, timeout=10)
        rename = Path.rename

        def simultaneous_rename(path, target):
            if target.name == "v11":
                ready.wait()
            return rename(path, target)

        def publish(path):
            return publish_run(
                path, self.output, {"format": DEFINITION_FORMAT, "fixture": path.name}
            )

        with (
            patch.object(Path, "rename", simultaneous_rename),
            ThreadPoolExecutor(2) as pool,
        ):
            runs = list(pool.map(publish, pending))
        self.assertEqual({run.name for run in runs}, {"v11", "v12"})
        for path, run in zip(pending, runs):
            lock = read_definition(run)
            self.assertEqual(lock["fixture"], path.name)
            self.assertEqual(run.name, f"v{lock['version']}")
        self.assertEqual((existing / "definition.lock").read_text(), "previous run")

    def test_repository_example_uses_a_single_config_for_all_three_tasks(self):
        from puzuo.core.catalog import BUNDLED_COMPONENTS
        from puzuo.recipe.configuration import definition
        from component_matrix import smoke_recipe

        repo = Path(__file__).resolve().parents[1]
        self.prompt_components.rename(self.root / "retired-components")
        from puzuo.core.component_manifest import init_components

        init_components(self.prompt_components, BUNDLED_COMPONENTS)
        example = self.root / "recipes" / "example"
        copytree(repo / "recipes" / "example", example)
        copytree(repo / "data" / "example", self.root / "data" / "example")
        self.assertEqual(
            sorted(path.name for path in example.glob("*.yaml")), ["model.yaml"]
        )
        save_tiny_qwen3(self.base)
        manifest = example / "model.yaml"
        config = definition(manifest)
        config["backbone"]["path"] = str(self.base)
        manifest.write_text(json.dumps(config), encoding="utf-8")
        report = json.loads(self.command("check", example, "--json"))
        self.assertTrue(report["ok"])
        self.assertEqual(set(report["resolved"]["tasks"]), {"noul", "choice", "score"})
        self.assertEqual(Path(report["output"]), self.root / "outputs" / config["name"])
        self.assertEqual(
            report["sources"]["template"],
            str(self.prompt_components / "templates/independent/independent.jinja"),
        )
        self.assertEqual(
            set(report["previews"]), {"needs_review", "next_action", "priority"}
        )
        self.assertTrue(
            all("mean_range" in preview for preview in report["previews"].values())
        )
        expected = {
            "needs_review": ["No review needed", "Manual review needed"],
            "next_action": [
                "Process the request",
                "Return for missing information",
                "Send for manual review",
            ],
            "priority": ["Low", "Medium", "High"],
        }
        for question, descriptions in expected.items():
            for label, description in zip("ABC", descriptions):
                self.assertIn(
                    f"{label}. {description}", report["previews"][question]["prompt"]
                )
        with redirect_stdout(StringIO()):
            self.assertTrue(smoke_recipe(example))

    def test_project_components_snapshots_a_head_and_its_helpers_for_export(self):
        from puzuo.inference import DecisionModel
        from puzuo.runs.snapshot import read_definition

        save_tiny_qwen3(self.base)
        component_dir = self.root / "components"
        heads = component_dir / "heads"
        head_dir = heads / "project_implementation"
        head_dir.mkdir()
        source = head_dir / "__init__.py"
        source.write_text(
            "class OwnHead:\n"
            "    interface_version = 1\n"
            "    def validate(self, options):\n"
            "        if type(options.get('width')) is not int:\n"
            "            raise ValueError('width is required')\n"
            "    def build(self, input_size, output_size, options):\n"
            "        from .helper import build\n"
            "        return build(input_size, output_size, options['width'])\n"
            'COMPONENTS = {"own-head": OwnHead}\n'
        )
        helper = head_dir / "helper.py"
        helper.write_text(
            "from torch import nn\n"
            "def build(input_size, output_size, width):\n"
            "    return nn.Sequential(nn.Linear(input_size, width), nn.Tanh(), nn.Linear(width, output_size))\n"
        )
        with redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit):
            self.command("components", "init")
        self.assertIn("already exists", errors.getvalue())

        template = component_dir / "templates/independent/independent.jinja"
        labels = component_dir / "labels/inspection.json"
        labels.write_text(
            '{"name": "inspection", "labels": {"noul": ["Reject", "Accept"]}}'
        )
        with template.open("a") as stream:
            stream.write("\nReview from the project component directory.\n")
        components_report = json.loads(self.command("components", "check", "--json"))
        self.assertTrue(components_report["ok"], components_report["issues"])
        # Listing and model compilation only execute the implementations they need.
        (heads / "other.py").write_text(
            'COMPONENTS = {"unselected": object}\nraise RuntimeError("unselected component")\n'
        )
        self.assertIn(
            "own-head",
            self.command("components", "list", "--kind", "heads"),
        )
        self.config.update(
            template="independent",
            readout="question-mean",
            types=["noul"],
            labels="inspection",
            head={"name": "own-head", "options": {"width": 12}},
        )
        self.write_model()
        report = json.loads(self.command("check", self.model, "--json"))
        self.assertTrue(report["ok"])
        self.assertEqual(report["resolved"]["head"]["width"], 12)
        self.assertEqual(report["extensions"]["heads/own-head"]["path"], str(source))
        self.assertEqual(report["sources"]["template"], str(template))
        self.assertEqual(report["sources"]["labels"], str(labels))
        self.assertIn("Accept. Passed", report["previews"]["q"]["prompt"])
        run = self.train()
        self.assertTrue(
            (run / "checkpoints/step-00000001/adapter_config.json").is_file()
        )
        saved_run = read_definition(run)
        self.assertIn("heads/own-head", saved_run["decision"]["component_code"])
        self.assertEqual(
            set(saved_run["decision"]["data_components"]),
            {"labels/inspection", "templates/independent"},
        )
        self.assertTrue((run / "components/heads/own-head/helper.py").is_file())
        renamed = head_dir.rename(head_dir.with_name("relocated_head"))
        source, helper = renamed / source.name, renamed / helper.name
        contents = source.read_text()
        source.write_text(contents + "\n# Changed implementation.\n")
        self.command("evaluate", run, "--device", "cpu")
        external = run / "export-external"
        self.command("export", run, "--device", "cpu", "--output", external)
        self.assertFalse((external / "components").exists())
        with self.assertRaisesRegex(
            ValueError, "implementation differs from the exported fingerprint"
        ):
            DecisionModel(external, device="cpu")
        source.write_text(contents)
        expected = DecisionModel(external, device="cpu").predict(self.record)
        source.write_text(contents + "\n# Changed implementation.\n")
        self.command("export", run, "--device", "cpu", "--include-component-code")
        source.unlink()
        helper.unlink()
        labels.unlink()
        template.write_text("{% if %}")
        merged = run / "export"
        merged_spec = json.loads((merged / "decision_config.json").read_text())
        self.assertEqual(merged_spec["tasks"]["noul"], {"start": 0, "count": 2})
        self.assertEqual(merged_spec["head"]["rows"][:2], ["Reject", "Accept"])
        provenance = json.loads((run / "provenance/export.json").read_text())
        self.assertEqual(
            provenance["component_sha256"], saved_run["decision"]["data_components"]
        )
        relocated = self.root / "relocated"
        merged.rename(relocated)
        with self.assertRaisesRegex(
            ValueError, "export contains component Python code"
        ):
            DecisionModel(relocated, device="cpu")
        model = DecisionModel(relocated, device="cpu", trust_export_code=True)
        self.assertEqual(model.predict(self.record), expected)
        asset = relocated / "components/heads/own-head/helper.py"
        asset.write_text("# edited after export\n")
        with self.assertRaisesRegex(
            ValueError, "component source differs from the saved fingerprint"
        ):
            DecisionModel(relocated, device="cpu", trust_export_code=True)

    def test_model_check_uses_standard_labels_from_the_project_components(self):
        save_tiny_qwen3(self.base)
        component_dir = self.root / "components"
        labels = component_dir / "labels/standard.json"
        labels.write_text(
            json.dumps(
                {
                    "name": "standard",
                    "labels": {
                        "noul": ["Reject", "Accept"],
                        "choice": ["First", "Second"],
                        "score": ["Low", "High"],
                    },
                }
            ),
            encoding="utf-8",
        )
        self.config.update(template="independent", readout="question-mean")
        self.write_model()
        report = json.loads(self.command("check", self.model, "--json"))
        self.assertTrue(report["ok"], report["conflicts"])
        self.assertEqual(report["sources"]["labels"], str(labels))
        self.assertIn("Accept. Passed", report["previews"]["q"]["prompt"])

    def test_recipe_selects_two_core_types_across_the_pipeline(self):
        from puzuo.runs.snapshot import read_definition
        from puzuo.inference import DecisionModel

        save_tiny_qwen3(self.base)
        component_dir = self.root / "components"
        template = component_dir / "templates/independent/prompt.jinja"
        template.write_text(
            inspection_template(
                "{{ input.material }}\n{{ question.text }}\n"
                "{% for option in options %}{{ option.label }}. {{ option.text }}\n{% endfor %}"
            )
        )
        self.record["questions"]["q"]["type"] = "noul"
        self.record["questions"]["rating"] = {
            "type": "score",
            "criteria": ["Low", "Medium", "High"],
        }
        self.record["targets"]["rating"] = 2
        for split in self.config["data"].values():
            path = self.model / split
            state = json.loads(path.read_text())["state"]
            path.write_text(json.dumps({**self.record, "state": state}) + "\n")
        self.config.update(
            types=["noul", "score"],
            readout="question-mean",
            head="linear",
        )
        self.config["training"]["batch_size"] = 2
        self.write_model()
        inspection = json.loads(self.command("inspect", self.model))
        self.assertEqual(
            set(inspection["splits"]["train"]["by_task"]), {"noul", "score"}
        )
        self.command("check", self.model)
        run = self.train()
        lock = read_definition(run)
        self.assertEqual(lock["decision"]["types"], ["noul", "score"])
        self.assertEqual(
            {"tasks/noul", "tasks/score"},
            {
                key
                for key in lock["decision"]["component_code"]
                if key.startswith("tasks/")
            },
        )
        report = json.loads(self.command("evaluate", run, "--device", "cpu"))
        self.assertEqual(set(report["metrics"]), {"noul", "score"})
        self.command("export", run, "--device", "cpu")
        template.unlink()
        model = DecisionModel(run / "export", device="cpu")
        prediction = model.predict(self.record)
        self.assertEqual(prediction["usage"]["answered_questions"], 2)
        answers = prediction["answers"]
        self.assertEqual(
            {key: answer["type"] for key, answer in answers.items()},
            {"q": "noul", "rating": "score"},
        )
        unexpected = {"type": "choice", "criteria": {"a": "first", "b": "second"}}
        with self.assertRaisesRegex(
            ValueError, "unsupported type 'choice'.*enabled types: noul, score"
        ):
            model.predict({"state": "sample", "questions": {"wrong": unexpected}})

    def test_check_reports_invalid_question_readout_shape(self):
        from puzuo.check import preview

        save_tiny_qwen3(self.base)
        self.config["readout"] = "narrow"
        self.write_model()
        for extra in (
            "",
            "    def pool_from_inputs(self, hidden, mask, lengths, packed, inputs):\n        return hidden[:,0,:1]",
        ):
            (self.prompt_components / "readouts/narrow.py").write_text(
                "class Narrow:\n    interface_version=1\n    supports_packed=False\n    def __call__(self, hidden, mask, lengths, packed): return hidden[:,0,:1]\n"
                + extra
                + "\nCOMPONENTS={'narrow':Narrow}\n"
            )
            report = preview(self.model)
            self.assertFalse(report["ok"])
            self.assertFalse(report["coverage"]["model_shapes"])
            self.assertIn(
                "readout 'narrow' expected shape (2, 32), got (2, 1)",
                report["conflicts"][0]["message"],
            )

    def test_single_option_table_adds_binary_rows_only_for_pointwise(self):
        from puzuo.check import preview

        save_tiny_qwen3(self.base)
        self.config.update(
            types=["choice"],
            template="independent",
            readout="question-mean",
            labels="single",
        )
        (self.prompt_components / "labels/single.json").write_text(
            '{"name":"single","labels":{"choice":["B"]}}'
        )
        for strategy, width in (("listwise", 1), ("pointwise", 2)):
            self.config["data"]["choice_strategy"] = strategy
            self.write_model()
            report = preview(self.model, scope="recipe")
            self.assertTrue(report["ok"], report["conflicts"])
            self.assertEqual(report["resolved"]["head_width"], width)
            self.assertEqual(report["resolved"]["tasks"], {"choice": 1})

    def test_choice_only_pointwise_keeps_binary_views_internal(self):
        from puzuo.inference import DecisionModel

        save_tiny_qwen3(self.base)
        self.config.update(
            types=["choice"],
            template="independent",
            readout="question-mean",
            labels="two",
        )
        (self.prompt_components / "labels/two.json").write_text(
            json.dumps({"name": "two", "labels": {"choice": ["X", "Y"]}})
        )
        question = {"type": "choice", "criteria": {"one": "First", "two": "Second"}}
        self.config["data"]["choice_strategy"] = "both"
        self.config["deployment"] = {"choice_strategy": "pointwise"}
        self.config["training"]["eval_steps"] = 1
        self.write_model()
        for split in ("train", "validation", "test"):
            row = {
                "state": split,
                "questions": {"pick": question},
                "targets": {"pick": "two"},
            }
            (self.model / f"{split}.jsonl").write_text(json.dumps(row) + "\n")
        self.command("check", self.model)
        run = self.train()
        self.assertEqual(
            set(
                json.loads(self.command("evaluate", run, "--device", "cpu"))["metrics"]
            ),
            {"choice"},
        )
        self.command("export", run, "--device", "cpu")
        model = DecisionModel(run / "export", device="cpu")
        self.assertEqual(model.predict(row)["answers"]["pick"]["type"], "choice")
        self.assertEqual(model.prompt.view_labels["noul"], ["X", "Y"])
        with self.assertRaisesRegex(
            ValueError, "unsupported type 'noul'.*enabled types: choice"
        ):
            model.predict(self.record)

    def test_weight_verification_uses_metadata_and_validates_changes(self):
        from puzuo.recipe.configuration import file_sha256
        from puzuo.runs.snapshot import base_definition, run_base
        from puzuo.cache import cache_root

        self.base.mkdir()
        weights = self.base / "model.safetensors"
        weights.write_bytes(b"base weights")
        index = self.base / "model.safetensors.index.json"
        index.write_text("{}", encoding="utf-8")
        lock = {"base": base_definition(self.base)}
        with patch("puzuo.runs.snapshot.file_sha256", wraps=file_sha256) as digest:
            self.assertEqual(run_base(lock, None), self.base)
            digest.assert_not_called()
            run_base(lock, None, verify_weights=True)
            self.assertEqual(digest.call_count, 2)
            digest.reset_mock()
            copied = self.root / "copy"
            copytree(self.base, copied)
            run_base(lock, copied)
            self.assertEqual(digest.call_count, 2)
            digest.reset_mock()
            run_base(lock, copied)
            digest.assert_not_called()
            copy = copied / weights.name
            timestamp = copy.stat()
            copy.write_bytes(b"fake weights")
            os.utime(
                copy, ns=(timestamp.st_atime_ns, timestamp.st_mtime_ns + 1_000_000_000)
            )
            with self.assertRaisesRegex(ValueError, "base weights differ"):
                run_base(lock, copied)
            digest.assert_called_once_with(copy)
            (cache_file,) = (cache_root() / "verified-weights").glob("*.json")
            previous_stats = json.loads(cache_file.read_text())["weight_stats"]
            with patch("puzuo.runs.snapshot.weight_stats", return_value=previous_stats):
                with self.assertRaisesRegex(ValueError, "base weights differ"):
                    run_base(lock, copied, verify_weights=True)

    def test_duplicate_json_keys_are_rejected_by_dataset_and_request_entry_points(self):
        save_tiny_qwen3(self.base)
        raw = json.dumps(self.record).replace(
            '"targets": {"q": true}', '"targets": {"q": true, "q": false}'
        )
        source = self.model / "train.jsonl"
        source.write_text("\n" + raw + "\n", encoding="utf-8")
        sample = self.model / "request.json"
        sample.write_text(raw, encoding="utf-8")
        for command in (
            ("inspect", self.model),
            ("check", self.model),
            ("train", self.model, "--device", "cpu"),
            ("check", self.model, "--sample", sample),
            ("infer", "--model", self.model, "--request", sample),
        ):
            with (
                self.subTest(command=command),
                redirect_stderr(StringIO()) as stderr,
                self.assertRaises(SystemExit),
            ):
                self.command(*command)
            expected = str(sample) if sample in command else f"{source}:2"
            self.assertIn(f"{expected}: duplicate JSON key 'q'", stderr.getvalue())

    def test_invalid_lora_dropout_fails_before_a_run_is_created(self):
        save_tiny_qwen3(self.base)
        self.config["training"]["lora_dropout"] = 1.5
        self.write_model()
        for command in (
            ("check", self.model),
            ("train", self.model, "--device", "cpu"),
        ):
            with (
                self.subTest(command=command),
                redirect_stderr(StringIO()) as errors,
                self.assertRaises(SystemExit),
            ):
                self.command(*command)
            self.assertIn(
                "training.lora_dropout must be between 0 and 1", errors.getvalue()
            )
        self.assertFalse(self.output.exists())

    def test_unsupported_backbone_rejected_before_loading_weights(self):
        self.base.mkdir()
        (self.base / "config.json").write_text(json.dumps({"model_type": "unadapted"}))
        old_profiles = self.prompt_components / "backbones"
        old_profiles.mkdir(exist_ok=True)
        (old_profiles / "unadapted.json").write_text(
            json.dumps({"name": "unadapted", "model_type": "unadapted"})
        )
        for command in ("check", "train"):
            with (
                self.subTest(command=command),
                redirect_stderr(StringIO()) as errors,
                self.assertRaises(SystemExit),
            ):
                self.command(command, self.model)
            self.assertIn(
                "unsupported backbone model_type 'unadapted'", errors.getvalue()
            )
        self.assertFalse(self.output.exists())

    def test_unknown_attention_backend_is_reported_before_training_prepares_data(self):
        save_tiny_qwen3(self.base)
        self.config["training"]["attention_backend"] = "sdpaa"
        self.write_model()
        for command in (
            ("check", self.model),
            ("train", self.model, "--device", "cpu"),
        ):
            with (
                self.subTest(command=command),
                redirect_stderr(StringIO()) as stderr,
                self.assertRaises(SystemExit),
            ):
                self.command(*command)
            self.assertIn(
                "unknown Transformers attention backend 'sdpaa'", stderr.getvalue()
            )
        self.assertFalse(self.output.exists())

    def test_noul_directory_trains_from_own_template_and_exports_snapshot(self):
        from puzuo.core.templates import DecisionPrompt
        from puzuo.inference import DecisionModel
        from puzuo.runs.snapshot import read_definition

        save_tiny_qwen3(self.base)
        self.prompt.write_text(
            self.prompt.read_text()
            .replace(
                "\n{{ markers.material_separator }}",
                "\nType: {{ question.type }}\n{{ markers.material_separator }}",
            )
            .replace("{{ option.text }}", "{{ option.text }}{{ option.end }}")
        )
        check = json.loads(self.command("check", self.model, "--json"))
        self.assertTrue(check["ok"])
        self.assertEqual(check["name"], "inspection-review")
        self.assertEqual(Path(check["output"]), self.output)
        self.assertEqual(check["sources"]["template"], str(self.prompt))
        self.assertEqual(check["resolved"]["profile"]["model_type"], "qwen3")
        self.assertIn("Type: noul", check["previews"]["q"]["prompt"])
        self.assertTrue(
            check["previews"]["q"]["prompt"].startswith("<|im_start|>user\nMaterial:")
        )
        self.assertTrue(
            check["previews"]["q"]["prompt"].endswith(
                "<|im_start|>assistant\n" + self.anchor
            )
        )
        self.assertEqual(
            check["previews"]["q"]["options"], {"false": "Failed", "true": "Passed"}
        )
        self.assertIn("token_id", check["previews"]["q"]["anchor"])
        run = self.train()
        self.assertEqual(run, self.output / "v1")
        manifest = read_definition(run)
        self.assertEqual(
            (manifest["name"], manifest["version"]), ("inspection-review", 1)
        )
        self.assertIn("Type: {{ question.type }}", manifest["decision"]["body"])
        self.assertIn("{{ option.end }}", manifest["decision"]["body"])
        self.prompt.unlink()
        report = json.loads(
            self.command("evaluate", run, "--split", "test", "--device", "cpu")
        )
        self.assertIn("noul", report["metrics"])
        self.command("export", run, "--device", "cpu")
        model = DecisionModel(run / "export", device="cpu")
        exported_source = (run / "export" / "prompt.jinja").read_text()
        self.assertNotIn("option.end", exported_source)
        original = DecisionPrompt(model.prompt.tokenizer, manifest["decision"])
        inputs = (self.record["state"], "q", self.record["questions"]["q"])
        before, after = original.render(*inputs), model.prompt.render(*inputs)
        self.assertEqual((before.text, before.input_ids), (after.text, after.input_ids))
        result = model.predict(self.record)
        self.assertEqual(result["model"], "inspection-review")
        answer = result["answers"]["q"]
        self.assertEqual(answer["type"], "noul")
        self.assertTrue(0 <= answer["noul"] <= 1)

    def test_head_reference_forms_share_a_definition_and_compatible_heads_reuse_data(
        self,
    ):
        from puzuo.recipe.assembly import assemble
        from puzuo.recipe.model_directory import load_model
        from puzuo.data.splits import prepare_model

        save_tiny_qwen3(self.base)
        model = load_model(self.model)
        original = prepare_model(model, self.base)
        self.config["head"] = {"name": "linear", "options": {}}
        self.write_model()
        expanded = assemble(load_model(self.model).experiment, self.base)
        self.assertEqual(original.assembly.content, expanded.content)
        self.prompt = self.prompt.rename(self.prompt.with_name("relocated.jinja"))
        linear = self.prompt_components / "heads/linear.py"
        linear.rename(linear.with_name("new_linear.py"))
        moved = assemble(load_model(self.model).experiment, self.base)
        self.assertEqual(original.assembly.content, moved.content)

        source = self.prompt_components / "heads/mlp.py"
        source.rename(source.with_name("small.py"))
        self.config["head"] = {"name": "mlp", "options": {"hidden_size": 8}}
        self.write_model()
        changed = prepare_model(load_model(self.model), self.base)
        self.assertEqual(original.splits, changed.splits)
        self.assertNotEqual(original.assembly.content, changed.assembly.content)

        self.prompt.write_text(
            self.prompt.read_text().replace(
                "\n{{ markers.material_separator }}",
                "\nAnswer the question.\n{{ markers.material_separator }}",
            )
        )
        changed = prepare_model(load_model(self.model), self.base)
        self.assertNotEqual(original.splits["train"], changed.splits["train"])

    def test_check_and_preparation_reject_noul_questions_without_criteria(self):
        save_tiny_qwen3(self.base)
        del self.record["questions"]["q"]["criteria"]
        (self.model / "train.jsonl").write_text(json.dumps(self.record) + "\n")
        for command in ("check", "train"):
            with (
                self.subTest(command=command),
                redirect_stderr(StringIO()) as errors,
                self.assertRaises(SystemExit),
            ):
                self.command(command, self.model)
            self.assertIn(
                "noul criteria must provide both false and true", errors.getvalue()
            )

    def test_workflow_rejects_shared_or_copied_splits_before_preparing(self):
        source = self.model / "train.jsonl"
        copy = self.model / "validation.jsonl"
        copy.write_bytes(source.read_bytes())
        for name in ("train.jsonl", "validation.jsonl"):
            self.config["data"]["validation"] = name
            self.write_model()
            for command in ("check", "train"):
                with (
                    self.subTest(file=name, command=command),
                    redirect_stderr(StringIO()) as errors,
                ):
                    with self.assertRaises(SystemExit):
                        self.command(command, self.model)
                    self.assertIn("[data.duplicate_split]", errors.getvalue())
        self.assertFalse(self.output.exists())

    def test_check_and_training_share_configuration_preconditions(self):
        save_tiny_qwen3(self.base)
        self.config["data"].pop("validation")
        self.config["data"].update(choice_strategy="pointwise", shuffle_choice=True)
        self.config["training"].update(eval_steps=1, choice_consistency_weight=0.1)
        self.write_model()
        for command in ("check", "train"):
            with (
                self.subTest(command=command),
                redirect_stderr(StringIO()) as errors,
                self.assertRaises(SystemExit),
            ):
                self.command(command, self.model)
            for code in (
                "training.validation_split",
                "training.choice_pairs",
                "data.shuffle_choice",
            ):
                self.assertIn(f"[{code}]", errors.getvalue())
        self.assertFalse(self.output.exists())

    def test_training_checks_actual_choice_pairs_before_creating_a_run(self):
        save_tiny_qwen3(self.base)
        self.config["data"]["choice_pair_fraction"] = 1.0
        self.config["training"]["choice_consistency_weight"] = 0.1
        self.write_model()
        with redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit):
            self.command("train", self.model, "--device", "cpu")
        self.assertIn("[data.choice_pairs]", errors.getvalue())
        self.assertFalse(list(self.output.glob("v[0-9]*")))

    def test_blocks_reports_material_boundary_and_detects_missing_marker(self):
        from puzuo.check import preview

        save_tiny_qwen3(self.base)
        self.config["backbone"]["attention"] = "blocks"
        self.write_model()
        report = preview(self.model)
        self.assertTrue(report["ok"])
        previewed = report["previews"]["q"]
        self.assertTrue(0 < previewed["material_end"] < previewed["tokens"])
        self.config["prompt"] = {"material_separator": None}
        self.write_model()
        report = preview(self.model)
        self.assertFalse(report["ok"])
        self.assertIn("requires material_separator", report["conflicts"][0]["message"])

    def test_review_separates_visible_material_separator_from_attention_boundary(self):
        from puzuo.check import preview

        save_tiny_qwen3(self.base)
        expected = {}
        self.config["readout"] = "question-mean"
        source = self.prompt.read_text()
        for separator in (None, "--- End of material ---"):
            self.prompt.write_text(
                source
                if separator is None
                else source.replace(
                    "{{ markers.material_separator }} {{ question.text }}",
                    "{{ markers.material_separator }}\nQuestion: {{ question.text }}",
                )
            )
            self.config["prompt"] = {"material_separator": separator or "Question:"}
            for attention in ("causal", "prefix", "blocks"):
                with self.subTest(separator=separator, attention=attention):
                    self.config["backbone"]["attention"] = attention
                    self.write_model()
                    report = preview(self.model / "model.yaml")
                    self.assertTrue(report["ok"], report["conflicts"])
                    item = report["previews"]["q"]
                    prompt = item["prompt"]
                    self.assertEqual(
                        prompt.count("--- End of material ---"),
                        int(separator is not None),
                    )
                    if separator:
                        self.assertRegex(
                            prompt,
                            r"all checks succeeded\.\n--- End of material ---\n+Question:",
                        )
                    self.assertNotIn("puzuo-material", prompt)
                    self.assertNotIn("⟦END MATERIAL⟧", prompt)
                    if attention == "causal":
                        expected[separator] = (prompt, item["tokens"])
                        self.assertNotIn("material_end", item)
                    else:
                        self.assertEqual((prompt, item["tokens"]), expected[separator])
                        self.assertTrue(0 < item["material_end"] < item["tokens"])

        for count in (0, 2):
            self.prompt.write_text(
                inspection_template(
                    "{{ input.material }}\n"
                    + "{{ markers.material_separator }}\n" * count
                    + "{{ question.text }}"
                )
            )
            self.config["prompt"] = {"material_separator": "<material_end>"}
            for attention in ("causal", "prefix", "blocks"):
                with self.subTest(separator_count=count, attention=attention):
                    self.config["backbone"]["attention"] = attention
                    self.write_model()
                    report = preview(self.model)
                    if attention == "causal":
                        self.assertTrue(report["ok"], report["conflicts"])
                    else:
                        self.assertIn(
                            "exactly one material_separator '<material_end>'",
                            report["conflicts"][0]["message"],
                        )
        self.config["prompt"] = {"material_separator": self.anchor}
        self.config["backbone"]["attention"] = "prefix"
        self.config["readout"] = "question-last"
        self.write_model()
        conflict = preview(self.model)["conflicts"][0]
        self.assertIn(
            "material_separator and score_anchor must use different markers",
            conflict["message"],
        )

    def test_recipe_validates_prompt_markers_for_the_selected_modes(self):
        from puzuo.check import preview

        save_tiny_qwen3(self.base)
        self.config["template"] = "independent"
        cases = (
            ("causal", "question-mean", None, None, None),
            ("causal", "question-mean", None, {"llama": self.anchor}, None),
            ("causal", "question-last", None, self.anchor, None),
            ("causal", "question-last", None, None, "requires score_anchor"),
            ("prefix", "question-mean", "<material_end>", "multi token anchor", None),
            ("prefix", "question-mean", None, None, "requires material_separator"),
            ("blocks", "question-mean", "<material_end>", None, None),
            ("blocks", "question-last", "<material_end>", self.anchor, None),
        )
        for attention, readout, separator, anchor, error in cases:
            with self.subTest(
                attention=attention, readout=readout, separator=separator, anchor=anchor
            ):
                self.config["backbone"]["attention"] = attention
                self.config["readout"] = readout
                self.config["prompt"] = {
                    "material_separator": separator,
                    "score_anchor": anchor,
                }
                self.write_model()
                report = preview(self.model)
                if error:
                    self.assertFalse(report["ok"])
                    self.assertIn(error, report["conflicts"][0]["message"])
                else:
                    self.assertTrue(report["ok"], report["conflicts"])
                    item = report["previews"]["q"]
                    self.assertEqual("material_end" in item, attention != "causal")
                    self.assertEqual("anchor" in item, readout == "question-last")
                    if separator is None:
                        self.assertNotIn("<material_end>", item["prompt"])

    def test_question_last_requires_one_explicit_anchor_and_checks_the_rendered_token(
        self,
    ):
        from puzuo.check import preview

        save_tiny_qwen3(self.base)
        for value, expected in (
            (None, "requires score_anchor"),
            ("\n", "must be nonempty text"),
            (":", "must contain a letter or digit"),
            ("A B", "must encode to one scoring token"),
        ):
            with self.subTest(anchor=value):
                self.config["prompt"] = {"score_anchor": value}
                self.write_model()
                self.prompt.write_text(inspection_template("N" + (value or "")))
                report = preview(self.model)
                self.assertEqual(report["conflicts"][0]["code"], "template.anchor")
                self.assertIn(expected, report["conflicts"][0]["message"])
                if value is None:
                    with (
                        redirect_stderr(StringIO()) as errors,
                        self.assertRaises(SystemExit),
                    ):
                        self.command(
                            "train", self.model / "model.yaml", "--device", "cpu"
                        )
                    self.assertIn("[template.anchor]", errors.getvalue())
        self.config["prompt"] = {"score_anchor": "o"}
        self.write_model()
        self.prompt.write_text(inspection_template("No"))
        report = preview(self.model)
        self.assertFalse(report["ok"])
        self.assertEqual(report["conflicts"][0]["code"], "template.anchor")
        self.assertRegex(
            report["conflicts"][0]["message"], r"expected final token .* got .* 'No'"
        )
        self.prompt.write_text(inspection_template("N\no"))
        report = preview(self.model)
        self.assertTrue(report["ok"], report["conflicts"])
        self.assertEqual(report["previews"]["q"]["anchor"]["text"], "o")
        self.prompt.write_text(inspection_template("N\no\n\n"))
        self.assertEqual(preview(self.model)["conflicts"][0]["code"], "template.anchor")

    def test_independent_template_places_anchor_only_for_last_readout(self):
        from puzuo.core.catalog import BUNDLED_COMPONENTS, component_file
        from puzuo.core.templates import DecisionPrompt
        from puzuo.formats import NATIVE_TEMPLATE_FORMAT

        tokenizer = tiny_qwen_tokenizer(["A", "B"])
        body = component_file(
            BUNDLED_COMPONENTS, "templates", "independent", "template"
        ).read_text()
        spec = {
            "format_id": NATIVE_TEMPLATE_FORMAT,
            "body": body,
            "types": ["choice"],
            "labels": {"choice": ["A", "B"]},
        }
        question = {
            "type": "choice",
            "instructions": "Choose",
            "criteria": {"a": "left", "b": "up"},
        }
        for readout in ("question-mean", "question-last", "candidate-last"):
            with self.subTest(readout=readout):
                template = DecisionPrompt(tokenizer, {**spec, "readout": readout})
                prompt = template.render("material", "q", question)
                self.assertIn("<|im_start|>user", prompt.text)
                self.assertEqual(
                    prompt.text.count(self.anchor), int(readout == "question-last")
                )
                if readout == "question-last":
                    self.assertTrue(prompt.text.endswith(self.anchor))
                if readout == "candidate-last":
                    self.assertEqual(
                        [
                            tokenizer.decode([prompt.input_ids[i]])
                            for i in prompt.candidate_positions
                        ],
                        ["t", "p"],
                    )
                    self.assertLess(*prompt.candidate_positions)

    def test_bundled_question_last_uses_distinct_material_and_scoring_markers(self):
        from transformers import AutoTokenizer

        from puzuo.check import preview

        save_tiny_qwen3(self.base)
        self.config["template"] = "independent"
        self.config["backbone"]["attention"] = "prefix"
        self.write_model()
        report = preview(self.model)
        self.assertTrue(report["ok"], report["conflicts"])
        item = report["previews"]["q"]
        tokenizer = AutoTokenizer.from_pretrained(self.base, local_files_only=True)
        [anchor_id] = tokenizer.encode(self.anchor, add_special_tokens=False)
        ids = tokenizer.encode(item["prompt"], add_special_tokens=False)
        self.assertEqual(
            item["anchor"],
            {
                "position": item["tokens"] - 1,
                "token_id": anchor_id,
                "text": self.anchor,
            },
        )
        self.assertNotEqual(anchor_id, tokenizer.eos_token_id)
        prefix = tokenizer.decode(
            ids[: item["material_end"]], clean_up_tokenization_spaces=False
        )
        self.assertTrue(prefix.rstrip().endswith("<material_end>"))
        self.assertEqual(item["prompt"].count("<material_end>"), 1)
        self.assertIn("\n<material_end>\n\nQuestion:", item["prompt"])
        self.assertIn("A. Failed", item["prompt"])
        self.assertEqual(item["prompt"].count("<|im_end|>"), 2)
        self.assertEqual(item["prompt"].count(self.anchor), 1)
        self.assertTrue(item["prompt"].endswith(self.anchor))

        self.prompt.write_text(
            inspection_template(
                "<|im_start|>user\n{{ question.text }}<|im_end|>\n<|im_start|>assistant\n<|im_end|>"
            )
        )
        self.config["template"] = "inspection-prompt"
        self.config["prompt"] = {"score_anchor": "<|im_end|>"}
        self.config["backbone"]["attention"] = "causal"
        self.write_model()
        report = preview(self.model)
        self.assertEqual(report["conflicts"][0]["code"], "template.anchor")
        self.assertIn(
            "must occur exactly once in the rendered prompt; found 2",
            report["conflicts"][0]["message"],
        )

    def test_resume_restores_dropout_training_and_rejects_modified_definition(self):
        import torch
        from safetensors.torch import load_file

        from puzuo.recipe import fingerprints

        save_tiny_qwen3(self.base)
        self.config["training"].update(
            epochs=2, lora_dropout=0.2, save_steps=1, eval_steps=1
        )
        self.write_model()
        baseline = self.train("--max-steps", "2")
        interrupted = self.train("--max-steps", "1")
        checkpoint = interrupted / "checkpoints/step-00000001"
        source = self.root / "working-source"
        copytree(fingerprints.PACKAGE_ROOT, source)
        for file in (source / "check.py", source / "training" / "session.py"):
            with file.open("a", encoding="utf-8") as stream:
                stream.write("\n# Unrelated edit during training.\n")
        with patch.object(fingerprints, "PACKAGE_ROOT", source):
            resumed = self.train("--max-steps", "2", "--resume", interrupted)
            with (source / "training" / "session.py").open(
                "a", encoding="utf-8"
            ) as stream:
                stream.write("\nchanged_training_code = True\n")
            with redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit):
                self.train("--max-steps", "2", "--resume", checkpoint)
            self.assertIn(
                "resume definition differs in: training_runtime", errors.getvalue()
            )
        self.assertEqual(
            [path.name for path in (baseline, interrupted, resumed)], ["v1", "v2", "v3"]
        )
        for filename in ("adapter_model.safetensors", "decision_head.safetensors"):
            expected = load_file(baseline / "checkpoints/step-00000002" / filename)
            actual = load_file(resumed / "checkpoints/step-00000002" / filename)
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)
        self.config.update(readout="question-mean", head="mlp")
        self.write_model()
        with redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit):
            self.train("--max-steps", "2", "--resume", checkpoint)
        self.assertIn("resume definition differs", errors.getvalue())

    def test_qwen35_exports_a_text_decoder(self):
        from transformers import (
            Qwen3_5Config,
            Qwen3_5ForConditionalGeneration,
            Qwen3_5TextConfig,
        )

        from puzuo.inference import DecisionModel

        tokenizer = tiny_qwen_tokenizer(standard_choice_labels())
        text = Qwen3_5TextConfig(
            vocab_size=len(tokenizer),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            layer_types=["linear_attention", "full_attention"],
        )
        model = Qwen3_5ForConditionalGeneration(
            Qwen3_5Config(
                text_config=text,
                vision_config={
                    "depth": 1,
                    "hidden_size": 16,
                    "intermediate_size": 32,
                    "num_heads": 2,
                    "out_hidden_size": 32,
                },
            )
        )
        model.save_pretrained(self.base)
        tokenizer.save_pretrained(self.base)
        self.write_model()
        report = json.loads(self.command("check", self.model, "--json"))
        self.assertTrue(report["ok"])
        self.assertEqual(Path(report["sources"]["template"]), self.prompt)
        run = self.train()
        self.command("export", run, "--device", "cpu")
        merged = run / "export"
        config = json.loads((merged / "config.json").read_text())
        self.assertEqual(config["model_type"], "qwen3_5_text")
        self.assertEqual(config["architectures"], ["Qwen3_5TextModel"])
        spec = json.loads((merged / "decision_config.json").read_text())
        self.assertEqual(spec["format_id"], "puzuo-decision-v1")
        self.assertEqual(list(spec["tasks"]), ["noul", "choice", "score"])
        self.assertTrue(
            all("start" in row or "indices" in row for row in spec["tasks"].values())
        )
        answer = DecisionModel(merged, device="cpu").predict(self.record)["answers"][
            "q"
        ]
        self.assertEqual(answer["type"], "noul")
        self.assertTrue(0 <= answer["noul"] <= 1)
