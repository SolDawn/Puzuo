"""Exercise per-candidate positions through preparation, training and native inference."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import yaml

from test_inference import save_tiny_qwen3, tiny_qwen_tokenizer


class CandidateMarkerExportTests(unittest.TestCase):
    def test_elision_preserves_literals_and_whitespace(self):
        from puzuo.artifacts.templates import without_option_end
        from puzuo.core.templates import prompt_environment

        for source in (
            "A {{ option.end }} B",
            "A\r\n{{- option.end -}}\r\nB\r\n",
            "A\n{{ option.end }}",
            "A \n{{ option.end }}\n{{- 'B' }}",
            "{{ 'A' -}}{{ option.end }}\n B",
            "A{ {{- option.end }}{B",
            '{# {{ option.end }} #}{% raw %}{{ option.end }}{% endraw %}{{ "{{ option.end }}" }}',
        ):
            with self.subTest(source=source):
                exported = without_option_end(source)
                context = {"option": {"end": ""}}
                env = prompt_environment()
                self.assertEqual(
                    env.from_string(source).render(context),
                    env.from_string(exported).render(context),
                )
                if "{% raw %}" in source:
                    self.assertEqual(exported, source)
                else:
                    self.assertNotIn("option.end", exported)

    def test_elision_preserves_values_defined_by_the_template(self):
        from types import SimpleNamespace

        from puzuo.artifacts.templates import export_prompt

        prompt = SimpleNamespace(
            joint=False,
            candidate_scoring=False,
            max_tokens=100,
            score_anchor=None,
            material_separator=None,
            chat_system=None,
        )
        for body in (
            '{% set option = {"end": "tail"} %}{{ option.end }}',
            '{% set options = [{"end": "tail"}] %}'
            "{% for option in options %}{{ option.end }}{% endfor %}",
            "{% macro suffix(option) %}{{ option.end }}{% endmacro %}"
            '{{ suffix({"end": "tail"}) }}',
        ):
            with self.subTest(body=body):
                _, exported = export_prompt(body, prompt, "listwise")
                self.assertEqual(exported, body)

    def test_candidate_last_export_keeps_custom_markers(self):
        from puzuo.artifacts.templates import export_prompt
        from puzuo.core.templates import DecisionPrompt
        from puzuo.formats import NATIVE_TEMPLATE_FORMAT

        tokenizer = tiny_qwen_tokenizer(["A", "B"])
        body = (
            "{{ input.material }}\n{% for option in options %}"
            "{{ option.label }}. {{ option.text }}{{ option.end }}\n{% endfor %}"
        )
        spec = {
            "format_id": NATIVE_TEMPLATE_FORMAT,
            "body": body,
            "readout": "candidate-last",
            "types": ["choice"],
            "labels": {"choice": ["A", "B"]},
        }
        original = DecisionPrompt(tokenizer, spec)
        _, exported = export_prompt(body, original, "listwise")
        self.assertEqual(exported, body)
        reloaded = DecisionPrompt(tokenizer, {**spec, "body": exported})
        question = {"type": "choice", "criteria": {"a": "red", "b": "blue"}}
        before, after = (
            prompt.render("Material", "q", question) for prompt in (original, reloaded)
        )
        self.assertEqual(before.input_ids, after.input_ids)
        self.assertEqual(before.candidate_positions, after.candidate_positions)
        self.assertEqual(len(after.candidate_positions), 2)


class CandidateScoringTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "pyproject.toml").touch()
        cache_env = patch.dict(
            os.environ,
            {"PUZUO_CACHE": "", "XDG_CACHE_HOME": str(self.root / "cache")},
        )
        cache_env.start()
        self.addCleanup(cache_env.stop)
        save_tiny_qwen3(self.root / "base")
        self.model = self.root / "recipe"
        self.model.mkdir()
        self.recipe = self.model / "model.yaml"
        self.output = self.root / "outputs/candidate-review"
        from puzuo.core.catalog import BUNDLED_COMPONENTS

        self.component_dir = self.root / "components"
        from puzuo.core.component_manifest import init_components

        init_components(self.component_dir, BUNDLED_COMPONENTS)
        self.settings = {
            "name": "candidate-review",
            "output": "../outputs/candidate-review",
            "backbone": {"path": "../base"},
            "types": ["choice"],
            "template": "independent",
            "readout": "candidate-last",
            "head": "candidate-linear",
            "data": {
                "train": "train.jsonl",
                "choice_pair_fraction": 1.0,
                "evaluation_pair_fraction": 1.0,
                "shuffle_choice": True,
            },
            "training": {
                "max_steps": 1,
                "batch_size": 2,
                "gradient_accumulation": 1,
                "lora_rank": 2,
                "choice_consistency_weight": 0.1,
            },
        }
        self.request = {
            "state": "The stockroom contains a red key.",
            "questions": {
                "two": {
                    "type": "choice",
                    "criteria": {"a": "red key", "b": "blue key"},
                },
                "three": {
                    "type": "choice",
                    "criteria": {"x": "red key", "y": "blue key", "z": "red key"},
                },
            },
        }
        self.targets = {"two": "a", "three": "z"}
        self.write_recipe()
        (self.model / "train.jsonl").write_text(
            json.dumps({**self.request, "targets": self.targets}) + "\n"
        )

    def write_recipe(self):
        self.recipe.write_text(json.dumps(self.settings))

    def command(self, name, *args):
        from puzuo.cli import main

        with redirect_stdout(StringIO()) as output:
            main([name, *map(str, args)])
        return output.getvalue()

    def test_anchors_keep_prompt_tokens_and_handle_255_candidates(self):
        from puzuo.recipe.assembly import assemble
        from puzuo.recipe.model_directory import load_model

        candidate = assemble(
            load_model(self.model).experiment, self.root / "base"
        ).template
        self.settings.update(readout="question-mean", head="linear")
        self.write_recipe()
        baseline = assemble(
            load_model(self.model).experiment, self.root / "base"
        ).template
        wide = {
            "type": "choice",
            "criteria": {str(i): "same description" for i in range(255)},
        }
        a = candidate.render("Material", "wide", wide)
        b = baseline.render("Material", "wide", wide)
        self.assertEqual(a.input_ids, b.input_ids)
        self.assertEqual(a.text, b.text)
        self.assertEqual(a.candidate_positions, sorted(set(a.candidate_positions)))
        self.assertEqual(len(a.candidate_positions), 255)

    def test_candidate_end_accepts_tokenizer_merging_punctuation_with_newline(self):
        from puzuo.core.templates import candidate_tokens

        def encode(text, **kwargs):
            self.assertEqual(text, "red.\nblue")
            return {"input_ids": [5, 6, 7], "offset_mapping": [(0, 3), (3, 5), (5, 9)]}

        text, ids, positions = candidate_tokens(
            encode, "red.[mark:0]\nblue[mark:1]", "[mark:", ["left", "right"]
        )
        self.assertEqual((text, ids, positions), ("red.\nblue", [5, 6, 7], [1, 2]))

    def test_candidate_linear_uses_only_the_weight_row_for_each_position(self):
        import torch

        from puzuo.core.heads import build_head
        from puzuo.core.scoring import head_logits

        head = build_head({"type": "linear", "bias": True}, 3, 4, "cpu")
        features = torch.randn(2, 3, 3)
        expected = head.module(features).diagonal(dim1=-2, dim2=-1)
        actual = head_logits(head, features, candidate=True)
        torch.testing.assert_close(actual, expected)
        actual.sum().backward()
        torch.testing.assert_close(head.module.weight.grad[:3], features.sum(dim=0))
        torch.testing.assert_close(head.module.weight.grad[3], torch.zeros(3))
        torch.testing.assert_close(
            head.module.bias.grad, torch.tensor([2.0, 2.0, 2.0, 0.0])
        )

    def test_causal_candidate_heads_train_evaluate_and_export(self):
        runs = []
        for head_type, width in (("candidate-linear", 1), ("linear", 255)):
            with self.subTest(head=head_type):
                self.settings["head"] = head_type
                self.write_recipe()
                runs.append(self.verify_pipeline(width))
        from puzuo.runs.snapshot import read_definition

        self.assertEqual(
            read_definition(runs[0])["prepared"], read_definition(runs[1])["prepared"]
        )

    def test_frozen_candidate_features_include_reordered_views(self):
        self.settings["training"]["trainable"] = "head"
        self.write_recipe()
        run = self.verify_pipeline(1)
        summary = json.loads((run / "logs/metrics.jsonl").read_text().splitlines()[-1])
        self.assertIs(summary["feature_cache_hit"], False)

        def train_summary():
            path = Path(self.command("train", self.model, "--device", "cpu").strip())
            return json.loads(
                (path / "logs/metrics.jsonl").read_text().splitlines()[-1]
            )

        self.assertTrue(train_summary()["feature_cache_hit"])
        template = self.component_dir / "templates/independent/independent.jinja"
        before = json.loads(self.command("check", self.model, "--json"))["previews"][
            "three"
        ]
        # Keep the prompt text identical while moving each invisible candidate marker.
        template.write_text(
            template.read_text().replace(
                "{{ option.label }}. {{ binary_text[option.key] if candidate else option.text }}{{ option.end }}",
                "{{ option.label }}.{{ option.end }} {{ binary_text[option.key] if candidate else option.text }}",
            )
        )
        after = json.loads(self.command("check", self.model, "--json"))["previews"][
            "three"
        ]
        self.assertEqual(before["prompt"], after["prompt"])
        self.assertNotEqual(before["candidate_positions"], after["candidate_positions"])
        self.assertFalse(train_summary()["feature_cache_hit"])

    def verify_pipeline(self, width):
        from puzuo.data.prepared import read_prepared
        from puzuo.inference import DecisionModel

        from puzuo.runs.snapshot import read_definition, run_split

        check = json.loads(self.command("check", self.model, "--json"))
        self.assertTrue(check["ok"])
        self.assertEqual(check["resolved"]["head_width"], width)
        self.assertIn(
            "readout.candidate_features", check["capabilities"]["readout"]["provides"]
        )
        self.assertIn(
            "head.candidate_scores", check["capabilities"]["head"]["provides"]
        )
        self.assertEqual(
            set(check["previews"]["three"]["candidate_positions"]), {"x", "y", "z"}
        )

        existing = set(self.output.glob("v[0-9]*"))
        self.command("train", self.model, "--device", "cpu")
        (directory,) = set(self.output.glob("v[0-9]*")) - existing
        prepared = run_split(directory, read_definition(directory), "train")
        _, rows = read_prepared(prepared)
        self.assertEqual([len(row["candidate_positions"]) for row in rows], [2, 3])
        for row in rows:
            self.assertEqual(
                len(row["choice_pair"]["candidate_positions"]), row["num_options"]
            )
        predictions_path = directory / "predictions.jsonl"
        report = json.loads(
            self.command(
                "evaluate",
                directory,
                "--split",
                "train",
                "--batch-size",
                2,
                "--device",
                "cpu",
                "--predictions",
                predictions_path,
            )
        )
        self.assertEqual(report["choice_order"]["count"], 2)
        predictions = [
            json.loads(line) for line in predictions_path.read_text().splitlines()
        ]
        for item in predictions:
            key = item["question_id"]
            options = self.request["questions"][key]["criteria"]
            self.assertEqual(item["line"], 1)
            self.assertEqual(item["targets"], [self.targets[key]])
            self.assertEqual(item["probabilities"].keys(), options.keys())
            self.assertIn(item["reordered_prediction"], options)
            self.assertEqual(
                item["order_flipped"],
                item["reordered_prediction"] != item["prediction"],
            )
        self.assertEqual(
            report["choice_order"]["flip_rate"],
            sum(item["order_flipped"] for item in predictions) / 2,
        )
        self.command("export", directory, "--device", "cpu")
        model = DecisionModel(directory / "export", device="cpu")
        self.assertEqual(model.head.weight.shape[0], width)
        answers = model.predict(self.request)["answers"]
        for key, question in self.request["questions"].items():
            answer = answers[key]
            self.assertIn(answer["choice"], question["criteria"])
            self.assertEqual(
                answer["probabilities"].keys(), question["criteria"].keys()
            )
            self.assertAlmostEqual(sum(answer["probabilities"].values()), 1.0, places=6)

        return directory

    def test_candidate_recipe_reports_all_conflicts_without_edits(self):
        from puzuo.check import preview

        self.settings["training"]["shared_prefix_training"] = True
        self.settings["head"] = "mlp"
        self.settings["backbone"]["attention"] = "prefix"
        (self.component_dir / "templates/independent/plain.jinja").write_text(
            "{# puzuo\nname: plain\n-#}{{ input.material }}"
        )
        self.settings["template"] = "plain"
        self.settings["prompt"] = {"material_separator": None}
        self.write_recipe()
        result = preview(self.model)
        expected = {
            "readout.packed",
            "head.candidate_scores",
            "readout.candidate_attention",
            "readout.candidate_positions",
            "template.material_separator",
        }
        self.assertEqual({item["code"] for item in result["conflicts"]}, expected)
        self.assertNotIn("alternatives", result)
        for command in ("check", "train"):
            with (
                self.subTest(command=command),
                redirect_stderr(StringIO()) as diagnostics,
                self.assertRaises(SystemExit),
            ):
                self.command(command, self.model)
            for code in expected:
                self.assertIn(f"[{code}]", diagnostics.getvalue())
            self.assertNotIn("Verified fixes", diagnostics.getvalue())
            self.assertIn("readout: candidate-last", diagnostics.getvalue())
            self.assertIn("head: mlp", diagnostics.getvalue())
        self.assertFalse(self.output.exists())

    def failed_command(self, *args):
        from puzuo.cli import main

        with (
            redirect_stdout(StringIO()) as output,
            redirect_stderr(StringIO()) as error,
            self.assertRaises(SystemExit) as exit_code,
        ):
            main(list(map(str, args)))
        self.assertEqual(exit_code.exception.code, 2)
        self.assertNotIn("\x1b", error.getvalue())
        self.assertFalse(self.output.exists())
        return output.getvalue(), error.getvalue()

    def test_conflict_locates_keys_and_shapes_on_stderr(self):
        self.settings["head"] = "mlp"
        source = yaml.safe_dump(self.settings, sort_keys=False)
        self.recipe.write_text(source)
        line = source.splitlines().index("head: mlp") + 1
        stdout, check = self.failed_command("check", self.model, "--json")
        report = json.loads(stdout)
        self.assertFalse(report["ok"])
        self.assertEqual(report["conflicts"][0]["fields"], ["head", "readout"])
        self.assertNotIn("alternatives", report)
        self.assertRegex(check, rf"line {line}\s+head: mlp")
        self.assertIn("readout.question_features", check)
        self.assertIn("one vector per candidate", check)
        self.assertNotIn("Verified fixes", check)
        self.assertIn("[B, C, H]", check)
        self.assertIn("[B, H]", check)
        for command in ("check", "train"):
            output, message = self.failed_command(
                command, self.recipe, "--device", "cpu"
            )
            self.assertEqual(output, "")
            self.assertEqual(message.partition("\n")[2], check.partition("\n")[2])
        self.assertEqual(self.recipe.read_text(), source)

    def test_training_overrides_are_reported(self):
        _, error = self.failed_command(
            "train", self.model, "--eval-steps", "5", "--device", "cpu"
        )
        self.assertRegex(error, r"--eval-steps\s+training.eval_steps: 5")
        self.assertIn("training.eval_steps requires data.validation", error)
        self.assertNotIn("eval_steps: null", error)
        self.assertNotIn("Verified fixes", error)

    def test_layout_errors_distinguish_default_and_explicit_settings(self):
        self.settings["template"] = "joint"
        self.write_recipe()
        stdout, error = self.failed_command("check", self.model, "--json")
        report = json.loads(stdout)
        self.assertEqual(report["conflicts"][0]["code"], "template.layout")
        self.assertRegex(error, r"default\s+question_layout: independent")
        self.assertIn("template: joint", error)
        self.assertNotIn("alternatives", report)

        self.settings["template"] = "independent"
        self.settings["backbone"]["attention"] = "bidirectional"
        self.write_recipe()
        stdout, error = self.failed_command("check", self.model, "--json")
        self.assertIn("[backbone.layout]", error)
        self.assertIn("attention: bidirectional", error)
        self.assertNotIn("alternatives", json.loads(stdout))

    def test_unknown_component_suggests_discovery_without_changing_the_recipe(self):
        self.settings["head"] = "missing-head"
        self.write_recipe()
        output, error = self.failed_command("check", self.model, "--json")
        self.assertNotIn("alternatives", json.loads(output))
        self.assertIn("[component.missing]", error)
        self.assertIn("head: missing-head", error)
        self.assertIn("candidate-linear", error)
        self.assertIn("puzuo components list --kind heads", error)

    def test_check_identifies_missing_validation_split(self):
        from puzuo.check import preview

        self.settings["training"]["eval_steps"] = 1
        self.write_recipe()
        result = preview(self.model)
        self.assertEqual(result["conflicts"][0]["code"], "training.validation_split")
        self.assertNotIn("alternatives", result)

    def test_joint_candidate_head_reports_required_features(self):
        from puzuo.check import preview

        self.settings.update(
            question_layout="joint",
            template="joint",
            readout="question-anchor",
            data={"train": "train.jsonl"},
            training={"max_steps": 1},
        )
        self.write_recipe()
        original = self.recipe.read_bytes()
        result = preview(self.model)
        self.assertEqual(self.recipe.read_bytes(), original)
        self.assertEqual(result["conflicts"][0]["code"], "head.candidate_features")
        self.assertNotIn("alternatives", result)

    def test_candidate_template_capability_requires_option_end_and_checks_real_samples(
        self,
    ):
        from puzuo.check import preview

        path = self.component_dir / "templates/independent/candidate.jinja"
        self.settings["template"] = "candidate"
        self.write_recipe()
        path.write_text(
            "{# puzuo\nname: candidate\n-#}{{ input.material }} {# option.end #}"
        )
        result = preview(self.model)
        self.assertEqual(result["conflicts"][0]["code"], "readout.candidate_positions")
        self.assertNotIn(
            "template.candidate_positions",
            result["capabilities"]["template"]["provides"],
        )

        path.write_text(
            "{# puzuo\nname: candidate\n-#}{{ input.material }}"
            "{% if false %}{{ options[0].end }}{% endif %}"
        )
        sample = self.root / "request.json"
        sample.write_text(json.dumps(self.request))
        result = preview(self.model, sample)
        self.assertEqual(result["conflicts"][0]["code"], "readout.candidate_positions")
        self.assertIn("question 'two'", result["conflicts"][0]["message"])
        self.assertIn(
            "template.candidate_positions",
            result["capabilities"]["template"]["provides"],
        )

        (self.model / "train.jsonl").write_text(
            "\n" + json.dumps({**self.request, "targets": self.targets}) + "\n"
        )
        for command in ("check", "train"):
            with (
                self.subTest(command=command),
                redirect_stderr(StringIO()) as diagnostics,
                self.assertRaises(SystemExit),
            ):
                self.command(command, self.model)
            message = diagnostics.getvalue()
            self.assertIn("[readout.candidate_positions]", message)
            self.assertIn("train.jsonl:2: question 'two'", message)
            self.assertIn("template: candidate", message)

    def test_training_parameters_are_validated_at_each_entry_point(self):
        self.settings["training"]["epochs"] = 0
        self.write_recipe()
        for command in ("check", "train"):
            with (
                self.subTest(command=command),
                redirect_stderr(StringIO()) as diagnostics,
                self.assertRaises(SystemExit),
            ):
                self.command(command, self.model)
            self.assertIn(
                "[training.epochs] training.epochs must be a positive integer",
                diagnostics.getvalue(),
            )

    def test_candidate_tokenizer_without_offsets_reports_a_conflict(self):
        from transformers import AutoTokenizer

        from puzuo.check import preview

        tokenizer = Mock(wraps=AutoTokenizer.from_pretrained(self.root / "base"))
        tokenizer.is_fast = False
        with patch.object(AutoTokenizer, "from_pretrained", return_value=tokenizer):
            result = preview(self.model)
        self.assertEqual(
            [item["code"] for item in result["conflicts"]],
            ["readout.candidate_tokenizer"],
        )
        self.assertEqual(result["conflicts"][0]["missing"], ["template.token_offsets"])
        self.assertNotIn("alternatives", result)
