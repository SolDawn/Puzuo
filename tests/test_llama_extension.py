"""Exercise the built-in Llama text backbone and a project head together."""

from contextlib import redirect_stdout
from io import StringIO
from inspect import getsource
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from puzuo.core.backbones import LlamaBackbone
from test_inference import inspection_template


class NormalizedLinear:
    interface_version = 1

    def validate(self, options):
        if options:
            raise ValueError("fixture_normalized takes no additional options")

    def build(self, input_size, output_size, options):
        from torch import nn

        return nn.Sequential(
            nn.LayerNorm(input_size), nn.Linear(input_size, output_size)
        )


def save_tiny_llama(directory):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    specials = [
        "<|begin_of_text|>",
        "<|end_of_text|>",
        "<|start_header_id|>",
        "<|end_header_id|>",
        "<|eot_id|>",
        "<|reserved_special_token_0|>",
    ]
    vocab = {
        s: i
        for i, s in enumerate([*specials, *sorted(pre_tokenizers.ByteLevel.alphabet())])
    }
    engine = Tokenizer(models.BPE(vocab, []))
    engine.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    engine.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=engine,
        bos_token=specials[0],
        eos_token=specials[1],
        extra_special_tokens=specials[2:],
    )
    tokenizer.chat_template = (
        "{{ bos_token }}{{ date_string | default('current-date') }}"
        "{% for m in messages %}<|start_header_id|>{{ m.role }}"
        "<|end_header_id|>\n\n{{ m.content }}<|eot_id|>{% endfor %}"
        "{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}"
    )
    config = LlamaConfig(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        rope_parameters={
            "rope_type": "llama3",
            "factor": 8.0,
            "high_freq_factor": 4.0,
            "low_freq_factor": 1.0,
            "original_max_position_embeddings": 512,
        },
        pad_token_id=tokenizer.pad_token_id,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(73)
        LlamaForCausalLM(config).save_pretrained(directory)
    tokenizer.save_pretrained(directory)


class LlamaExtensionTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "pyproject.toml").touch()
        self.cache = self.root / "cache" / "puzuo"
        cache_env = patch.dict(
            os.environ, {"PUZUO_CACHE": "", "XDG_CACHE_HOME": str(self.cache.parent)}
        )
        cache_env.start()
        self.addCleanup(cache_env.stop)
        self.model = self.root / "llama-test"
        self.model.mkdir()
        self.recipe = self.model / "model.yaml"
        self.output = self.root / "outputs/llama-test"
        from puzuo.core.catalog import BUNDLED_COMPONENTS

        self.component_dir = self.root / "components"
        from puzuo.core.component_manifest import init_components

        init_components(self.component_dir, BUNDLED_COMPONENTS)
        self.write_recipe(
            {
                "output": "../outputs/llama-test",
                "backbone": {"path": "../weights"},
                "template": "inspection-prompt",
                "prompt": {"chat_system": None},
                "readout": "question-last",
                "head": "fixture_normalized",
                "data": {"train": "train.jsonl", "validation": "validation.jsonl"},
                "training": {
                    "max_steps": 1,
                    "batch_size": 3,
                    "gradient_accumulation": 1,
                    "lora_rank": 2,
                    "attention_backend": "eager",
                },
            }
        )
        self.write_data()
        save_tiny_llama(self.root / "weights")

        (self.component_dir / "heads/normalized.py").write_text(
            getsource(NormalizedLinear)
            + '\nCOMPONENTS = {"fixture_normalized": NormalizedLinear}\n'
        )

    def write_data(self):
        questions = {
            "complete": {
                "type": "noul",
                "instructions": "Is the form complete?",
                "criteria": {"false": "Missing evidence", "true": "Complete"},
            },
            "action": {
                "type": "choice",
                "instructions": "What should happen next?",
                "criteria": {
                    "approve": "Approve the form",
                    "ask": "Ask for the receipt",
                },
            },
            "priority": {
                "type": "score",
                "instructions": "How urgent is it?",
                "criteria": ["low", "medium", "high"],
            },
        }
        train = {
            "state": "The form is missing a receipt.",
            "questions": questions,
            "targets": {"complete": False, "action": "ask", "priority": 1},
        }
        request = {
            "state": "The form and receipt were submitted.",
            "questions": questions,
        }
        validation = {
            **request,
            "targets": {"complete": True, "action": "approve", "priority": 0},
        }
        for name, record in (
            ("train.jsonl", train),
            ("validation.jsonl", validation),
            ("request.json", request),
        ):
            (self.model / name).write_text(json.dumps(record) + "\n", encoding="utf-8")
        (self.component_dir / "templates/independent/fixture_review.jinja").write_text(
            inspection_template(
                "{{ input.material }}\n{{ question.text }}{% if candidate %} 候选：{{ candidate.text }}{% endif %}\n"
                "{% for option in options %}{{ option.label }}. {{ option.text }}\n{% endfor %}{{ question.anchor }}"
            ),
            encoding="utf-8",
        )

    def run_cli(self, command, *args):
        from puzuo.cli import main

        with redirect_stdout(StringIO()) as output:
            main([command, *map(str, args)])
        return output.getvalue()

    def recipe_settings(self):
        import yaml

        return yaml.safe_load(self.recipe.read_text(encoding="utf-8"))

    def write_recipe(self, settings):
        self.recipe.write_text(json.dumps(settings), encoding="utf-8")

    def test_registered_llama_jinja_and_head_round_trip_selects_serving_backend(self):
        from puzuo.inference import DecisionModel

        report = json.loads(
            self.run_cli(
                "check", self.model, "--json", "--sample", self.model / "request.json"
            )
        )
        self.assertTrue(report["ok"])
        self.assertEqual(report["resolved"]["profile"]["model_type"], "llama")
        self.assertEqual(report["resolved"]["head"]["type"], "fixture_normalized")
        self.assertIn("Is the form complete?", report["previews"]["complete"]["prompt"])

        self.run_cli("train", self.model, "--device", "cpu")
        (run,) = self.output.glob("v[0-9]*")
        metrics = json.loads(
            self.run_cli("evaluate", run, "--device", "cpu", "--verify-weights")
        )["metrics"]
        self.assertEqual(set(metrics), {"noul", "choice", "score"})
        self.run_cli(
            "export",
            run,
            "--device",
            "cpu",
            "--verify-weights",
            "--include-component-code",
        )

        exported = run / "export"
        spec = json.loads(
            (exported / "decision_config.json").read_text(encoding="utf-8")
        )
        self.assertEqual(
            spec["backbone"]["model_type"], report["resolved"]["profile"]["model_type"]
        )
        self.assertIn("heads/fixture_normalized", spec["python_components"])
        self.assertIn("backbones/llama", spec["python_components"])
        self.assertFalse((exported / "puzuo_backbone.json").exists())
        self.assertEqual(spec["head"]["type"], "fixture_normalized")
        model = DecisionModel(exported, device="cpu", trust_export_code=True)
        self.assertEqual(model.backbone.config._attn_implementation, "sdpa")
        explicit = DecisionModel(
            exported, device="cpu", attention_backend="eager", trust_export_code=True
        )
        self.assertEqual(explicit.backbone.config._attn_implementation, "eager")
        request = self.model / "request.json"
        response = json.loads(
            self.run_cli(
                "infer",
                "--model",
                exported,
                "--request",
                request,
                "--device",
                "cpu",
                "--trust-export-code",
            )
        )
        self.assertEqual(
            {key: value["type"] for key, value in response["answers"].items()},
            {"complete": "noul", "action": "choice", "priority": "score"},
        )

    def test_bundled_layouts_bind_llama_anchors_to_the_right_question(self):
        from puzuo.core.templates import DecisionPrompt
        from puzuo.recipe.assembly import assemble, load_model_inputs

        request = json.loads((self.model / "request.json").read_text())
        settings = self.recipe_settings()
        del settings["template"]
        del settings["prompt"]
        settings["training"]["attention_backend"] = "sdpa"
        for layout, readout in (
            ("independent", "question-last"),
            ("joint", "question-anchor"),
        ):
            with self.subTest(layout=layout):
                settings.update(question_layout=layout, readout=readout, head="linear")
                self.write_recipe(settings)
                recipe, base = load_model_inputs(self.model)
                template = assemble(recipe.experiment, base).template
                marker = "<|reserved_special_token_0|>"
                questions = dict(reversed(request["questions"].items()))
                groups = list(template.render_request(request["state"], questions))
                self.assertEqual(
                    len(groups), 1 if layout == "joint" else len(questions)
                )
                for group in groups:
                    for key, prompt in group.items():
                        position = (
                            prompt.question_position
                            if layout == "joint"
                            else len(prompt.input_ids) - 1
                        )
                        self.assertEqual(
                            prompt.input_ids[position],
                            template.tokenizer.convert_tokens_to_ids(marker),
                        )
                        encoded = template.tokenizer(
                            prompt.text,
                            add_special_tokens=False,
                            return_offsets_mapping=True,
                        )
                        start, end = encoded.offset_mapping[position]
                        self.assertEqual(prompt.text[start:end], marker)
                        question_start = prompt.text.index(
                            questions[key]["instructions"]
                        )
                        self.assertEqual(
                            prompt.text.index(marker, question_start), start
                        )
                        self.assertEqual(
                            prompt.input_ids.count(template.tokenizer.bos_token_id), 1
                        )
                        self.assertIn(
                            "<|start_header_id|>user<|end_header_id|>", prompt.text
                        )
                        self.assertNotIn("<|im_start|>", prompt.text)
                        self.assertNotIn("current-date", prompt.text)
                        if layout == "independent":
                            self.assertTrue(prompt.text.endswith(marker))
                prompt_settings = template.spec["prompt"]
                unmapped = {
                    **template.spec,
                    "prompt": {
                        **prompt_settings,
                        "markers": {
                            **prompt_settings["markers"],
                            "score_anchor": {"qwen3": marker},
                        },
                    },
                }
                with self.assertRaisesRegex(
                    ValueError, "no entry for model_type 'llama'"
                ):
                    DecisionPrompt(template.tokenizer, unmapped)

    def test_joint_cache_requires_length_independent_rope_and_supported_backend(self):
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(self.root / "weights")
        adapter = LlamaBackbone()
        config._attn_implementation = "sdpa"
        for rope_type in ("llama3", "default", "dynamic", "longrope"):
            config.rope_parameters["rope_type"] = rope_type
            self.assertEqual(
                adapter.supports_joint_prefix_cache(config),
                rope_type in ("default", "llama3"),
            )
        config.rope_parameters["rope_type"] = "llama3"
        config._attn_implementation = "flash_attention_2"
        self.assertFalse(adapter.supports_joint_prefix_cache(config))

    def test_llama_sdpa_respects_prefix_and_question_visibility(self):
        import torch
        from transformers import AutoModel
        from puzuo.core.attention import BackboneBatch
        from puzuo.core.backbones import resolve_backbone_profile

        config, _, adapter = resolve_backbone_profile(self.root / "weights")
        model = AutoModel.from_pretrained(
            self.root / "weights", attn_implementation="sdpa"
        ).eval()
        ids = torch.tensor([[1, 2, 3, 4, 5], [1, 2, 8, 4, 5], [1, 2, 3, 4, 9]])
        mask = torch.ones_like(ids, dtype=torch.bool)
        for mode in ("prefix", "blocks"):
            with self.subTest(mode=mode), torch.inference_mode():
                adapter.validate(config, mode, False)
                batch = BackboneBatch(
                    ids, mask, mask.sum(1), torch.tensor([3, 3, 3]), ids.device, mode
                )
                hidden = adapter.forward_hidden(model, batch)
                self.assertFalse(torch.allclose(hidden[0, 0], hidden[1, 0]))
                torch.testing.assert_close(hidden[0, :3], hidden[2, :3])
                self.assertEqual(
                    torch.allclose(hidden[0, 3], hidden[2, 3]), mode == "prefix"
                )

    def test_check_rejects_a_lora_target_peft_cannot_wrap(self):
        from puzuo.check import preview

        with patch.object(LlamaBackbone, "lora_target_modules", ("layers",)):
            report = preview(self.model)
        self.assertFalse(report["ok"])
        self.assertIn("Target module ModuleList", report["conflicts"][0]["message"])

    def test_check_previews_pointwise_views_and_flags_broken_candidate_prompt(self):
        from puzuo.check import preview
        from puzuo.data.prepared import read_prepared

        settings = self.recipe_settings()
        settings["data"]["choice_strategy"] = "pointwise"
        self.write_recipe(settings)
        report = preview(self.model)
        self.assertTrue(report["ok"])
        self.assertIn("候选：", report["previews"]["action__candidate_0"]["prompt"])
        self.assertNotIn(
            "Does this candidate", report["previews"]["action__candidate_0"]["prompt"]
        )
        self.assertEqual(
            list(report["previews"]),
            ["complete", "priority", "action__candidate_0", "action__candidate_1"],
        )
        self.run_cli("train", self.model, "--device", "cpu")
        from puzuo.recipe.configuration import file_sha256

        train_digest = file_sha256(self.model / "train.jsonl")
        rows = next(
            rows
            for path in self.cache.glob("prepared/*/data.jsonl")
            for header, rows in [read_prepared(path)]
            if header["preparation"]["source_sha256"] == train_digest
        )
        self.assertEqual(
            [row.length for row in rows.metadata],
            [row["tokens"] for row in report["previews"].values()],
        )

        template = self.component_dir / "templates/independent/fixture_review.jinja"
        template.write_text(
            inspection_template("{{ input.material }}\n{{ question.anchor }}"),
            encoding="utf-8",
        )
        report = preview(self.model)
        self.assertFalse(report["ok"])
        self.assertEqual(report["conflicts"][0]["code"], "sample.invalid")
        self.assertIn("action__candidate_0", report["conflicts"][0]["message"])

    def test_pointwise_validation_predictions_calibration_and_export_agree_on_original_questions(
        self,
    ):
        from puzuo.inference import DecisionModel

        settings = self.recipe_settings()
        settings["data"].update(choice_strategy="both", calibration="calibration.jsonl")
        settings["deployment"] = {"choice_strategy": "pointwise"}
        settings["training"].update(
            eval_steps=1, export_on_finish=True, export_include_component_code=True
        )
        raw = json.loads((self.model / "validation.jsonl").read_text())
        (self.model / "calibration.jsonl").write_text(
            json.dumps({**raw, "state": "Calibration document."})
        )
        self.write_recipe(settings)
        self.run_cli("train", self.model, "--device", "cpu")
        (run,) = self.output.glob("v*")
        destination = self.root / "predictions.jsonl"
        report = json.loads(
            self.run_cli(
                "evaluate", run, "--device", "cpu", "--predictions", destination
            )
        )
        self.assertEqual(report["split"], "validation")
        self.assertEqual(report["choice_strategy"], "pointwise")
        self.assertEqual(report["metrics"]["choice"]["count"], 1)
        self.assertEqual(report["metrics"]["noul"]["count"], 1)
        self.assertIn("  /  pointwise  /  ", (run / "logs/train.log").read_text())
        predictions = {
            row["question_id"]: row
            for row in map(json.loads, destination.read_text().splitlines())
        }
        self.assertEqual(predictions.keys(), raw["questions"].keys())
        choice = predictions["action"]
        self.assertIsNone(choice["candidate_id"])
        self.assertEqual(choice["targets"], ["approve"])
        spec = json.loads((run / "export/decision_config.json").read_text())
        provenance = json.loads((run / "provenance/export.json").read_text())
        self.assertEqual(provenance["calibration"]["method"], "fitted")
        self.assertEqual(report["temperature"], spec["temperature"])
        self.assertEqual(
            report["calibration_sha256"], provenance["calibration"]["source_sha256"]
        )
        answer = DecisionModel(
            run / "export", device="cpu", trust_export_code=True
        ).predict(raw)["answers"]["action"]
        self.assertEqual(answer["choice"], choice["prediction"])
        for key, value in answer["probabilities"].items():
            self.assertAlmostEqual(value, choice["probabilities"][key], delta=0.01)
        invalid = self.root / "broken.json"
        invalid.write_text("{}")
        with self.assertRaises(SystemExit):
            self.run_cli(
                "export",
                run,
                "--include-component-code",
                "--sample",
                invalid,
                "--output",
                self.root / "broken",
                "--device",
                "cpu",
            )
        self.assertFalse((self.root / "broken").exists())
        report_path = self.root / "report.json"
        report_path.write_text(json.dumps(report))
        self.run_cli(
            "export",
            run,
            "--include-component-code",
            "--sample",
            self.model / "request.json",
            "--evaluation",
            report_path,
            "--output",
            self.root / "verified",
            "--device",
            "cpu",
        )
        reused = json.loads((self.root / "provenance/verified.json").read_text())
        self.assertEqual(reused["calibration"]["method"], "evaluation_report")
        head_source = (
            self.root / "verified/components/heads/fixture_normalized/__init__.py"
        )
        head_source.write_text(head_source.read_text() + "\n# changed\n")
        with self.assertRaisesRegex(
            ValueError, "component source differs from the saved fingerprint"
        ):
            DecisionModel(self.root / "verified", device="cpu", trust_export_code=True)

    def test_change_in_choice_strategy_prepares_different_data(self):
        from puzuo.data.prepared import read_prepared

        self.run_cli("train", self.model, "--device", "cpu")
        settings = self.recipe_settings()
        settings["data"]["choice_strategy"] = "pointwise"
        self.write_recipe(settings)
        self.run_cli("train", self.model, "--device", "cpu")
        views = {}
        for path in self.cache.glob("prepared/*/data.jsonl"):
            header, rows = read_prepared(path)
            views[header["preparation"]["choice_strategy"]] = len(rows)
        self.assertEqual(views, {"listwise": 3, "pointwise": 4})

    def test_check_runs_data_dependent_head_forward_and_rejects_wrong_shape(self):
        import torch
        from torch import nn

        from puzuo.check import preview

        class DataDependent(nn.Module):
            def forward(self, values):
                return values * 2 if values[0, 0].item() > 0 else values

        class Head(NormalizedLinear):
            def build(self, input_size, output_size, options):
                return nn.Sequential(
                    DataDependent(), nn.Linear(input_size, output_size)
                )

        class WrongWidth(NormalizedLinear):
            def build(self, input_size, output_size, options):
                return nn.Linear(input_size, output_size + 1)

        from puzuo.core.catalog import instantiate

        with patch(
            "puzuo.core.catalog.instantiate",
            side_effect=lambda c: Head() if c.group == "heads" else instantiate(c),
        ):
            state = torch.random.get_rng_state()
            self.assertTrue(preview(self.model)["ok"])
            torch.testing.assert_close(torch.random.get_rng_state(), state)
        with patch(
            "puzuo.core.catalog.instantiate",
            side_effect=lambda c: (
                WrongWidth() if c.group == "heads" else instantiate(c)
            ),
        ):
            report = preview(self.model)
        self.assertFalse(report["ok"])
        self.assertIn("decision head must output", report["conflicts"][0]["message"])
