"""Smoke checks for the package CLI and pointwise decisions."""

from contextlib import redirect_stderr, redirect_stdout
from importlib.resources import files
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import puzuo
from puzuo.cli import main
from puzuo.recipe.model_directory import load_model
from puzuo.core.pointwise import expand_pointwise, restore_choices


class PublicInterfaceTests(unittest.TestCase):
    def test_recipe_diagnostics_locate_merged_keys_and_yaml_syntax_errors(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "model.yaml"

            def check(source):
                path.write_text(source)
                with (
                    redirect_stdout(StringIO()) as output,
                    redirect_stderr(StringIO()) as diagnostics,
                    self.assertRaises(SystemExit) as error,
                ):
                    main(["check", str(path), "--scope", "recipe", "--json"])
                self.assertEqual(error.exception.code, 2)
                self.assertFalse(json.loads(output.getvalue())["ok"])
                self.assertEqual(path.read_text(), source)
                return diagnostics.getvalue()

            inherited = "backbone:\n  <<: {path: absent}\n"
            self.assertRegex(check(inherited), r"line 2\s+backbone.path: absent")
            message = check(inherited + "  path: replacement\n")
            self.assertIn("[backbone.missing]", message)
            self.assertRegex(message, r"line 3\s+backbone.path: replacement")
            self.assertNotIn("absent", message)
            syntax = check("backbone:\n  path: [invalid}\n")
            self.assertIn("model.yaml:2:17", syntax)
            self.assertNotIn("Traceback", syntax)

    def test_component_package_outlives_cached_factory_only_while_in_use(self):
        import gc
        from copy import copy
        from puzuo.core.catalog import load_component, load_component_module

        files = (
            (
                "__init__.py",
                b"class Readout:\n    def __call__(self):\n        from .helper import value\n        return value\nCOMPONENTS = {'test': Readout}\n",
            ),
            ("helper.py", b"value = 3\n"),
        )
        component = load_component(Path("readout.py"), files, "test")
        package = component._loaded.module.__name__
        directory = Path(component._loaded.module.__file__).parent
        cloned = copy(component)
        del component
        load_component.cache_clear()
        load_component_module.cache_clear()
        self.assertEqual(cloned(), 3)
        self.assertTrue(directory.is_dir())
        self.assertIn(f"{package}.helper", sys.modules)
        del cloned
        gc.collect()
        self.assertFalse(directory.exists())
        self.assertNotIn(package, sys.modules)
        self.assertNotIn(f"{package}.helper", sys.modules)

    def test_backbone_snapshots_are_isolated_by_family(self):
        from puzuo.core import catalog
        from puzuo.core.backbones import BUILTINS

        snapshots = {}
        for name, adapter in BUILTINS.items():
            code = catalog.registered_code(
                catalog.BUNDLED_COMPONENTS, "backbones", name
            )
            family = adapter.model_types[0]
            self.assertEqual(
                code.entry.relative_to(catalog.BUNDLED_COMPONENTS / "backbones")
                .parts[0]
                .removesuffix(".py"),
                family,
            )
            self.assertEqual(
                snapshots.setdefault(family, code.fingerprint()), code.fingerprint()
            )
            self.assertEqual(
                set(code.manifest()["files"]),
                {"__init__.py", "kernels.py"}
                if family == "qwen3_5"
                else {"__init__.py"},
            )
        self.assertEqual(len(set(snapshots.values())), len(snapshots))

    def test_core_list_matches_framework_registries(self):
        from puzuo.core.backbones import BUILTINS
        from puzuo.core.tasks import CORE_TASKS

        with redirect_stdout(StringIO()) as output:
            main(["components", "list", "--json"])
        rows = json.loads(output.getvalue())
        self.assertEqual(
            {r["name"] for r in rows if r["group"] == "types"}, set(CORE_TASKS)
        )
        self.assertEqual(
            {
                r["name"]: r["attention_modes"]
                for r in rows
                if r["group"] == "backbones"
            },
            {name: list(adapter.attention_modes) for name, adapter in BUILTINS.items()},
        )
        with redirect_stdout(StringIO()) as output:
            main(["components", "list"])
        for name in (*CORE_TASKS, *BUILTINS):
            self.assertIn(name, output.getvalue())

    def test_component_interface_versions_are_independent(self):
        from puzuo.core.extensions import (
            INTERFACE_VERSIONS,
            validate_component_versions,
        )

        with patch.dict(INTERFACE_VERSIONS, heads=2):
            versions = {
                "head": {"interface_version": 2},
                "task": {"interface_version": 1},
                "backbone": {"interface_version": 1},
            }
            validate_component_versions(versions)
            with self.assertRaisesRegex(
                ValueError, "head uses interface version None; expected 2"
            ):
                validate_component_versions({**versions, "head": {}})
        with self.assertRaisesRegex(ValueError, "unknown components: heda, tempalte"):
            validate_component_versions({"heda": {}, "tempalte": {}})

    def test_recipe_selects_types_independently_of_template(self):
        with TemporaryDirectory() as directory:
            manifest = Path(directory) / "model.yaml"
            for types in (["score"], ["choice", "noul"], ["noul", "choice", "score"]):
                manifest.write_text(
                    json.dumps({"types": types, "template": "independent"})
                )
                model = load_model(manifest, require_train=False)
                self.assertEqual(model.experiment.components["types"], types)
                self.assertEqual(list(model.experiment.components["labels"]), types)
            for invalid in ([], ["score", "score"], ["unknown"], "choice", None):
                with (
                    self.subTest(types=invalid),
                    self.assertRaisesRegex(ValueError, "types must list"),
                ):
                    manifest.write_text(json.dumps({"types": invalid}))
                    load_model(manifest, require_train=False)

    def test_answer_table_sets_option_limits(self):
        from puzuo.core.tasks import resolve_task_layout

        table = {"choice": list("ABC"), "noul": list("AB"), "score": list("ABCDE")}
        spec = {"types": ["choice", "score"], "labels": table}
        self.assertEqual(resolve_task_layout(spec)[2], {"choice": 3, "score": 5})
        with self.assertRaisesRegex(ValueError, "answer-code count"):
            resolve_task_layout({**spec, "labels": {"choice": [], "score": ["A", "B"]}})

    def test_decoded_values(self):
        from puzuo.core.tasks import resolve_task

        choice = resolve_task("choice").decode(["refund", "keep"], [], [0.75, 0.25])
        self.assertEqual(choice["choice"], "refund")
        self.assertEqual(choice["probabilities"], {"refund": 0.75, "keep": 0.25})
        noul = resolve_task("noul")
        keys, descriptions = noul.options({"true": "Yes", "false": "No"}, {})
        self.assertEqual(keys, ["false", "true"])
        self.assertAlmostEqual(
            noul.decode(keys, descriptions, [0.08, 0.92])["noul"], 0.92
        )
        score = resolve_task("score").decode(
            ["0", "1", "2"], ["Poor", "Fair", "Good"], [0.1, 0.3, 0.6]
        )
        self.assertEqual(score["probabilities"], {"0": 0.1, "1": 0.3, "2": 0.6})
        self.assertAlmostEqual(score["score"], 1.5)

    def test_component_files_reject_duplicate_keys_and_allow_yaml_merge_overrides(self):
        from puzuo.recipe.configuration import definition

        with TemporaryDirectory() as directory:
            yaml_file = Path(directory) / "settings.yaml"
            yaml_file.write_text(
                "defaults: &base\n  attention: causal\nbackbone:\n  <<: *base\n  attention: blocks\n"
            )
            self.assertEqual(definition(yaml_file)["backbone"], {"attention": "blocks"})
            yaml_file.write_text(
                "defaults: &base\n  attention: causal\n  attention: prefix\nbackbone: {<<: *base}\n"
            )
            with self.assertRaisesRegex(
                ValueError, "settings.yaml:3: duplicate key 'attention'"
            ):
                definition(yaml_file)
            yaml_file.write_text('{"head": "linear", "head": "mlp"}')
            with self.assertRaisesRegex(ValueError, "duplicate key 'head'"):
                definition(yaml_file)

    def test_recipes_and_component_listing_ignore_installed_entry_points(self):
        from puzuo.core.readouts import READOUTS, resolve_readout

        with (
            TemporaryDirectory() as directory,
            patch(
                "puzuo.core.extensions.entry_points",
                side_effect=AssertionError(
                    "project discovery queried installed extensions"
                ),
            ),
        ):
            root = Path(directory)
            from puzuo.core.catalog import BUNDLED_COMPONENTS
            from puzuo.core.component_manifest import init_components

            init_components(root / "components", BUNDLED_COMPONENTS)
            (root / "components/readouts/shadow.py").write_text(
                'COMPONENTS = {"question-mean": object, "custom-mean": object}\n'
                'raise RuntimeError("should not load")\n'
            )
            model = root / "model.yaml"
            for config, match in (
                ("readout: custom-mean", "should not load"),
                (
                    "readout: question-last\nhead: external",
                    "heads/external was not found",
                ),
            ):
                model.write_text(config)
                with self.assertRaisesRegex(ValueError, match):
                    load_model(model, require_train=False)
            model.write_text("readout: question-mean")
            with self.assertRaisesRegex(ValueError, "multiple implementations"):
                load_model(model, require_train=False)
            (root / "components/readouts/shadow.py").unlink()
            selected = load_model(model, require_train=False)
            self.assertEqual(
                selected.experiment.components["readout"]["type"], "question-mean"
            )
            self.assertIs(
                type(resolve_readout("question-mean")), READOUTS["question-mean"]
            )
            with (
                redirect_stdout(StringIO()) as listing,
                patch.object(Path, "cwd", return_value=root),
            ):
                main(["components", "list", "--kind", "readouts", "--json"])
            self.assertEqual(
                {row["name"]: row["source"] for row in json.loads(listing.getvalue())},
                dict.fromkeys(READOUTS, "project"),
            )

    def test_template_and_schema_packaged(self):
        from puzuo.core.catalog import BUNDLED_COMPONENTS
        from puzuo.core.component_manifest import DEFAULT_COMPONENT_FILES

        self.assertEqual(
            {path for path in DEFAULT_COMPONENT_FILES if path.startswith("templates/")},
            {"templates/independent/independent.jinja", "templates/joint/joint.jinja"},
        )
        for path in DEFAULT_COMPONENT_FILES:
            self.assertTrue((BUNDLED_COMPONENTS / path).is_file(), path)
        with (
            TemporaryDirectory() as directory,
            redirect_stdout(StringIO()) as output,
            patch.object(Path, "cwd", return_value=Path(directory)),
        ):
            main(["components", "list", "--kind", "templates", "--json"])
        names = {row["name"] for row in json.loads(output.getvalue())}
        self.assertTrue({"independent", "joint"} <= names)
        schema = json.loads(
            files("puzuo.schemas")
            .joinpath("training.schema.json")
            .read_text(encoding="utf-8")
        )
        self.assertIn("puzuo-v2", schema["title"])
        self.assertIn("targets", schema["required"])
        from puzuo.core.settings import ATTENTION_MODES
        from puzuo.core.tasks import CORE_TASKS

        from puzuo.recipe.configuration import (
            DATA_DEFAULTS,
            DATA_SPLITS,
            TRAINING_DEFAULTS,
            OPTIONAL_TRAINING,
        )

        recipe = json.loads(
            files("puzuo.schemas").joinpath("model.schema.json").read_text()
        )["properties"]
        self.assertCountEqual(
            recipe["training"]["properties"],
            TRAINING_DEFAULTS.keys() | OPTIONAL_TRAINING,
        )
        self.assertCountEqual(
            recipe["data"]["properties"],
            DATA_DEFAULTS.keys()
            | set(DATA_SPLITS)
            | {"snapshot_prepared", "source", "processors", "sampler", "collator"},
        )
        self.assertEqual(recipe["types"], recipe["tasks"])
        self.assertEqual(recipe["tasks"]["items"], {"$ref": "#/$defs/componentName"})
        self.assertCountEqual(
            recipe["backbone"]["properties"]["attention"]["enum"], ATTENTION_MODES
        )
        self.assertCountEqual(
            schema["$defs"]["question"]["properties"]["type"]["examples"], CORE_TASKS
        )

    def test_backbone_profile_uses_checkpoint_model_type(self):
        from transformers import OPTConfig, Qwen2Config, Qwen3Config, Qwen3_5TextConfig

        from puzuo.core.backbones import resolve_backbone

        with TemporaryDirectory() as directory:
            checkpoint = Path(directory)
            Qwen3Config().save_pretrained(checkpoint)
            for mode in ("causal", "prefix", "blocks"):
                with self.subTest(mode=mode):
                    self.assertEqual(
                        resolve_backbone(checkpoint, mode)[1]["model_type"], "qwen3"
                    )

            Qwen2Config().save_pretrained(checkpoint)
            self.assertEqual(
                resolve_backbone(checkpoint, "blocks")[1]["model_type"], "qwen2"
            )

            profile = resolve_backbone(checkpoint, "causal")[1]
            with self.assertRaisesRegex(
                ValueError, "settings differ from the saved model"
            ):
                resolve_backbone(
                    checkpoint,
                    "causal",
                    shared_prefix_training=True,
                    expected_profile={**profile, "packed_attention_modes": []},
                )
            with self.assertRaisesRegex(
                ValueError, "settings differ from the saved model"
            ):
                resolve_backbone(
                    checkpoint,
                    "causal",
                    expected_profile={**profile, "packed_attention_modes": ["missing"]},
                )
            with self.assertRaisesRegex(
                ValueError, "settings differ from the saved model"
            ):
                resolve_backbone(
                    checkpoint,
                    "causal",
                    expected_profile={**profile, "lora_target_modules": ["q_proj"]},
                )
            with self.assertRaisesRegex(
                ValueError, "settings differ from the saved model"
            ):
                resolve_backbone(checkpoint, "causal", expected_profile=None)
            Qwen3_5TextConfig(
                num_hidden_layers=1, layer_types=["linear_attention"]
            ).save_pretrained(checkpoint)
            with self.assertRaisesRegex(
                ValueError, "at least one full-attention layer"
            ):
                resolve_backbone(checkpoint, "bidirectional")
            OPTConfig().save_pretrained(checkpoint)
            (checkpoint / "puzuo_backbone.json").write_text(
                json.dumps({**profile, "model_type": "opt"})
            )
            with self.assertRaisesRegex(
                ValueError, "unsupported backbone model_type 'opt'"
            ):
                resolve_backbone(checkpoint, "causal")

    def test_gemma3_composite_checkpoint_loads_original_text_weights(self):
        import torch
        from transformers import (
            Gemma3Config,
            Gemma3ForConditionalGeneration,
            Gemma3TextConfig,
            SiglipVisionConfig,
        )

        from puzuo.core.backbones import load_backbone, resolve_backbone

        text = Gemma3TextConfig(
            vocab_size=32,
            hidden_size=32,
            intermediate_size=64,
            head_dim=8,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            layer_types=["sliding_attention"],
            sliding_window=8,
        )
        vision = SiglipVisionConfig(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            image_size=16,
            patch_size=8,
        )
        model = Gemma3ForConditionalGeneration(
            Gemma3Config(text_config=text, vision_config=vision, mm_tokens_per_image=4)
        )
        device = torch.device("cpu")
        with TemporaryDirectory() as path:
            model.save_pretrained(path)
            config, profile = resolve_backbone(path, "bidirectional")
            loaded = load_backbone(path, device, config)
            with_labels, initial = load_backbone(path, device, config, [0, 1])
            self.assertEqual(profile["model_type"], "gemma3_text")
            for name, expected in model.model.language_model.state_dict().items():
                torch.testing.assert_close(
                    loaded.state_dict()[name], expected.bfloat16(), atol=0, rtol=0
                )
                torch.testing.assert_close(
                    with_labels.state_dict()[name], expected.bfloat16(), atol=0, rtol=0
                )
            torch.testing.assert_close(
                initial,
                model.get_output_embeddings().weight[:2].bfloat16().float(),
                atol=0,
                rtol=0,
            )

    def test_module_help_from_other_directory(self):
        package_root = Path(puzuo.__file__).resolve().parents[1]
        with TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-m", "puzuo", "--help"],
                cwd=directory,
                capture_output=True,
                text=True,
                check=True,
                env={**os.environ, "PYTHONPATH": str(package_root)},
            )
        self.assertIn("usage: puzuo", result.stdout)
        for command in (
            "check",
            "train",
            "evaluate",
            "export",
            "infer",
            "inspect",
            "components",
            "runs",
            "cache",
        ):
            self.assertIn(command, result.stdout)

    def test_matrix_validates_supported_and_unsupported_recipes(self):
        from component_matrix import bundled_component_cases, run_matrix
        from puzuo.core.catalog import (
            BUNDLED_COMPONENTS,
            PYTHON_GROUPS,
            SUFFIXES,
            component_names,
            component_entries,
        )
        from puzuo.core.component_manifest import DEFAULT_COMPONENT_FILES

        report = run_matrix()
        self.assertTrue(
            report["ok"], [case for case in report["cases"] if not case["passed"]]
        )
        cases = {case["case"]: case for case in report["cases"]}
        self.assertEqual(len(cases), len(report["cases"]))
        names = {case.name for case in bundled_component_cases()}
        declared = sum(
            len(component_names(path)) if group in PYTHON_GROUPS else 1
            for group in SUFFIXES
            if group in ("templates", "heads", "labels")
            for path in component_entries(BUNDLED_COMPONENTS, group)
            if path.relative_to(BUNDLED_COMPONENTS).as_posix()
            in DEFAULT_COMPONENT_FILES
        )
        self.assertEqual(len(names), declared)
        self.assertTrue(all(cases[name]["passed"] for name in names))
        for name in (
            "components-template-independent",
            "components-head-candidate-linear",
            "core-readout-candidate-last",
            "core-readout-question-last",
            "qwen35-causal",
        ):
            self.assertTrue(cases[name]["passed"])
        self.assertTrue(cases["question-linear-token-init"]["passed"])
        self.assertEqual(cases["qwen2-blocks-flash-packed"]["conflicts"], [])
        self.assertEqual(
            cases["qwen2-prefix-flash"]["expected_conflicts"],
            ["training.attention_backend"],
        )
        self.assertEqual(
            cases["qwen3-unknown-backend"]["expected_conflicts"],
            ["training.attention_backend"],
        )
        self.assertTrue(cases["native-mean-mlp"]["passed"])
        for name in (
            "candidate-shared-linear",
            "candidate-position-linear",
            "project-candidate-head",
        ):
            self.assertEqual(cases[name]["conflicts"], [])
        self.assertEqual(
            cases["candidate-prefix"]["expected_conflicts"],
            ["readout.candidate_attention"],
        )
        self.assertNotIn("alternatives", cases["candidate-prefix"])
        self.assertEqual(
            cases["project-candidate-head-needs-backbone"]["conflicts"][0]["missing"],
            ["backbone.packed"],
        )

    def test_user_owned_recipe_and_components(self):
        import yaml

        with TemporaryDirectory() as directory, redirect_stderr(StringIO()):
            root = Path(directory)
            config_path = root / "experiment" / "model.yaml"
            config_path.parent.mkdir()
            config = {"backbone": {"path": None}, "data": {}}
            train = root / "train.jsonl"
            train.write_text(
                json.dumps(
                    {
                        "state": "Inspection",
                        "questions": {
                            "rating": {
                                "type": "score",
                                "criteria": [
                                    "poor",
                                    "fair",
                                    "good",
                                    "very good",
                                    "excellent",
                                ],
                            }
                        },
                        "targets": {"rating": 2},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            config["head"] = "mlp"
            config["data"]["train"] = "../train.jsonl"
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            recipe = load_model(root / "experiment").experiment
            with self.assertRaisesRegex(ValueError, "set backbone.path"):
                recipe.base_path()
            with redirect_stdout(StringIO()) as report:
                main(["inspect", str(root / "experiment")])
            self.assertEqual(
                json.loads(report.getvalue())["splits"]["train"]["records"], 1
            )
            config["backbone"]["path"] = "../shared/checkpoint"
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            recipe = load_model(root / "experiment").experiment
            self.assertEqual(recipe.base_path(), root / "shared/checkpoint")
            self.assertEqual(recipe.components["readout"]["type"], "question-mean")
            self.assertEqual(recipe.components["head"]["type"], "mlp")
            self.assertEqual(recipe.components["template"]["name"], "independent")
            config["readout"] = "question-last"
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            self.assertEqual(
                load_model(config_path).experiment.components["template"]["name"],
                "independent",
            )
            component_dir = root / "components"
            with patch.object(Path, "cwd", return_value=root):
                main(["components", "init"])
                main(["components", "new", "template", "new-prompt"])
            template = component_dir / "templates/independent/new-prompt.jinja"
            self.assertIn("{{ input.material }}", template.read_text())

    def test_deployment_commands_are_not_registered(self):
        for command in ("serve", "predict", "verify"):
            with self.subTest(command=command), redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit) as error:
                    main([command])
                self.assertEqual(error.exception.code, 2)

    def test_recipe_resolves_relative_paths(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "study"
            model.mkdir()
            (model / "prompt.jinja").write_text("{{ input.material }}")
            config = model / "model.yaml"
            base = "backbone: {path: ../weights/local}\ndata: {train: data.jsonl}\n"
            config.write_text(base + "training: {shared_prefix_training: true}\n")
            recipe = load_model(model).experiment
            self.assertEqual(recipe.base_path(), root / "weights/local")
            self.assertTrue(recipe.training["shared_prefix_training"])
            config.write_text(base + "training: {typo: 5}\n")
            with self.assertRaisesRegex(ValueError, "unknown training options"):
                load_model(model)
            config.write_text(base + "output: ./inside\n")
            self.assertEqual(load_model(model).experiment.output_dir, model / "inside")
            config.write_text(
                "backbone: {path: ../weights/local, revision: unspecified}\ndata: {train: data.jsonl}\n"
            )
            with self.assertRaisesRegex(
                ValueError, "unknown backbone options: revision"
            ):
                load_model(model)

    def test_pointwise_preserves_question_and_candidate_ids(self):
        request = {
            "state": "sample",
            "questions": {
                "choice": {"type": "choice", "criteria": {"b": "large", "a": None}},
                "choice__candidate_0": {
                    "type": "noul",
                    "instructions": "original question",
                },
            },
        }
        expanded, choices = expand_pointwise(request)
        self.assertEqual(len(expanded["questions"]), 3)
        self.assertEqual(expanded["questions"][choices["choice"]["a"]]["type"], "noul")
        self.assertEqual(
            expanded["questions"][choices["choice"]["a"]]["_candidate"],
            {"key": "a", "description": "a"},
        )
        native = {
            "answers": {
                qid: {"type": "noul", "noul": 0.6} for qid in expanded["questions"]
            }
        }
        answer = restore_choices(native, request["questions"], choices)["answers"]
        self.assertEqual(answer["choice"]["choice"], "b")
        self.assertAlmostEqual(sum(answer["choice"]["probabilities"].values()), 1.0)
        self.assertEqual(answer["choice__candidate_0"]["noul"], 0.6)
