"""Exercise the recipe wizard against local data, a tiny backbone and project assets."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import yaml

from puzuo.check import preview
from puzuo.cli import main
from puzuo.core.catalog import BUNDLED_COMPONENTS
from puzuo.recipe.draft import (
    Checkpoint,
    draft_components,
    tokenizer_limits,
    type_choices,
)
from puzuo.recipe.discovery import discover
from test_inference import save_tiny_qwen3


class RecipeWizardTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.root)
        cache = patch.dict(os.environ, {"PUZUO_CACHE": str(self.root / "cache")})
        cache.start()
        self.addCleanup(cache.stop)
        self.directory = self.root / "recipes/my-model"
        self.target = self.directory / "model.yaml"

    def prepare(self):
        save_tiny_qwen3(self.root / "weights/tiny")
        examples = Path(__file__).resolve().parents[1] / "data/example"
        copytree(examples, "data/example")
        sample = json.loads((examples / "train.jsonl").read_text().splitlines()[0])
        for key in ("questions", "targets"):
            sample[key] = {"next_action": sample[key]["next_action"]}
        Path("choose one.jsonl").write_text(json.dumps(sample) + "\n")

    def wizard(self, answers, *args, status=0):
        stdout, stderr = StringIO(), StringIO()
        with (
            patch("sys.stdin", StringIO("".join(s + "\n" for s in answers))),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            try:
                main(["init", *map(str, args)])
            except SystemExit as exc:
                code = exc.code
            else:
                code = 0
        self.assertEqual(code, status, stderr.getvalue())
        self.assertEqual(stdout.getvalue(), "" if status else str(self.target) + "\n")
        return stderr.getvalue()

    def test_project_task_is_discovered_without_running_its_code(self):
        self.prepare()
        from puzuo.cli.components import new_component
        from puzuo.recipe.draft import data_requirements

        root = Path("components")
        root.mkdir()
        source, _ = new_component(root, "task", "route")
        source.write_text(
            "from pathlib import Path\nPath('executed').touch()\n" + source.read_text()
        )
        (root / "labels").mkdir()
        (root / "labels/route.json").write_text(
            json.dumps({"name": "route", "labels": {"route": ["A", "B", "C"]}})
        )
        data = Path("choose one.jsonl")
        data.write_text(data.read_text().replace('"choice"', '"route"'))
        self.assertEqual(data_requirements(data), {"route": 3})
        self.assertFalse(Path("executed").exists())
        self.wizard(["", "1", str(data), "", "", "", "", "", "", "", "y"])
        raw = yaml.safe_load(self.target.read_bytes())
        self.assertEqual(raw["types"], ["route"])
        self.assertEqual(raw["labels"], "route")
        self.assertTrue(Path("executed").exists())

    def test_default_recipe_covers_both_splits_and_is_portable(self):
        self.prepare()
        log = self.wizard(
            ["", "1", "", "data/example/validation.jsonl", "", "", "", "", "", "", "y"]
        )
        self.assertIn("candidate-last needs task.choice_only", log)
        self.assertIn("ordinal needs task.score_only", log)
        self.assertIn("Unavailable ·", log)
        self.assertNotIn("  auto", log)
        self.assertIn("puzuo train recipes/my-model/model.yaml", log)
        self.assertNotIn("\x1b", log)
        raw = yaml.safe_load(self.target.read_bytes())
        self.assertEqual(raw["types"], ["noul", "choice", "score"])
        self.assertEqual(
            raw["data"]["validation"], "../../data/example/validation.jsonl"
        )
        self.assertEqual(raw["backbone"]["path"], "../../weights/tiny")
        self.assertEqual(list(self.directory.iterdir()), [self.target])
        os.chdir(self.directory)
        report = preview(self.target)
        self.assertTrue(report["ok"], report["conflicts"])
        self.assertTrue(report["coverage"]["model_shapes"])

    def test_invalid_then_back_recomputes_head_and_attention(self):
        self.prepare()
        log = self.wizard(
            [
                "missing",
                "",
                "choose one.jsonl",
                "",
                "choice",
                "independent",
                "question-mean",
                "b",
                "candidate-last",
                "ordinal",
                "candidate-set",
                "prefix",
                "causal",
                "standard",
                "y",
            ],
            self.directory,
        )
        self.assertIn("config.json", log)
        self.assertIn("ordinal is unavailable", log)
        self.assertIn("candidate-linear", log)
        self.assertIn("prefix is unavailable", log)
        self.assertIn("candidate-last requires causal attention", log)
        raw = yaml.safe_load(self.target.read_bytes())
        self.assertEqual(raw["backbone"]["attention"], "causal")
        self.assertEqual(raw["types"], ["choice"])
        self.assertEqual(raw["head"], "candidate-set")
        self.assertEqual(raw["readout"], "candidate-last")
        self.assertEqual(raw["data"], {"train": "../../choose one.jsonl"})

    def test_joint_template_selects_anchor_and_can_be_revised_from_review(self):
        self.prepare()
        log = self.wizard(
            [
                "",
                "",
                "",
                "",
                "joint",
                "question-anchor",
                "linear",
                "",
                "",
                "b",
                "b",
                "causal",
                "",
                "y",
            ],
            self.directory,
        )
        self.assertIn("attention: bidirectional", log)
        self.assertIn("Template and readout must use the same question layout", log)
        raw = yaml.safe_load(self.target.read_bytes())
        self.assertEqual(raw["backbone"]["attention"], "causal")
        self.assertEqual(raw["readout"], "question-anchor")
        self.assertEqual(raw["question_layout"], "joint")

    def test_failed_check_never_publishes_even_when_destination_is_missing(self):
        self.prepare()
        Path("duplicate.jsonl").write_bytes(
            Path("data/example/train.jsonl").read_bytes()
        )
        log = self.wizard(
            ["", "", "duplicate.jsonl", "", "", "", "", "", "", "yes", "q"],
            self.directory,
            status=1,
        )
        self.assertIn("data.duplicate_split", log)
        self.assertIn("Nothing written", log)
        self.assertNotIn("Traceback", log)
        self.assertFalse(self.directory.parent.exists())

    def test_project_components_filtered_for_label_capacity_and_tokenizer(self):
        copytree(BUNDLED_COMPONENTS, "components")
        small = Path("components/labels/small.json")
        small.write_text(
            json.dumps({"name": "small", "labels": {"choice": ["A", "B"]}})
        )

        def options(n, fast):
            rows, required = draft_components(
                self.target,
                Checkpoint(
                    "qwen3",
                    ["causal"],
                    {} if fast else {"candidate-last": "slow tokenizer"},
                ),
                ({"choice": 2}, {"choice": n}),
            )
            types = type_choices(rows, "qwen3", required)[0]
            report = discover(
                rows,
                {"backbones": "qwen3", "types": types},
                explain=("readouts", "labels"),
            )
            if not fast:
                self.assertIn(
                    "slow tokenizer",
                    report["unavailable"]["readouts"]["candidate-last"],
                )
                self.assertIn(
                    "3 codes, found 2", report["unavailable"]["labels"]["small"]
                )
            return report["compatible"]

        self.assertIn("small", options(2, True)["labels"])
        limited = options(3, False)
        self.assertNotIn("small", limited["labels"])
        self.assertNotIn("candidate-last", limited["readouts"])
        Path("components/labels/standard.json").unlink()
        self.assertIn("standard", options(3, True)["labels"])

    def test_tokenizer_filters_layout_and_readout_before_selection(self):
        from test_inference import tiny_qwen_tokenizer

        tokenizer = tiny_qwen_tokenizer([])
        tokenizer.chat_template = None
        limits = tokenizer_limits(tokenizer, "qwen3")
        self.assertEqual(set(limits), {"joint"})
        self.assertIn("question-last", tokenizer_limits(tokenizer, "llama"))
        checkpoint = Checkpoint("qwen3", ["causal"], limits)
        rows, required = draft_components(self.target, checkpoint, ({"noul": 2},))
        options = discover(rows, {"backbones": "qwen3", "types": list(required)})
        self.assertEqual(options["compatible"]["templates"], ["independent"])

    def test_no_overwrite_or_files_on_cancel(self):
        for answers in ([], ["b", "q"], ["", "q"]):
            self.assertIn("Cancelled", self.wizard(answers, status=1))
            self.assertFalse(self.directory.parent.exists())
        with patch("builtins.input", side_effect=KeyboardInterrupt):
            self.wizard([], status=130)
        self.directory.mkdir(parents=True)
        self.target.write_text("mine")
        self.assertIn("already exists", self.wizard([], self.directory, status=2))
        self.assertEqual(self.target.read_text(), "mine")
        self.target.unlink()
        self.target.symlink_to("missing")
        self.assertIn("already exists", self.wizard([], self.target, status=2))
        self.assertTrue(self.target.is_symlink())

    def test_declining_preview_does_not_execute_components_or_create_recipe(self):
        self.prepare()
        with patch("puzuo.check.preview") as check:
            log = self.wizard(
                ["", "", "", "", "", "", "", "", "", ""], self.directory, status=1
            )
        check.assert_not_called()
        self.assertIn("Review model.yaml", log)
        self.assertFalse(self.directory.parent.exists())

    @unittest.skipUnless(os.name == "posix", "pipe input test uses a POSIX terminal")
    def test_keyboard_navigation(self):
        from prompt_toolkit.application import create_app_session
        from prompt_toolkit.input import create_pipe_input
        from prompt_toolkit.output import DummyOutput
        from puzuo.cli.prompts import choose

        with (
            create_pipe_input() as keys,
            create_app_session(input=keys),
            patch("prompt_toolkit.output.create_output", return_value=DummyOutput()),
            patch("puzuo.cli.prompts.interactive", return_value=True),
            redirect_stdout(StringIO()),
        ):
            keys.send_text("\x1b[B\r")
            self.assertEqual(
                choose({"one": "First", "two": "Second", "three": "Third"}), "two"
            )
            keys.send_text("\x1b[A\r")
            self.assertEqual(
                choose({"one": "First", "two": "Second", "three": "Third"}), "three"
            )
