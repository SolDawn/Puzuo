"""Check dataset inspection on small JSONL files."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from puzuo.cli import main


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def command(*args):
    with redirect_stdout(StringIO()) as output:
        main(list(map(str, args)))
    return json.loads(output.getvalue())


class DiagnosticsTests(unittest.TestCase):
    def test_overlap_counts_each_pair_and_deduplicates_within_each_split(self):
        from puzuo.recipe.quality import quality

        row = {
            "state": "private content",
            "questions": {
                "route": {"type": "choice", "criteria": {"a": "A", "b": "B"}},
                "hours": {"type": "regression", "criteria": "Hours"},
            },
            "targets": {"route": "a", "hours": 2},
        }
        equivalent = {
            **row,
            "questions": {
                **row["questions"],
                "route": {"type": "choice", "criteria": {"b": "B", "a": "A"}},
            },
            "targets": {"route": ["a"], "hours": 2.0},
        }
        changed = {**row, "targets": {"route": "b", "hours": 2}}
        with TemporaryDirectory() as folder:
            files = {
                name: Path(folder) / name for name in ("train", "validation", "test")
            }
            write_jsonl(files["train"], [row])
            write_jsonl(files["validation"], [equivalent, changed])
            write_jsonl(files["test"], [equivalent])
            report = quality(files, {})
        self.assertEqual(report["duplicate_questions"], {"validation": 2})
        self.assertEqual(
            report["cross_split_questions"],
            {"train/validation": 2, "train/test": 2, "validation/test": 2},
        )
        self.assertEqual(report["label_counts"], {"choice": {"a": 1}})
        self.assertEqual(
            report["conflicts"],
            [
                {
                    "task": "choice",
                    "first": ["validation", 1],
                    "second": ["validation", 2],
                }
            ],
        )
        self.assertNotIn(row["state"], json.dumps(report))

    def test_analysis_points_to_invalid_held_out_label(self):
        from puzuo.recipe.quality import quality

        with TemporaryDirectory() as folder:
            path = Path(folder) / "validation.jsonl"
            write_jsonl(
                path,
                [
                    {
                        "state": "item",
                        "questions": {
                            "hours": {"type": "regression", "criteria": "Hours"}
                        },
                        "targets": {"hours": "two"},
                    }
                ],
            )
            with self.assertRaisesRegex(
                ValueError, r"validation.jsonl:1: question 'hours'.*finite numeric"
            ):
                quality({"validation": path}, {})

    def test_inspection_reports_label_counts_duplicates_and_overlap(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            train, validation = root / "train.jsonl", root / "validation.jsonl"
            questions = {
                "done": {
                    "type": "noul",
                    "instructions": "Is it finished?",
                    "criteria": {"false": "No", "true": "Yes"},
                }
            }
            record = {
                "state": "Review finished.",
                "questions": questions,
                "targets": {"done": True},
            }
            write_jsonl(train, [record, record, {**record, "targets": {"done": False}}])
            write_jsonl(validation, [{**record, "state": " review  finished.\n"}])
            result = command("inspect", "--train", train, "--validation", validation)
            summary = result["splits"]["train"]
            self.assertEqual(
                summary["by_task"]["noul"]["accepted_labels"], {"true": 2, "false": 1}
            )
            self.assertEqual(summary["duplicate_records"]["count"], 1)
            self.assertEqual(summary["repeated_questions"]["count"], 2)
            self.assertEqual(
                summary["conflicting_targets"]["examples"][0]["repeated"],
                {"line": 3, "question_id": "done"},
            )
            overlap = result["overlap"]["train/validation"]
            self.assertEqual(overlap["materials"]["count"], 1)
            self.assertEqual(overlap["questions"]["count"], 1)

            write_jsonl(train, [{**record, "state": None}])
            write_jsonl(validation, [{**record, "state": None}])
            overlap = command("inspect", "--train", train, "--validation", validation)[
                "overlap"
            ]["train/validation"]
            self.assertEqual(overlap["materials"]["count"], 0)
            self.assertEqual(overlap["questions"]["count"], 1)

    def test_training_conflicts_locate_each_invalid_setting(self):
        from puzuo.recipe.compatibility import check_training_parameters
        from puzuo.recipe.configuration import TRAINING_DEFAULTS

        bad = dict(
            epochs=0,
            batch_size=-2,
            gradient_accumulation=0,
            save_steps=0,
            seed="abc",
            save_total_limit=-1,
            bf16_autocast="false",
            lora_dropout=2.0,
            weight_decay=-1,
        )
        errors = list(check_training_parameters({**TRAINING_DEFAULTS, **bad}))
        self.assertCountEqual([c.code for c in errors], [f"training.{k}" for k in bad])
        for conflict in errors:
            self.assertEqual(conflict.as_dict()["fields"], [conflict.code])

    def test_recipe_errors_identify_the_selected_task_branch(self):
        from puzuo.check import preview

        cases = [
            ({"name": "../bad"}, "recipe.invalid", ["name"]),
            (
                {"types": ["choice"], "heads": {"choice": "ordinal"}},
                "head.score_only",
                ["heads.choice", "types"],
            ),
            (
                {"types": ["choice"], "heads": {"choice": "candidate-linear"}},
                "head.candidate_features",
                ["heads.choice", "readout"],
            ),
            (
                {"types": ["regression"], "task_losses": {"regression": "bce"}},
                "loss.targets",
                ["task_losses.regression", "types"],
            ),
            (
                {"types": ["multilabel"], "task_losses": {"multilabel": "mse"}},
                "loss.targets",
                ["task_losses.multilabel", "types"],
            ),
            (
                {"types": ["regression"], "loss": "bce"},
                "loss.targets",
                ["loss", "types"],
            ),
        ]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "model.yaml"
            for recipe, code, fields in cases:
                with self.subTest(recipe=recipe):
                    source = json.dumps(recipe)
                    path.write_text(source)
                    report = preview(path, scope="recipe")
                    self.assertFalse(report["ok"])
                    (conflict,) = report["conflicts"]
                    self.assertEqual(conflict["code"], code)
                    self.assertEqual(conflict["fields"], fields)
                    self.assertEqual(path.read_text(), source)
