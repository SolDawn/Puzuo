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
