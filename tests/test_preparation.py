"""Data formatting with the Puzuo preparation stack."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from puzuo.recipe.configuration import file_sha256
from puzuo.data.prepare import compact_rows, target_row, training_questions
from puzuo.data.prepared import (
    PREPARED_FORMAT,
    check_base,
    read_prepared,
    tokenizer_fingerprints,
)


class PreparationTests(unittest.TestCase):
    def test_prepared_fingerprint_rejects_changed_chat_template(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            for filename in ("config.json", "tokenizer.json", "tokenizer_config.json"):
                (base / filename).write_text("{}")
            chat = base / "chat_template.jinja"
            chat.write_text("old prompt")
            prepared = {
                "format": PREPARED_FORMAT,
                "base_config_sha256": file_sha256(base / "config.json"),
                "tokenizer_files_sha256": tokenizer_fingerprints(base),
            }
            check_base(base, prepared)
            chat.write_text("new prompt")
            with self.assertRaisesRegex(ValueError, "chat_template.jinja"):
                check_base(base, prepared)
            chat.unlink()
            with self.assertRaisesRegex(ValueError, "chat_template.jinja"):
                check_base(base, prepared)

    def test_accepted_choice_keys_follow_order(self):
        self.assertEqual(target_row("choice", ["c", "a", "b"], ["a", "c"]), [0, 1])
        self.assertEqual(target_row("noul", ["false", "true"], True), 1)
        with self.assertRaises(ValueError):
            target_row("score", ["0", "1"], 2)

    def test_both_creates_noul_targets(self):
        request = {
            "state": "example",
            "questions": {
                "q": {
                    "type": "choice",
                    "criteria": {"a": "one", "b": "two", "c": "three"},
                }
            },
        }
        targets = {"q": ["a", "c"]}
        rows = list(training_questions(request, targets, "both"))
        self.assertEqual(
            [question["type"] for _, question, _, _ in rows],
            ["choice", "noul", "noul", "noul"],
        )
        self.assertEqual([label for _, _, label, _ in rows[1:]], [True, False, True])
        self.assertEqual(
            [origin for _, _, _, origin in rows],
            [("q", None), ("q", "a"), ("q", "b"), ("q", "c")],
        )

    def test_prepared_batches_restore_material_and_permutations(self):
        header = {
            "format": PREPARED_FORMAT,
            "attention": "prefix",
            "readout": "question-last",
            "label_ids": [11, 12],
            "init_label_ids": [11, 12],
            "head_rows": {"choice": [0, 1]},
        }
        one = {
            "input_ids": [1, 2, 3],
            "prefix_length": 2,
            "type": "choice",
            "num_options": 2,
            "target": 1,
            "choice_pair": {
                "input_ids": [1, 2, 4],
                "prefix_length": 2,
                "original_to_paired": [1, 0],
            },
        }
        two = {
            "input_ids": [7, 8, 9],
            "prefix_length": 2,
            "type": "choice",
            "num_options": 2,
            "target": 0,
        }
        original = [one, two]
        with TemporaryDirectory() as temp:
            current = Path(temp) / "current.jsonl"
            records = [
                row
                for original_row in original
                for row in compact_rows([deepcopy(original_row)])
            ]
            self.assertEqual(records[0], {"shared_input_ids": [1, 2]})
            self.assertEqual(records[1]["choice_pair"]["input_tail"], [4])
            current.write_text("\n".join(map(json.dumps, [header, *records])))
            _, indexed = read_prepared(current, expected=header)
            self.assertEqual(indexed.__getitems__([1, 0, 1]), [two, one, two])
            self.assertEqual([item.pair_length for item in indexed.metadata], [3, 0])
            self.assertEqual(
                [item.shared_prefix_length for item in indexed.metadata], [2, 2]
            )
            # The uncompressed second row must not inherit the preceding record's storage prefix.
            causal = [
                {k: v for k, v in r.items() if k != "prefix_length"}
                for r in deepcopy(records)
            ]
            causal[1]["choice_pair"]["prefix_length"] = 0
            current.write_text(
                "\n".join(map(json.dumps, [{**header, "attention": "causal"}, *causal]))
            )
            _, indexed = read_prepared(current)
            self.assertEqual(
                [item.shared_prefix_length for item in indexed.metadata], [2, 0]
            )
            for data_format in ("puzuo-prepared-v3", "puzuo-prepared-v4"):
                with self.subTest(data_format=data_format):
                    current.write_text(
                        "\n".join(
                            map(
                                json.dumps,
                                [{**header, "format": data_format}, *records],
                            )
                        )
                    )
                    with self.assertRaisesRegex(
                        ValueError, f"expected {header['format']}"
                    ):
                        read_prepared(current)
