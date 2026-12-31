"""Only compare matching workloads, regardless of the measured device."""

from copy import deepcopy
import json
from pathlib import Path
from runpy import run_path
import unittest


class BenchmarkTests(unittest.TestCase):
    def test_retrieval_cutoff_counts_missed_positives(self):
        script = run_path(
            str(Path(__file__).resolve().parents[1] / "benchmarks/retrieval.py")
        )
        score = script["ranking_metrics"]
        ranks = {"a": ["z", "b", "c"], "x": ["z"]}
        gold = {"a": {"b", "c"}, "x": {"w"}}
        self.assertEqual(score(ranks, gold, 2), {"recall@2": 0.25, "mrr@2": 0.25})
        with self.assertRaisesRegex(ValueError, "No relevant"):
            score({"q": ["d"]}, {"q": set()}, 1)

    def test_regressions_and_mismatched_workloads(self):
        root = Path(__file__).resolve().parents[1] / "benchmarks"
        compare = run_path(str(root / "compare.py"))["compare"]
        base = json.loads((root / "results/h100.json").read_bytes())
        current = deepcopy(base)
        self.assertTrue(compare(base, current)["ok"])
        run = current["cases"]["baseline"]
        run["questions_per_second"] *= 0.5
        run["peak_allocated_bytes_by_rank"][0] *= 2
        run["validation"]["choice"]["nll"] += 0.5
        run["inference"]["1"]["median_batch_ms"] *= 2
        report = compare(base, current, cases=["baseline"])
        self.assertFalse(report["ok"])
        self.assertEqual(
            {row["metric"] for row in report["checks"] if not row["passed"]},
            {"questions_per_second", "peak_bytes", "choice.nll", "median_batch_ms.1"},
        )
        run["forward_tokens"] += 1
        with self.assertRaisesRegex(ValueError, "forward_tokens"):
            compare(base, current)
        with self.assertRaisesRegex(ValueError, "missing benchmark"):
            compare(base, current, cases=["missing"])

    def test_endurance_reads_full_log_and_final_checkpoint(self):
        from tempfile import TemporaryDirectory

        stability = run_path(
            str(Path(__file__).resolve().parents[1] / "benchmarks/quality.py")
        )["stability"]
        with TemporaryDirectory() as folder:
            log = Path(folder) / "metrics.jsonl"
            events = [
                dict(
                    event="train",
                    step=i,
                    loss=0.25,
                    grad_norm=1.0,
                    allocated_bytes=1024,
                )
                for i in range(1, 252)
            ]
            events.extend(
                [
                    dict(event="warning", code="loss_spike"),
                    dict(event="checkpoint_saved", step=250),
                    dict(event="checkpoint_saved", step=251),
                ]
            )

            def write():
                log.with_name("events.jsonl").write_text(
                    "".join(json.dumps(e) + "\n" for e in events)
                )

            write()
            result = stability(log, 251)
            self.assertEqual(result["warnings"], {"loss_spike": 1})
            self.assertEqual(result["mean_loss_by_100"], [0.25, 0.25])
            events[0]["grad_norm"] = float("inf")
            write()
            with self.assertRaises(RuntimeError):
                stability(log, 251)
            events[0]["grad_norm"] = 1
            events.pop()
            write()
            with self.assertRaises(RuntimeError):
                stability(log, 251)

    def test_held_out_quality(self):
        from tempfile import TemporaryDirectory

        quality = run_path(
            str(Path(__file__).resolve().parents[1] / "benchmarks/quality.py")
        )
        with TemporaryDirectory() as folder:
            path = Path(folder) / "data"
            path.write_text("label,review\n0,Not good\n0,not   GOOD\n1,Great\n")
            splits = quality["classify"]("hotel", path)
            self.assertEqual(len(splits["train"] + splits["test"]), 2)
            path.write_text("Ada\tB-person\nwalks\tO\n\t\nParis\tB-location\n")
            splits = quality["tagging"](path, path)
            self.assertEqual(len(splits["train"]), 2)
            self.assertEqual(splits["test"], [])
            self.assertIn(["ENT", "O"], [r["tags"] for r in splits["train"]])
        scores = quality["scores"](
            [
                {"targets": [truth], "prediction": pred}
                for truth, pred in [
                    ("ENT", "ENT"),
                    ("O", "ENT"),
                    ("ENT", "O"),
                    ("O", "O"),
                ]
            ],
            "ENT",
        )
        self.assertEqual(scores["f1"], 0.5)
