"""Selection, run reports and experiment search on real offline checkpoints."""

from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import csv
import json
import os
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import yaml

from puzuo.cli import main
from puzuo import api
from importlib.resources import files
from jsonschema import Draft202012Validator
from puzuo.runs.checkpoints import checkpoint_directories, run_checkpoint
from puzuo.runs.comparison import compare_runs, report_text
from puzuo.runs.library import annotate
from puzuo.runs.selection import objective, score, update_selection
from puzuo.sweeps.planning import (
    plan_sweep,
    device_names,
    component_digest,
    ranking_conditions,
)
from puzuo.sweeps.engine import execute_sweep, resume_sweep, exclusive
from test_inference import save_tiny_qwen3


class SearchTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.root)
        cache = patch.dict(
            os.environ,
            {"PUZUO_CACHE": str(self.root / "cache"), "CUDA_VISIBLE_DEVICES": ""},
        )
        cache.start()
        self.addCleanup(cache.stop)
        source = Path(__file__).resolve().parents[1]
        copytree(source / "recipes/example", "recipes/example")
        copytree(source / "data/example", "data/example")
        self.recipe = Path("recipes/example/model.yaml")
        cfg = yaml.safe_load(self.recipe.read_text())
        cfg["training"].update(
            epochs=4,
            save_total_limit=1,
            save_steps=1,
            eval_steps=1,
            best_model={"metric": "accuracy", "weights": {"choice": 2, "score": 1}},
            early_stopping={"patience": 2, "min_delta": 1},
        )
        self.recipe.write_text(yaml.safe_dump(cfg))
        save_tiny_qwen3(self.root / "weights/Qwen3-0.6B")

    def command(self, *args):
        with redirect_stdout(StringIO()) as output, redirect_stderr(StringIO()):
            main(list(map(str, args)))
        return output.getvalue().strip()

    def test_selection_resume_report_and_export(self):
        run = Path(self.command("train", self.recipe, "--device", "cpu"))
        schema = json.loads(
            files("puzuo.schemas").joinpath("event.schema.json").read_text()
        )
        validator = Draft202012Validator(schema)
        for line in (run / "logs/events.jsonl").read_text().splitlines():
            validator.validate(json.loads(line))
        from puzuo.dashboard.workspace import Workspace

        workspace = Workspace(self.root)
        item = workspace.details(run)
        self.assertEqual(item["status"], "Completed")
        self.assertTrue(item["checks"])
        self.assertIn("last_step", workspace.runs()[0])
        _, best = run_checkpoint(run, best=True)
        self.assertEqual(best.name, "step-00000001")
        self.assertEqual(
            [p.name for p in checkpoint_directories(best.parent)],
            ["step-00000001", "step-00000003"],
        )
        self.assertTrue(json.loads((best.parent / "best.json").read_text())["stopped"])
        child = Path(
            self.command(
                "train",
                "--resume",
                run,
                "--best",
                "--max-steps",
                "2",
                "--device",
                "cpu",
            )
        )
        self.assertEqual(run_checkpoint(child, best=True)[1].name, best.name)
        output = run / "reports/validation.json"
        report = json.loads(
            self.command(
                "evaluate", run, "--best", "--device", "cpu", "--output", output
            )
        )
        self.assertEqual(report["checkpoint"], str(best))
        self.command("export", run, "--best", "--device", "cpu")
        self.assertTrue((run / "export/decision_config.json").exists())
        self.command("runs", "tag", run, "baseline", "--note", "demo")
        results = json.loads(
            self.command(
                "runs",
                "list",
                "outputs",
                "--search",
                "demo",
                "--tag",
                "baseline",
                "--json",
            )
        )
        self.assertEqual([item["directory"] for item in results], [str(run)])
        self.assertEqual(annotate(run, remove=["baseline"])["tags"], [])
        result = json.loads(self.command("runs", "compare", run, child, "--json"))
        self.assertTrue(result["comparable"])
        self.assertIn("macro.accuracy", result["runs"][0]["quality"])
        self.assertIn("last.loss", result["runs"][0]["performance"])
        self.assertIn("train.score.loss", result["runs"][0]["performance"])
        self.assertEqual(api.compare([run, child]), result)
        self.assertEqual(len(api.runs("outputs", status="Completed")), 2)
        self.assertTrue(api.check(self.recipe)["ok"])
        self.assertIn("training.max_steps", [r["field"] for r in result["rows"]])
        self.command("runs", "report", run, child, "--output", "summary.csv")
        data = list(csv.reader(Path("summary.csv").read_text().splitlines()))
        self.assertEqual(len(set(map(len, data))), 1)
        self.assertIn("accuracy", report_text(result, "md"))
        output.write_text(json.dumps({**report, "source_sha256": "other"}))
        incompatible = compare_runs([run, child])
        self.assertFalse(incompatible["comparable"])
        self.assertFalse(
            any(
                row["delta"]
                for row in incompatible["rows"]
                if row["group"] == "quality"
            )
        )

    def test_grid_random_and_queue_recovery(self):
        path = Path("experiment.yaml")
        options = {
            "base": str(self.recipe),
            "name": "mix",
            "combinations": {
                "readout": ["question-mean", "candidate-last"],
                "head": ["mlp", "linear"],
                "training.max_steps": [1],
            },
            "objective": {"metric": "nll"},
        }
        path.write_text(yaml.safe_dump({"experiment": options}))
        report = json.loads(self.command("sweep", path, "--dry-run", "--json"))
        self.assertEqual((report["total"], report["valid"]), (4, 2))
        self.assertFalse(Path(report["directory"]).exists())
        options.update(search="random", trials=1, seed=73)
        path.write_text(yaml.safe_dump({"experiment": options}))
        plan = plan_sweep(path)
        self.assertEqual(plan["trials"], api.sweep(path, dry_run=True)["trials"])
        self.assertEqual(len(plan["trials"]), 1)
        root = Path(plan["directory"])
        with exclusive(root), self.assertRaisesRegex(ValueError, "already running"):
            execute_sweep(plan)
        with patch("puzuo.sweeps.engine.subprocess.Popen") as process:
            process.return_value.wait.return_value = 1
            bad = execute_sweep(plan, devices=["cpu"], retries=1)
            self.assertEqual(process.call_count, 2)
            self.assertEqual(bad["trials"][0]["status"], "failed")
        result = resume_sweep(root, devices=["cpu"])
        self.assertTrue(result["winner"], result["trials"])
        self.assertEqual(result["winner"]["attempt"], 3)
        self.assertTrue(
            json.loads(self.command("check", result["best_recipe"], "--json"))["ok"]
        )
        with patch("puzuo.sweeps.engine.subprocess.Popen") as process:
            again = execute_sweep(plan, devices=["cpu"])
            process.assert_not_called()
            self.assertEqual(again["winner"], result["winner"])
        changed = {**plan, "fingerprint": "stale"}
        with self.assertRaisesRegex(ValueError, "input changed"):
            execute_sweep(changed)

    def test_pause_preserves_training_state(self):
        stop = self.root / "pause"
        stop.touch()
        with patch.dict(os.environ, {"PUZUO_STOP_FILE": str(stop)}):
            run = Path(self.command("train", self.recipe, "--device", "cpu"))
        item = json.loads(self.command("runs", "show", run, "--json"))
        self.assertEqual(item["status"], "Paused")
        self.assertTrue(item["resumable"])
        resumed = Path(
            self.command("train", "--resume", run, "--max-steps", 2, "--device", "cpu")
        )
        self.assertEqual(run_checkpoint(resumed)[1].name, "step-00000002")


class ObjectiveTests(unittest.TestCase):
    def test_component_identity_ignores_only_installation_path(self):
        head = {
            "path": "/project/components/heads/mlp.py",
            "files": {"mlp.py": "sha1"},
            "interface_version": 1,
        }
        labels = {"labels/standard": {"sha256": "abc"}}
        report = {
            "extensions": {"heads/mlp": head},
            "resolved": {"data_components": labels},
        }
        identity = component_digest(report)
        head["path"] = "/site-packages/puzuo/components/heads/mlp.py"
        self.assertEqual(identity, component_digest(report))
        head["interface_version"] = 2
        self.assertNotEqual(identity, component_digest(report))
        head["interface_version"] = 1
        head["files"]["mlp.py"] = "sha2"
        self.assertNotEqual(identity, component_digest(report))
        head["files"]["mlp.py"] = "sha1"
        labels["labels/standard"]["sha256"] = "def"
        self.assertNotEqual(identity, component_digest(report))

    def test_ranking_conditions_respect_objective_scope(self):
        a = {
            "tasks": ["choice", "score"],
            "deployment": {"choice_strategy": "listwise"},
            "data": {},
        }
        b = {**a, "tasks": ["choice"]}
        self.assertNotEqual(ranking_conditions(a, {}), ranking_conditions(b, {}))
        metric = {"metric": "choice.nll"}
        self.assertEqual(ranking_conditions(a, metric), ranking_conditions(b, metric))
        b["deployment"] = {"choice_strategy": "pointwise"}
        self.assertNotEqual(
            ranking_conditions(a, metric), ranking_conditions(b, metric)
        )

    def test_global_weighted_and_task_metrics(self):
        values = {
            "noul": {"accuracy": 0.7},
            "score": {"accuracy": 0.3, "expected_level_mae": 1.25},
        }
        target = objective(
            {"metric": "accuracy", "weights": {"noul": 3, "score": 1}}, values
        )
        self.assertAlmostEqual(score(values, target), 0.6)
        self.assertEqual(
            score(values, objective({"metric": "score.accuracy"}, values)), 0.3
        )
        self.assertEqual(score(values, objective({"metric": "accuracy"}, values)), 0.5)
        settings = {
            "best_model": objective({"metric": "expected_level_mae"}, values),
            "early_stopping": {"patience": 1, "min_delta": 0.5},
        }
        before = update_selection(settings, None, values, 1)
        values["score"]["expected_level_mae"] = 1.2
        after = update_selection(settings, before, values, 2)
        self.assertEqual(after["step"], 2)
        self.assertTrue(after["stopped"])
        for invalid in (
            {"mode": "unknown"},
            {"weights": {"noul": 0}},
            {"metric": "count"},
            {"metric": "choice.accuracy"},
        ):
            with self.assertRaises(ValueError):
                objective(invalid, values)
        self.assertEqual(device_names("0,2"), ["cuda:0", "cuda:2"])
        with self.assertRaises(ValueError):
            device_names("cuda:0,0")
