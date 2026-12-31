"""Exercise public CLI, dashboard and inference workflows in external projects."""

from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
import os
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient

from puzuo.cli import main
from puzuo.data.tools import browse, records, transform, grouped_split, save
from puzuo.dashboard.server import create_app
from puzuo.inference import DecisionModel
from puzuo.recipe.model_directory import load_model
from puzuo.recipe.pipeline import overrides
from puzuo.reports import classification, ranking, filter_predictions
from puzuo.runs.maintenance import maintain
from puzuo.serving import create_app as serve
from test_inference import save_tiny_qwen3

SOURCE = Path(__file__).resolve().parents[1]


class Project(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(folder.name)
        patcher = patch.dict(
            os.environ,
            {"PUZUO_CACHE": str(self.root / "cache"), "CUDA_VISIBLE_DEVICES": ""},
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        copytree(SOURCE / "recipes/example", "recipes/example")
        copytree(SOURCE / "data/example", "data/example")
        self.path = Path("recipes/example/model.yaml")
        self.train = Path("data/example/train.jsonl")
        self.weights = self.root / "weights/Qwen3-0.6B"
        save_tiny_qwen3(self.weights)
        self.sample = json.loads(Path("recipes/example/request.json").read_text())
        self.web = TestClient(
            create_app(self.root), base_url="http://127.0.0.1", headers={"x-puzuo": "1"}
        )
        self.addCleanup(self.web.close)

    def cmd(self, *args):
        with (
            redirect_stdout(StringIO()) as output,
            redirect_stderr(StringIO()) as error,
        ):
            try:
                main(list(map(str, args)))
            except SystemExit as exc:
                if exc.code:
                    self.fail(error.getvalue()[-1300:])
        return output.getvalue().strip()

    def call(self, *args):
        return json.loads(self.cmd(*args))

    def post(self, endpoint, **params):
        res = self.web.post("/api/" + endpoint, json=params)
        self.assertEqual(200, res.status_code, res.text[:280])
        return res.json()

    def test_processor_cache_isolation(self):
        from puzuo.data.splits import prepare_model

        self.train.write_text((self.train.read_text().splitlines()[0] + "\n") * 2)

        def prepare(*processors, head="linear"):
            model = load_model(
                self.path,
                changes={"data": {"processors": list(processors)}, "head": head},
            )
            return prepare_model(model, self.weights).splits["train"]

        original = prepare()
        unique = prepare("deduplicate")
        self.assertNotEqual(original, unique)
        self.assertEqual(
            len(original.read_text().splitlines()) - 1,
            2 * (len(unique.read_text().splitlines()) - 1),
        )
        self.assertEqual(prepare("deduplicate", head="mlp"), unique)
        self.assertNotEqual(
            prepare("deduplicate", "normalize"), prepare("normalize", "deduplicate")
        )
        self.assertNotEqual(
            prepare("normalize"), prepare({"name": "normalize", "form": "NFKC"})
        )
        self.cmd("components", "new", "processor", "clean")
        path = Path("components/processors/clean.py")
        before = prepare("clean")
        path.write_text(path.read_text() + "\n# new implementation\n")
        self.assertNotEqual(before, prepare("clean"))

    def test_effective_optimizer_parameters(self):
        from types import SimpleNamespace
        from torch.nn import Linear
        from puzuo.training.resources import training_optimizer

        report = self.call(
            "check",
            self.path,
            "--device",
            "cpu",
            "--json",
            "--set",
            "tuner={name: full, lr: 0.003}",
        )
        training = report["resolved"]["training"]
        optimizer, _ = training_optimizer(
            SimpleNamespace(backbone=Linear(1, 1), head=Linear(1, 1)), training
        )
        self.assertEqual(optimizer.param_groups[0]["lr"], 0.003)
        for changes in [
            {"tuner": {"name": "full", "rank": 9}},
            {"tuner": {"name": "frozen", "lr": 0.01}},
            {"tuner": {"name": "lora", "rank": 4}, "training": {"lora_rank": 8}},
            {
                "tuner": {"name": "full", "lr": 0.01},
                "optimizer": {"name": "sgd", "lr": 0.1},
            },
            {"tuner": "frozen", "training": {"trainable": "backbone"}},
            {"scheduler": "constant", "training": {"cosine_warmup_ratio": 0.5}},
        ]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                load_model(self.path, changes=changes)

    def test_attention_paths_are_checked(self):
        from puzuo.recipe.assembly import compile_recipe
        from puzuo.core.attention import BackboneBatch
        from puzuo.core.catalog import using_components
        from puzuo.training.prefix import pack_inputs
        import torch

        self.cmd("components", "new", "attention", "probe")

        def plan(**training):
            exp = load_model(
                self.path, changes={"attention": "probe", "training": training}
            ).experiment
            return compile_recipe(exp, self.weights)

        self.assertFalse(plan(shared_prefix_training=True).ok)
        self.assertFalse(plan(attention_backend="flash_attention_2").ok)
        automatic = plan(optimize_for="speed")
        self.assertTrue(automatic.ok)
        self.assertFalse(automatic.resolved["training"]["shared_prefix_training"])
        rows = [
            dict(material_id=0, prefix_length=2, input_ids=[1, 2, n]) for n in (3, 4)
        ]
        packed = pack_inputs(rows, 0, "causal", max_tokens=8)
        ids = torch.tensor([r["input_ids"] for r in rows])
        batch = BackboneBatch(
            ids,
            ids > 0,
            torch.tensor([3, 3]),
            torch.tensor([2, 2]),
            torch.device("cpu"),
            "causal",
            packed,
        )
        with (
            using_components(automatic.assembly.component_code),
            self.assertRaisesRegex(ValueError, "packed"),
        ):
            _ = batch.forward_args

    def test_custom_pointwise_task(self):
        import yaml

        tasks = Path("components/tasks")
        tasks.mkdir(parents=True)
        (tasks / "ranked.py").write_text(
            "from puzuo.plugins import CategoricalTask\n"
            "class Ranked(CategoricalTask):\n"
            "    interface_version = 1\n"
            "    pointwise = candidate_scoring = consistency = True\n"
            "COMPONENTS = {'ranked': Ranked}\n"
        )
        labels = Path("components/labels")
        labels.mkdir()
        (labels / "custom.json").write_text(
            json.dumps({"name": "custom", "labels": {"ranked": ["A", "B", "C"]}})
        )
        sample = json.loads(self.train.read_text().splitlines()[0])
        key = "next_action"
        sample["questions"] = {key: {**sample["questions"][key], "type": "ranked"}}
        sample["targets"] = {key: sample["targets"][key]}
        self.train.write_text(json.dumps(sample) + "\n")
        recipe = yaml.safe_load(self.path.read_text())
        del recipe["data"]["validation"]
        recipe["data"]["choice_strategy"] = "pointwise"
        recipe.update(
            types=["ranked"],
            labels="custom",
            deployment={"choice_strategy": "pointwise"},
        )
        self.path.write_text(yaml.safe_dump(recipe))
        self.cmd("check", self.path, "--device", "cpu")
        run = Path(self.cmd("train", self.path, "--device", "cpu", "--max-steps", 1))
        self.cmd("export", run, "--device", "cpu")
        model = DecisionModel(run / "export", device="cpu")
        del sample["targets"]
        answer = model.predict(sample)["answers"][key]
        self.assertEqual("ranked", answer["type"])
        self.assertEqual(
            set(answer["probabilities"]), set(sample["questions"][key]["criteria"])
        )

    def test_external_exporter_roundtrip_and_rollback(self):
        import yaml
        from shutil import copyfile
        from puzuo.dashboard.jobs import export_args
        from puzuo.dashboard.workspace import Workspace

        exporters = self.root / "components/exporters"
        exporters.mkdir(parents=True)
        copyfile(
            SOURCE / "examples/exporter/components/exporters/traced.py",
            exporters / "traced.py",
        )
        recipe = yaml.safe_load(self.path.read_text())
        recipe["export"] = {"format": {"name": "traced", "freeze": False}}
        self.path.write_text(yaml.safe_dump(recipe))
        run = Path(self.cmd("train", self.path, "--device", "cpu", "--max-steps", 1))
        workspace = Workspace(self.root)
        value = str(run.relative_to(self.root))
        details = workspace.details(value)
        plugin = next(r for r in details["exporters"] if r["name"] == "traced")
        self.assertIsNone(plugin["reason"])
        self.assertFalse(plugin["options"]["freeze"])
        payload = dict(
            path=value,
            format="traced",
            format_options={"freeze": True},
            verify=True,
            bundle=True,
        )
        args = export_args(workspace, payload, self.root, value)
        self.cmd(*args[1:], "--device", "cpu")
        directory = run / "export-traced"
        self.assertTrue((directory / "traced/classifier.pt").is_file())
        report = json.loads((directory / "reports/verification.json").read_text())
        self.assertEqual(report["export"]["engine"], "traced")
        self.assertTrue(report["passed"])
        self.assertIn(
            "traced/classifier.pt",
            json.loads((directory / "manifest.json").read_text()),
        )
        self.assertEqual(
            json.loads((directory / "model_card.json").read_text())["format"], "traced"
        )
        self.cmd("export", run, "--format", "merged", "--device", "cpu")
        self.assertFalse((run / "export/traced").exists())
        with self.assertRaisesRegex(ValueError, "freeze"):
            export_args(
                workspace, dict(payload, format_options={"freeze": 1}), self.root, value
            )
        with self.assertRaisesRegex(ValueError, "invalid component name"):
            export_args(workspace, dict(payload, format="../outside"), self.root, value)
        broken = exporters / "broken.py"
        broken.write_text("""class Broken:
    interface_version=1
    export_kind='portable'
    def convert(self, context, options):
        (context.output/'weights').write_text('broken')
    def load_logits(self, folder, options):
        import torch
        return lambda **kw: torch.full((1,1),float('nan'))
COMPONENTS={'broken':Broken}
""")
        with self.assertRaisesRegex(AssertionError, "finite floating logits"):
            self.cmd("export", run, "--format", "broken", "--verify", "--device", "cpu")
        self.assertFalse((run / "export-broken").exists())
        self.assertFalse((run / "provenance/export-broken.json").exists())
        self.assertFalse(list(run.glob(".delivery-*")))
        broken.write_text(
            broken.read_text().replace("def load_logits", "def unsupported")
        )
        with self.assertRaisesRegex(AssertionError, "requires load_logits"):
            self.cmd("export", run, "--format", "broken", "--verify", "--device", "cpu")
        self.assertFalse((run / "export-broken").exists())

    def test_delivery_plugins(self):
        run = Path(
            self.cmd(
                "train",
                self.path,
                "--set",
                "export={runtime: serial, quantization: bf16, format: {name: sharded, max_shard_bytes: 2048}}",
                "--device",
                "cpu",
                "--max-steps",
                1,
            )
        )
        self.cmd("export", run, "--device", "cpu")
        output = run / "export"
        cfg = json.loads((output / "decision_config.json").read_bytes())
        self.assertEqual(cfg["backbone"]["quantization"], "bf16")
        self.assertIn("quantizers/bf16", cfg["implementations"])
        self.assertIn("runtimes/serial", cfg["implementations"])
        self.assertTrue((output / "model.safetensors.index.json").exists())
        model = DecisionModel(output, device="cpu")
        with patch.object(model, "_batch", side_effect=AssertionError):
            self.assertEqual(
                model.predict_batch([self.sample] * 2), [model.predict(self.sample)] * 2
            )
        with self.assertRaisesRegex(ValueError, "invalid component name"):
            from puzuo.core.quantization import export_folder

            export_folder("../untrusted")

    def test_execution_plan(self):
        from puzuo.api import plan
        from puzuo.core.kinds import SLOTS

        self.cmd("components", "new", "metric", "mass")
        with self.path.open("a") as recipe:
            recipe.write("\nsources: {metrics/f1: bundled}\n")
        change = "metrics=[mass, f1]"
        info = self.call("plan", self.path, "--set", change, "--json")["execution"]
        self.assertEqual(
            info, plan(self.path, settings=overrides([change]))["execution"]
        )
        self.assertEqual(
            info,
            self.call(
                "check", self.path, "--set", change, "--scope", "recipe", "--json"
            )["execution"],
        )
        self.assertEqual(
            info,
            self.call("analyze", self.path, "--set", change, "--json")["execution"],
        )
        self.assertIn("Fingerprint", self.cmd("plan", self.path))
        rows = [p for p in info["parts"] if p["field"] == "metrics"]
        self.assertEqual([p["source"] for p in rows], ["project", "bundled"])
        self.assertEqual([p["order"] for p in rows], [0, 1])
        self.assertNotEqual(
            info["fingerprint"], plan(self.path)["execution"]["fingerprint"]
        )
        self.assertFalse(Path("outputs").exists())
        schema = self.call("config", "schema")
        self.assertEqual(schema["x-slots"], self.web.get("/api/slots").json())
        for slot in SLOTS:
            node = schema
            for key in slot.field.split("."):
                if node.get("type") == "array":
                    node = node["items"]
                node = node["properties"][key]
        self.train.unlink()
        self.assertTrue(plan(self.path)["ok"])
        self.assertFalse(
            plan(self.path, settings={"optimizer": {"name": "adamw", "lr": True}})["ok"]
        )

    def test_sweep_source_and_inherited_objectives(self):
        from puzuo.sweeps.planning import configure, relocate, validate_experiment
        from puzuo.recipe.pipeline import read_recipe

        child = self.path.with_name("child.yaml")
        child.write_text("extends: model.yaml\nlosses: [nll, focal]\n")
        base = read_recipe(child, changes={"loss": ["nll"]})
        self.assertEqual(base["loss"], ["nll"])
        axes = {"backend": ["sdpa"], "packing": ["padded"], "losses": [["focal"]]}
        validate_experiment({"base": str(child), "combinations": axes})
        base["data"]["train"] = {"path": "data/example/train.jsonl", "source": "jsonl"}
        trial = configure(base, {k: v[0] for k, v in axes.items()})
        self.assertEqual(trial["loss"], ["focal"])
        moved = relocate(trial, self.root, self.root / "trials")
        self.assertEqual(moved["data"]["train"]["path"], "../data/example/train.jsonl")
        with self.assertRaisesRegex(ValueError, "same data files"):
            validate_experiment(
                {"base": str(child), "combinations": {"data.train.path": ["x"]}}
            )

    def test_contract_reference_and_cache_doctor(self):
        from puzuo.cli.config import doctor
        from puzuo.data.splits import prepare_model
        from puzuo.core.registry import dependency_versions, check_version
        from jsonschema import Draft202012Validator

        schema = self.call("config", "schema")
        Draft202012Validator.check_schema(schema)
        validator = Draft202012Validator(schema)
        for section, option in (("export", "verify"), ("training", "export_verify")):
            for value, valid_limit in (
                (0, True),
                (2.5, True),
                (-1, False),
                (True, False),
            ):
                with self.subTest(section=section, value=value):
                    settings = {section: {option: {"max_prediction_drift": value}}}
                    self.assertEqual(validator.is_valid(settings), valid_limit)
        valid = {
            "backbone": {"path": str(self.weights)},
            "loss": ["nll", {"name": "focal", "weight": 0.5}],
        }
        validator.validate(valid)
        validator.validate(
            {**valid, "head": {"name": "linear", "initialization": "token"}}
        )
        self.assertFalse(
            validator.is_valid({**valid, "head": {"name": "mlp", "dropout": 1}})
        )
        self.assertFalse(
            validator.is_valid({**valid, "loss": {"name": "focal", "gamma": -1}})
        )
        self.assertFalse(
            validator.is_valid({**valid, "tuner": {"name": "full", "rank": 2}})
        )
        self.assertIn("torch>=2", dependency_versions(["torch>=2"]))
        with self.assertRaisesRegex(ValueError, "incompatible"):
            dependency_versions(["torch<1"])
        with self.assertRaisesRegex(ValueError, "requires puzuo"):
            check_version(">=100", "probe")
        for lang in ("zh", "en"):
            self.assertEqual(
                self.cmd("components", "docs", "--bundled", "--lang", lang),
                (SOURCE / "docs" / lang / "catalog.md").read_text().strip(),
            )
        self.assertEqual(self.call("components", "packs", "--json"), {})
        prepared = prepare_model(load_model(self.path), self.weights)
        info = self.call("doctor", "--verify-cache", "--json")
        self.assertTrue(info["cache_integrity"]["ok"], info["cache_integrity"])
        self.assertIn("outputs", info["paths"])
        file = prepared.splits["train"].parent / "preparation.json"
        file.write_text("{}")
        self.assertFalse(doctor(verify_cache=True)["cache_integrity"]["ok"])
        self.assertEqual(file.read_text(), "{}")

    def test_config_and_discovery(self):
        from puzuo.plugins import Registry
        from puzuo.core.registry import parameters, dependency_versions
        from puzuo.cli.conformance import starter, verify
        from puzuo.cli.components import STARTERS

        for kind, group in STARTERS.items():
            if group not in ("templates", "labels", "heads"):
                compile(starter(group, "test", "TestPlugin"), group, "exec")
        self.assertEqual(len(Registry().roots), 1)
        self.assertIn("torch", dependency_versions(["torch"]))
        with self.assertRaisesRegex(ValueError, "missing dependency"):
            dependency_versions(["nonexistent_puzuo_dependency"])
        with self.assertRaises(ValueError):
            parameters({"x": {"type": "number", "required": True}}, {}, "test")
        with self.assertRaises(ValueError):
            parameters({"x": {"type": "number", "minimum": 1}}, {"x": 0}, "test")
        with self.assertRaises(ValueError):
            parameters({"x": {"type": "integer"}}, {"x": False}, "test")
        with self.assertRaises(ValueError):
            overrides(["bad.key"])
        verify({"a": [0.3]}, {"a": [0.3000001]})
        with self.assertRaises(ValueError):
            verify(1, 2)
        self.cmd("components", "new", "metric", "mass")
        self.assertEqual(
            self.call("components", "test", "metric", "mass", "--json")["contract"],
            "passed",
        )
        self.assertIn("focal", self.cmd("components", "show", "losses/focal"))
        target = Path("recipes/special.yaml")
        target.write_text("""extends: example/model.yaml
tuner: {name: lora, rank: 4, alpha: 8}
head: {name: mlp, hidden_size: 16}
optimizer: {name: sgd, lr: 0.001, momentum: 0.2}
metrics: [mass, f1]
scheduler: {name: linear, warmup_ratio: 0.1}
training:
  best_model: {metric: mass}
""")
        resolved = self.call(
            "config", "resolve", target, "--set", "training.epochs=3", "--json"
        )
        self.assertEqual(resolved["training"]["epochs"], 3)
        self.assertEqual(resolved["training"]["best_model"]["mode"], "max")
        self.assertEqual(Path(resolved["data"]["train"]), self.train.resolve())
        self.assertEqual(resolved["training"]["lora_rank"], 4)
        self.assertIn("metrics/mass", self.call("config", "schema")["x-components"])
        self.assertIn("momentum", self.cmd("config", "diff", target, self.path))
        self.assertIn("packages", self.call("doctor", "--json"))
        self.assertIn("python", self.web.get("/api/diagnostics").json())
        target.write_text("extends: special.yaml")
        with self.assertRaisesRegex(ValueError, "cyclic"):
            load_model(target)

    def test_source_formats_and_snapshots(self):
        from puzuo.api import check, analyze, preview_record
        from puzuo.data.tools import inspect
        from puzuo.data.splits import prepare_model
        from puzuo.recipe.configuration import definition

        raw = definition(self.path)
        seen = []
        for ext in ("csv", "json", "parquet"):
            if ext == "parquet":
                try:
                    import pyarrow
                except ImportError:
                    continue
                self.assertTrue(pyarrow.__version__)
            dest = Path("data/example/train." + ext)
            transform("convert", self.train, dest)
            raw["data"]["train"] = {"path": "../../" + str(dest), "source": ext}
            self.path.write_text(json.dumps(raw))
            self.assertTrue(check(self.path, scope="train")["ok"])
            self.assertEqual(analyze(self.path)["tokens"]["views"], 9)
            self.assertEqual(inspect(self.path)["splits"]["train"]["records"], 3)
            self.assertEqual(
                preview_record(self.path, line=2 if ext == "csv" else 1)["record"],
                next(records(self.train))[1],
            )
            model = load_model(self.path)
            seen.append(prepare_model(model, self.weights).splits["train"])
        self.assertEqual(len(seen), len(set(seen)))
        self.cmd("components", "new", "source", "stream")
        raw["data"]["train"] = {
            "path": "../../data/example/train.jsonl",
            "source": "stream",
        }
        self.path.write_text(json.dumps(raw))
        derived = Path("recipes/source.yaml")
        derived.write_text(
            "extends: example/model.yaml\ntraining: {gradient_accumulation: 1}"
        )
        run = Path(
            self.cmd(
                "train", derived, "--device", "cpu", "--max-steps", 1, "--save-steps", 1
            )
        )
        Path("components/sources/stream.py").unlink()
        self.cmd("cache", "prune", "--older-than", 0)
        self.cmd("train", "--resume", run, "--max-steps", 2, "--device", "cpu")

    def test_transforms_and_preview(self):
        rows = [r for _, r in records(self.train)]
        for suffix in ("json", "csv", "parquet"):
            if suffix == "parquet":
                try:
                    import pyarrow
                except ImportError:
                    continue
                self.assertTrue(pyarrow.__version__)
            path = Path("data/copy." + suffix)
            self.assertEqual(
                self.call("data", "convert", self.train, "--output", path)["records"], 3
            )
            self.assertEqual([row for _, row in records(path)], rows)
            self.assertEqual(
                self.call("data", "inspect", path)["splits"]["train"]["questions"], 9
            )
        save("data/repeated.jsonl", rows + rows)
        self.assertEqual(
            self.call(
                "data", "deduplicate", "data/repeated.jsonl", "--output", "clean.jsonl"
            )["removed"],
            3,
        )
        self.assertEqual(
            self.call("data", "split", self.train, "--output", "data/fold")[
                "validation"
            ],
            1,
        )
        a, b = grouped_split(rows * 2, 0.3, 7)
        self.assertEqual((a, b), grouped_split(rows * 2, 0.3, 7))
        self.assertFalse({x["state"] for x in a} & {x["state"] for x in b})
        with self.assertRaises(ValueError):
            grouped_split(rows[:1], 0.1, 7)
        with self.assertRaises(FileExistsError):
            transform("split", self.train, "data/fold")
        self.assertIn("coverage", self.call("data", "validate", self.path))
        self.assertEqual(
            self.call("data", "browse", self.train, "--task", "score", "--limit", "1")[
                "total"
            ],
            3,
        )
        self.assertEqual(browse(self.train, task="invalid")["total"], 0)
        self.assertEqual(browse(self.train, search="xx-none")["total"], 0)
        self.assertEqual(self.call("data", "preview", self.path)["record"], rows[0])
        self.assertEqual(
            self.web.get("/api/dataset", params={"path": str(self.train)}).json()[
                "total"
            ],
            3,
        )
        self.assertIn(
            "rendered", self.post("data", action="preview", path=str(self.path))
        )
        self.assertIn(
            "coverage", self.post("data", action="validate", path=str(self.path))
        )
        self.assertIn(
            "splits", self.post("data", action="inspect", path=str(self.train))
        )
        self.assertIn(
            "records",
            self.post(
                "data", action="convert", path=str(self.train), output="data/out.csv"
            ),
        )
        self.assertEqual(
            self.web.get("/api/dataset?path=../secret.json").status_code, 400
        )

    def test_weighted_objectives_and_custom_tuner(self):
        from puzuo.api import plan
        import torch
        from puzuo.training.losses import weighted_objective, objectives, decision_nll
        from puzuo.core.catalog import using_components
        from safetensors.torch import load_file

        self.cmd("components", "new", "tuner", "small")
        terms = [
            {"name": "nll", "weight": 0.25},
            {"name": "focal", "weight": 0.75, "gamma": 1},
        ]
        cfg = {"losses": terms, "tuner": "small"}
        parsed = load_model(self.path, changes=cfg)
        with using_components(parsed.experiment.component_code):
            z = torch.tensor([[0.0, 0.0]], requires_grad=True)
            counts = torch.tensor([2])
            y = torch.tensor([[True, False]])
            base = decision_nll(z, counts, y)
            loss, _ = weighted_objective(
                objectives(), None, None, base, z, counts, y, None
            )
            torch.testing.assert_close(loss, base.sum() * 0.625)
            loss.backward()
            self.assertTrue(torch.isfinite(z.grad).all())
        for invalid in (
            [],
            ["ordinal"],
            ["nll", "nll"],
            [{"name": "nll", "weight": 0}],
        ):
            self.assertFalse(plan(self.path, settings={"loss": invalid})["ok"])
        self.assertFalse(
            plan(self.path, settings={**cfg, "training": {"parallelism": "fsdp"}})["ok"]
        )
        self.assertFalse(
            plan(self.path, settings={"loss": ["nll", "consistency"]})["ok"]
        )
        terms.extend(
            [{"name": "ordinal", "weight": 0.2}, {"name": "consistency", "weight": 0.1}]
        )
        run = Path(
            self.cmd(
                "train",
                self.path,
                "--set",
                "losses=" + json.dumps(terms),
                "--set",
                "data.choice_pair_fraction=1",
                "--set",
                "tuner=small",
                "--set",
                "training.gradient_accumulation=1",
                "--set",
                "training.batch_size=5",
                "--max-steps",
                1,
                "--save-steps",
                1,
                "--device",
                "cpu",
            )
        )
        updates = load_file(run / "checkpoints/step-00000001/updates.safetensors")
        self.assertTrue(updates)
        self.assertTrue(all("norm" in k for k in updates))
        Path("components/tuners/small.py").unlink()
        self.cmd("train", "--resume", run, "--max-steps", 2, "--device", "cpu")
        self.cmd("export", run, "--device", "cpu")
        self.assertTrue(
            DecisionModel(run / "export", device="cpu").predict(self.sample)["answers"]
        )

    def test_analysis_and_tuning(self):
        from puzuo.profiling import profile, tune, advice
        from puzuo.runs.health import diagnose, retry_settings, monitor
        from types import SimpleNamespace

        report = self.call("analyze", self.path, "--json")
        self.assertGreater(report["architecture"]["trainable"], 0)
        from puzuo.analysis import analyze

        with self.assertRaisesRegex(ValueError, "tflops"):
            analyze(self.path, tflops=0)
        self.assertEqual(report["tokens"]["views"], 9)
        custom = analyze(self.path, settings={"tuner": "norm", "optimizer": "sgd"})
        self.assertEqual(custom["memory_bytes"]["optimizer"], 0)
        self.assertEqual(
            custom["memory_bytes"]["weights"], 4 * custom["architecture"]["parameters"]
        )
        self.assertIn("LoRA", self.cmd("analyze", self.path))
        self.assertEqual(
            self.call("analyze", self.path, "--set", "tuner=frozen", "--json")[
                "architecture"
            ]["injections"],
            [],
        )
        with self.assertRaises(ValueError):
            profile(self.path, steps=0)
        with self.assertRaises(ValueError):
            tune(self.path, trials=0)
        measured = profile(self.path, steps=1, device="cpu")
        self.assertGreater(measured["seconds"]["forward"], 0)
        self.assertFalse(Path("outputs").exists())
        other = {
            **measured,
            "memory_fraction": 0.99,
            "seconds": dict(data=3, synchronization=3, optimizer=4),
        }
        self.assertGreaterEqual(len(list(advice(other))), 4)
        with patch(
            "puzuo.profiling.profile", side_effect=[ValueError("OOM"), other, measured]
        ):
            result = tune(self.path, trials=3)
            self.assertEqual(result["best"], measured)
        with patch("puzuo.cli.performance.profile", return_value=measured):
            self.assertIn(
                "Throughput",
                self.cmd("profile", self.path, "--set", "training.workers=0"),
            )
        with patch("puzuo.cli.performance.tune", return_value=result):
            self.assertIn("Recommended", self.cmd("tune", self.path))
        self.assertIn(
            "training.batch_size=2",
            retry_settings(
                {"oom_retries": 1, "batch_size": 4, "gradient_accumulation": 1}, 1
            ),
        )
        self.assertEqual(diagnose(RuntimeError("CUDA out of memory"))["code"], "oom")
        self.assertTrue(
            list(monitor(SimpleNamespace(losses=[0.2] * 8, current_step=2), 3))
        )

    def run_model(self):
        run = Path(
            self.cmd(
                "train",
                self.path,
                "--set",
                "training.batch_size=2",
                "--set",
                "training.gradient_accumulation=1",
                "--set",
                "loss={name: focal, gamma: 1.5}",
                "--set",
                "metrics=[accuracy, f1]",
                "--set",
                "training.best_model={metric: f1}",
                "--set",
                "training.eval_steps=1",
                "--set",
                "training.save_total_limit=3",
                "--set",
                "data.processors=[normalize,deduplicate]",
                "--set",
                "training.workers=0",
                "--save-steps",
                "1",
                "--max-steps",
                "2",
                "--device",
                "cpu",
            )
        )
        self.cmd("export", run, "--device", "cpu")
        return run

    def test_storage_and_integrity(self):
        run = self.run_model()
        self.assertTrue(self.call("runs", "verify", run)["runs"][0]["checkpoints"])
        self.assertGreater(self.call("runs", "size", "outputs")["bytes"], 0)
        self.assertTrue(self.call("runs", "pin", run, "--apply")["runs"][0]["pinned"])
        self.assertTrue(maintain("delete", run, apply=True)["runs"][0]["skipped"])
        self.post("storage", action="unpin", path=str(run), apply=True)
        self.cmd("runs", "rename", run, "renamed", "--apply")
        self.assertEqual(self.call("runs", "show", run, "--json")["name"], "renamed")
        self.assertEqual(maintain("clean", "outputs", failed=True)["runs"], [])
        with self.assertRaises(ValueError):
            maintain("clean", "outputs")
        self.cmd("runs", "archive", run, "--output", "bundle.zip", "--apply")
        self.cmd("runs", "restore", "bundle.zip", "--output", "copy", "--apply")
        self.assertTrue(maintain("verify", "copy"))
        for mode in ("best", "reports", "optimizer", "run"):
            preview = maintain("delete", run, mode=mode)
            self.assertTrue(preview["runs"][0]["impact"])
            action = maintain("delete", run, mode=mode, apply=True)["runs"][0]
            if mode == "optimizer":
                self.assertFalse(self.call("runs", "show", run, "--json")["resumable"])
                self.assertTrue(maintain("verify", run))
            self.assertTrue(self.web.get("/api/storage").json()["trash"])
            maintain("restore", action["trash"], apply=True)
            self.assertTrue(run.exists())
        state = next(run.glob("checkpoints/*/training_state.pt"))
        state.write_bytes(b"invalid")
        with self.assertRaisesRegex(ValueError, "checksum"):
            maintain("verify", run)
        receipt = maintain("delete", "copy", apply=True)["runs"][0]["trash"]
        maintain("purge", receipt, apply=True)
        self.assertFalse(Path(receipt).exists())

    def test_evaluation_registry_and_http(self):
        run = self.run_model()
        report = run / "reports/eval.json"
        predictions = report.with_suffix(".jsonl")
        result = self.call(
            "evaluate",
            run,
            "--device",
            "cpu",
            "--output",
            report,
            "--predictions",
            predictions,
            "--html",
            report.with_suffix(".html"),
        )
        self.assertIn("ece", result["metrics"]["noul"])
        self.assertIn("Decision quality", report.with_suffix(".html").read_text())
        self.assertEqual(
            self.call(
                "errors",
                predictions,
                "--mode",
                "all",
                "--data",
                "data/example/validation.jsonl",
                "--output",
                "errors.jsonl",
            )["count"],
            1,
        )
        self.assertEqual(
            list(filter_predictions([predictions, predictions], mode="disagreement")),
            [],
        )
        self.assertEqual(len(list(filter_predictions([predictions], mode="all"))), 3)
        with self.assertRaises(ValueError):
            list(filter_predictions([predictions], mode="disagreement"))
        self.assertIn("reports", self.web.get("/api/evaluations").json())
        page = self.web.get(
            "/api/errors",
            params={
                "path": str(predictions),
                "mode": "all",
                "paged": True,
                "offset": 1,
            },
        ).json()
        self.assertEqual(len(page["items"]), 2)
        self.assertFalse(page["more"])
        with self.assertRaisesRegex(ValueError, "confidence"):
            list(filter_predictions([predictions], minimum=0.8, maximum=0.4))
        self.assertIn(
            "metrics",
            self.web.get("/api/evaluation", params={"path": str(report)}).json(),
        )
        self.assertIn(
            "<html",
            self.web.get(
                "/api/evaluation", params={"path": str(report), "download": "true"}
            ).text,
        )
        self.assertEqual(
            len(
                self.web.get(
                    "/api/errors", params={"path": str(predictions), "mode": "all"}
                ).json()
            ),
            3,
        )
        self.assertEqual(
            self.call("models", "register", run / "export", "--report", report)["key"],
            "review/v1",
        )
        self.assertEqual(
            self.post("models", action="register", path=str(run / "export"))["key"],
            "review/v2",
        )
        from puzuo.models import register

        bad = report.with_name("mismatch.json")
        bad.write_text(json.dumps({**result, "artifact_id": "other"}))
        with self.assertRaisesRegex(ValueError, "exact checkpoint"):
            register(run / "export", report=bad)
        self.assertEqual(self.call("models", "show", "review")["version"], 2)
        self.assertEqual(len(self.call("models", "list")), 2)
        self.assertEqual(len(self.web.get("/api/models").json()), 2)
        self.assertFalse(self.call("models", "delete", "review/v2")["applied"])
        self.assertTrue(
            self.post("models", action="delete", key="review/v2", apply=True)["applied"]
        )
        model = DecisionModel("models/review/v1/export", device="cpu")
        from jsonschema import Draft202012Validator
        from importlib.resources import files

        schema = json.loads(
            files("puzuo.schemas").joinpath("decision.schema.json").read_bytes()
        )
        Draft202012Validator(schema).validate(
            json.loads((run / "export/decision_config.json").read_bytes())
        )
        expected = model.predict(self.sample)
        with TestClient(
            serve(model, concurrency=2, batch_size=2, token="key")
        ) as client:
            self.assertEqual(client.get("/health").status_code, 401)
            client.headers["authorization"] = "Bearer key"
            self.assertEqual(client.get("/health").json()["status"], "ready")
            self.assertEqual(
                client.post("/predict", json=self.sample).json()["usage"],
                expected["usage"],
            )
            items = client.post("/batch", json=[self.sample, self.sample]).json()
            self.assertEqual(len(items), 2)
            from puzuo.cli.conformance import verify

            verify(items[1], expected)
            self.assertEqual(
                client.post("/batch", json=[self.sample] * 3).status_code, 429
            )
            self.assertEqual(client.post("/batch", json=[]).status_code, 422)
            self.assertEqual(
                client.post("/batch", json=[{}, self.sample]).status_code, 422
            )
            self.assertEqual(client.get("/metrics").json()["failed"], 1)
        self.assertEqual(ranking([(1.0, True), (0.1, False)])["pr_auc"], 1.0)
        self.assertEqual(ranking([(0.3, True), (0.3, False)])["roc_auc"], 0.5)
        self.assertEqual(
            classification([[0.5, 0.5]], [[True, True]], [2])["multiple_targets"], 1
        )
        metrics = classification(
            [[0.4, 0.6], [0.9, 0.1]], [[False, True], [True, False]], [2, 2]
        )
        self.assertEqual(metrics["f1"], 1)
        self.assertEqual(metrics["roc_auc"], 1)

    def test_every_starter_exposes_its_contract(self):
        from puzuo.cli.components import STARTERS, new_component
        from puzuo.cli.conformance import smoke
        from puzuo.formats import INTERFACE_VERSIONS
        from puzuo.sweeps.planning import configure

        self.assertEqual(set(STARTERS.values()), set(INTERFACE_VERSIONS))
        folder = Path("components")
        folder.mkdir()
        for kind, group in STARTERS.items():
            with self.subTest(kind=kind):
                _, name = new_component(folder, kind, "example-" + kind)
                self.assertEqual(smoke(group, name)["contract"], "passed")
        with self.assertRaisesRegex(ValueError, "model_types"):
            smoke("backbones", "example-backbone", self.weights)
        self.assertEqual(
            configure({"tuner": "lora"}, {"tuner.rank": 8})["tuner"],
            {"name": "lora", "rank": 8},
        )

    def test_custom_registry_and_starter(self):
        from puzuo.cli.conformance import smoke
        from puzuo.core.registry import Registry
        from puzuo.core.catalog import using_components
        from puzuo.core.backbones import backbone_adapter
        from types import SimpleNamespace

        root = Path("components")
        root.mkdir()
        self.cmd("components", "new", "backbone", "branch")
        source = root / "backbones/branch.py"
        source.write_text(source.read_text().replace('("branch",)', '("qwen3",)'))
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            load_model(self.path)
        exp = load_model(
            self.path, changes={"backbone": {"adapter": "branch"}}
        ).experiment
        with using_components(exp.component_code):
            self.assertEqual(backbone_adapter("qwen3").model_types, ("qwen3",))
        self.assertEqual(smoke("backbones", "branch")["contract"], "passed")
        dist = SimpleNamespace(
            locate_file=lambda p: self.root / p,
            metadata={"Name": "toy-pack", "Version": "1.0"},
        )
        p = self.root / "pack" / "losses"
        p.mkdir(parents=True)
        (p / "x.py").write_text(
            "class Test:\n    interface_version=1\n    def compute(self,*args): return args[0]\nCOMPONENTS={'x':Test}\n"
        )
        with patch(
            "puzuo.core.registry.entry_points",
            return_value=[SimpleNamespace(name="lab", dist=dist, value="pack")],
        ):
            registry = Registry()
            self.assertIn("lab", registry.roots)
            self.assertEqual(
                self.call("components", "packs", "--json")["lab"]["package"], "toy-pack"
            )
            with self.assertRaisesRegex(ValueError, "requires source lab"):
                Registry(sources={"losses/x": "lab==2.0"}).resolve("losses", "x")
            selected = load_model(
                self.path,
                changes={
                    "backbone": {"adapter": "qwen3"},
                    "loss": "x",
                    "sources": {"losses/x": "lab==1.0"},
                },
            )
            self.assertEqual(selected.origins["losses/x"], "lab==1.0")
            with self.assertRaises(ValueError):
                registry.resolve("losses", "x")
            self.assertEqual(
                Registry(sources={"losses/x": "lab"}).resolve("losses", "x")[0], "lab"
            )
