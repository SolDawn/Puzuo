"""Run against a wheel installed into the active environment, outside the checkout."""

from importlib.metadata import distribution
import json
import os
from pathlib import Path
import re
import subprocess
import sysconfig
from tempfile import TemporaryDirectory
import unittest

from packaging.requirements import Requirement


class InstalledWheelTests(unittest.TestCase):
    def test_package_description_works_outside_github(self):
        metadata = distribution("puzuo").metadata
        self.assertEqual(metadata["Description-Content-Type"], "text/markdown")
        self.assertIn("model assembly and training", metadata["Summary"].lower())
        description = metadata["Description"]
        self.assertIn("模型组装与训练框架", description)
        self.assertIn("puzuo init", description)
        links = re.findall(r'\]\(([^)]+)\)|(?:href|src)="([^"]+)"', description)
        self.assertTrue(links)
        for markdown, html in links:
            self.assertTrue((markdown or html).startswith("https://"), markdown or html)

    def test_default_install_includes_the_model_runtime(self):
        package = distribution("puzuo")
        self.assertEqual(
            package.metadata.get_all("Provides-Extra"),
            ["parquet", "lowbit", "deepspeed", "onnx", "dev"],
        )
        requirements = [Requirement(value) for value in package.requires]
        runtime = {
            req.name.lower()
            for req in requirements
            if req.marker is None or req.marker.evaluate({"extra": ""})
        }
        self.assertTrue(
            {
                "jinja2",
                "pyyaml",
                "torch",
                "torchao",
                "transformers",
                "accelerate",
                "peft",
                "safetensors",
            }
            <= runtime
        )

    def test_runtime_excludes_affected_dependency_versions(self):
        requirements = {
            req.name.lower(): req.specifier
            for req in map(Requirement, distribution("puzuo").requires)
        }
        self.assertNotIn("0.20.0", requirements["peft"])
        self.assertNotIn("2.12.1", requirements["torch"])
        self.assertNotIn("5.24.1", requirements["transformers"])
        for name in ("peft", "torch", "torchao", "transformers"):
            self.assertIn(distribution(name).version, requirements[name])

    def test_installed_components_starters_and_backbones(self):
        from puzuo.core.component_manifest import DEFAULT_COMPONENT_FILES

        package = distribution("puzuo")
        installed = Path(package.locate_file("puzuo")).resolve()
        source = Path(__file__).resolve().parents[2] / "puzuo"
        self.assertNotEqual(installed, source)
        for name in DEFAULT_COMPONENT_FILES:
            self.assertEqual(
                (installed / "components" / name).read_bytes(),
                (source.parent / "components" / name).read_bytes(),
            )
        self.assertEqual(
            {
                path.relative_to(installed / "components").as_posix()
                for path in (installed / "components").rglob("*")
                if path.is_file() and path.suffix in {".json", ".jinja", ".py"}
            },
            DEFAULT_COMPONENT_FILES,
        )
        for folder in ("starters", "schemas", "dashboard/static"):
            for path in (source / folder).rglob("*"):
                if path.is_file() and path.suffix in {
                    ".py",
                    ".jinja",
                    ".json",
                    ".js",
                    ".css",
                    ".html",
                    ".svg",
                }:
                    self.assertTrue(
                        (installed / path.relative_to(source)).is_file(),
                        path.relative_to(source),
                    )

        command = Path(sysconfig.get_path("scripts")) / (
            "puzuo.exe" if os.name == "nt" else "puzuo"
        )
        env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
        with TemporaryDirectory() as directory:

            def run(*args):
                return subprocess.run(
                    [command, *args],
                    cwd=directory,
                    env=env,
                    check=True,
                    text=True,
                    stdout=subprocess.PIPE,
                ).stdout

            help_text = run("--help")
            self.assertIn("模型组装与训练框架", help_text)
            self.assertIn("A Framework for Model Assembly and Training", help_text)
            defaults = {
                (row["group"], row["name"])
                for row in json.loads(run("components", "list", "--json"))
                if row["path"] is not None
            }
            self.assertTrue(
                {
                    ("heads", "linear"),
                    ("templates", "independent"),
                    ("templates", "joint"),
                    ("labels", "standard"),
                    ("fusions", "weighted-sum"),
                    ("blocks", "cross-attention"),
                    ("blocks", "mamba"),
                    ("blocks", "moe"),
                    ("projectors", "linear"),
                    ("distillers", "kl"),
                    ("samplers", "online-hard"),
                    ("types", "sequence"),
                }
                <= defaults,
                defaults,
            )
            self.assertEqual(
                {
                    row["name"]: row["source"]
                    for row in json.loads(
                        run("components", "list", "--kind", "readouts", "--json")
                    )
                },
                dict.fromkeys(
                    (
                        "weighted-mean",
                        "question-max",
                        "attention-pooling",
                        "question-mean",
                        "question-last",
                        "question-anchor",
                        "candidate-last",
                    ),
                    "bundled",
                ),
            )
            heads = {name for group, name in defaults if group == "heads"}
            self.assertTrue(
                {
                    "linear",
                    "candidate-linear",
                    "mlp",
                    "candidate-mlp",
                    "candidate-set",
                    "cosine",
                    "gated-mixture",
                    "ordinal",
                }
                <= heads
            )
            run("components", "new", "template", "custom-joint", "--layout", "joint")
            template = Path(directory, "components/templates/joint/custom-joint.jinja")
            self.assertIn("question.anchor", template.read_text(encoding="utf-8"))
            run("components", "new", "head", "custom-head")
            rows = json.loads(run("components", "list", "--json"))
            self.assertTrue(
                any(
                    row["group"] == "heads"
                    and row["name"] == "custom-head"
                    and row["path"]
                    == str(Path(directory, "components/heads/custom_head.py"))
                    and row["source"] == "project"
                    for row in rows
                )
            )
            backbones = {
                row["name"]
                for row in json.loads(
                    run("components", "list", "--kind", "backbones", "--json")
                )
            }
            self.assertTrue(
                {
                    "llama",
                    "qwen2",
                    "qwen3",
                    "qwen3_5_text",
                    "qwen2_moe",
                    "qwen3_next",
                    "qwen3_5_moe_text",
                    "roberta",
                    "xlm-roberta",
                    "token_table",
                }
                <= backbones,
                backbones,
            )


if __name__ == "__main__":
    unittest.main()
