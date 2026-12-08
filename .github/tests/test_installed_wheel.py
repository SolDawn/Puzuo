"""Run against a wheel installed into the active environment, outside the checkout."""

from importlib.metadata import distribution
import json
import os
from pathlib import Path
import subprocess
import sysconfig
from tempfile import TemporaryDirectory
import unittest

from packaging.requirements import Requirement


class InstalledWheelTests(unittest.TestCase):
    def test_default_install_includes_the_model_runtime(self):
        package = distribution("puzuo")
        self.assertEqual(package.metadata.get_all("Provides-Extra"), ["dev"])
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

    def test_installed_components_starters_and_backbones(self):
        package = distribution("puzuo")
        installed = Path(package.locate_file("puzuo")).resolve()
        source = Path(__file__).resolve().parents[2] / "puzuo"
        self.assertNotEqual(installed, source)
        for folder in ("components", "starters", "schemas"):
            for path in (source / folder).rglob("*"):
                if path.is_file() and path.suffix in {".py", ".jinja", ".json"}:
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

            builtins = {
                (row["group"], row["name"])
                for row in json.loads(run("components", "list", "--json"))
                if row["source"] == "builtin"
            }
            self.assertTrue(
                {
                    ("heads", "linear"),
                    ("readouts", "question-mean"),
                    ("templates", "independent"),
                    ("templates", "joint"),
                    ("readouts", "question-anchor"),
                    ("labels", "standard"),
                }
                <= builtins,
                builtins,
            )
            heads = {name for group, name in builtins if group == "heads"}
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
            self.assertIn(
                "question.set_score_anchor()", template.read_text(encoding="utf-8")
            )
            run("components", "new", "head", "custom-head")
            rows = json.loads(run("components", "list", "--json"))
            self.assertTrue(
                any(
                    row["group"] == "heads"
                    and row["name"] == "custom-head"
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
                {"llama", "qwen2", "qwen3", "qwen3_5_text"} <= backbones, backbones
            )


if __name__ == "__main__":
    unittest.main()
