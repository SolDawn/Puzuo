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
        for folder in ("starters", "schemas"):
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
                        "question-mean",
                        "question-last",
                        "question-anchor",
                        "candidate-last",
                    ),
                    "core",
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
                    and "source" not in row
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
