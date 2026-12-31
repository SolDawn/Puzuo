"""Exercise local component wheels without installing anything into the test environment."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from puzuo.cli.packs import build_pack, install_pack, inspect_wheel


class PackTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def wheel(self, version=1, requirement="puzuo>=1", path="metrics/demo.py"):
        wheel = self.root / "example-1.0-py3-none-any.whl"
        with ZipFile(wheel, "w") as archive:
            archive.writestr(
                "example-1.0.dist-info/METADATA",
                f"Name: example\nVersion: 1.0\nRequires-Python: >=3.10\nRequires-Dist: {requirement}\n",
            )
            archive.writestr(
                "example-1.0.dist-info/entry_points.txt",
                "[puzuo.components]\nDemo = demo\n",
            )
            archive.writestr(
                f"demo/{path}",
                f"raise AssertionError('No imports')\nclass Score:\n    interface_version={version}\nCOMPONENTS={{'score':Score}}",
            )
        return wheel

    def test_static_inspection_and_install(self):
        wheel = self.wheel()
        report = inspect_wheel(wheel)
        self.assertEqual(report["sources"], {"metrics/score": "Demo==1.0"})
        with patch("puzuo.cli.packs.run") as run:
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                install_pack(wheel, "0" * 64)
            run.assert_not_called()
            self.assertTrue(install_pack(wheel, report["sha256"])["installed"])
            self.assertIn("--no-index", run.call_args.args)
            self.assertIn("--no-deps", run.call_args.args)

    def test_reject_incompatible_packs(self):
        for changes, error in [
            ({"version": 2}, "interface version"),
            ({"requirement": "puzuo>=900"}, "requires puzuo"),
            ({"path": "../escape.py"}, "inside the package"),
            ({"requirement": "torch>=999"}, "incompatible"),
            ({"path": "other/unknown.py"}, "No components"),
        ]:
            with (
                self.subTest(changes=changes),
                self.assertRaisesRegex(ValueError, error),
            ):
                inspect_wheel(self.wheel(**changes))

    def test_release_index(self):
        from puzuo.cli.index import load_index, select, BUNDLED

        wheel = self.wheel()
        item = dict(
            package="example",
            version="1.0",
            requires_puzuo=">=1",
            summary="Score a decision",
            sources={"Demo": ["metrics/score"]},
            wheel=wheel.name,
            sha256=inspect_wheel(wheel)["sha256"],
        )
        path = self.root / "index.json"

        def write(*items):
            path.write_text(json.dumps({"format": 1, "releases": items}))

        write(item)
        self.assertEqual(
            load_index(path, verify=True)[0]["pins"], {"metrics/score": "Demo==1.0"}
        )
        project = load_index(BUNDLED)[0]
        self.assertEqual(project["package"], "puzuo-example-metrics")
        for changes, reason in [
            (dict(sha256="0" * 64), "SHA-256"),
            (dict(wheel="../" + wheel.name), "relative"),
            (dict(version="1.1"), "differ"),
            (dict(sources={"Demo": ["metrics/fake"]}), "differ"),
            (dict(sources={"Demo": ["fake/score"]}), "unknown"),
        ]:
            with (
                self.subTest(changes=changes),
                self.assertRaisesRegex(ValueError, reason),
            ):
                write(dict(item, **changes))
                load_index(path, verify=True)
        write(item, dict(item, package="EXAMPLE", version="1.0.0"))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_index(path)
        write(item, dict(item, version="1.1", requires_puzuo=">=900"))
        releases = load_index(path)
        installed = {"Demo": dict(package="Example", version="0.9")}
        self.assertEqual(
            select(releases, "search", {}, query="SCORE")[0]["version"],
            "1.0",
        )
        self.assertEqual(
            len(select(releases, "info", {}, name="example")),
            2,
        )
        outdated = "outdated"
        self.assertEqual(select(releases, outdated, installed)[0]["version"], "1.0")
        installed["Demo"]["version"] = "1.0"
        self.assertFalse(select(releases, outdated, installed))

    def test_build_example(self):
        project = Path(__file__).resolve().parents[1] / "examples/component-pack"
        report = build_pack(project, self.root)
        self.assertEqual(report["sources"], {"metrics/accepted_mass": "lab==1.0.0"})
        self.assertEqual(inspect_wheel(Path(report["wheel"])), report)
