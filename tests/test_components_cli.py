"""Exercise project components updates and checkpoint-free validation."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from puzuo.cli import main
from puzuo.core import catalog
from puzuo.core.component_manifest import init_components
from puzuo.recipe.configuration import definition, file_sha256
from puzuo.recipe.model_directory import load_model


class ComponentCommandTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "pyproject.toml").touch()
        self.component_dir = self.root / "components"
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.root)

    def components_command(self, command, *args, expected=0):
        arguments = [
            "components",
            command,
            *map(str, args),
        ]
        with (
            redirect_stdout(StringIO()) as output,
            redirect_stderr(StringIO()) as errors,
        ):
            if expected:
                with self.assertRaises(SystemExit) as caught:
                    main(arguments)
                self.assertEqual(caught.exception.code, expected, errors.getvalue())
            else:
                main(arguments)
        return output.getvalue()

    def test_bundled_list_and_check_without_importing_torch(self):
        script = """import sys
sys.modules['torch'] = None
from puzuo.cli import main
main(['components', 'list'])
main(['components', 'show', 'candidate-last'])
main(['components', 'compatible', '--type', 'score', '--head', 'ordinal'])
main(['components', 'check'])
"""
        repo = Path(__file__).resolve().parents[1]
        subprocess.run(
            [sys.executable, "-c", script],
            check=True,
            capture_output=True,
            env={**os.environ, "PYTHONPATH": str(repo)},
        )

    def test_components_command_help(self):
        with (
            redirect_stdout(StringIO()) as output,
            self.assertRaises(SystemExit) as help_exit,
        ):
            main(["components", "--help"])
        self.assertEqual(help_exit.exception.code, 0)
        self.assertIn("usage: puzuo components", output.getvalue())

    def discover(self, *args, expected=0):
        return json.loads(self.components_command(*args, "--json", expected=expected))

    def test_discovery_explains_choices_without_editing(self):
        report = self.discover("show", "candidate-last")
        self.assertEqual(report["scope"], "static")
        choices = report["compatible"]
        self.assertEqual(
            choices["heads"],
            ["candidate-linear", "candidate-mlp", "candidate-set", "linear"],
        )
        self.assertEqual(
            set(choices["types"]), {"choice", "multilabel", "ranking", "pairwise"}
        )
        self.assertEqual(choices["templates"], ["independent"])
        self.assertEqual(choices["attention"], ["causal"])
        blocked = report["unavailable"]
        self.assertIn("one vector per question", blocked["heads"]["mlp"])
        self.assertIn("causal", blocked["attention"]["prefix"])
        for group, reasons in blocked.items():
            self.assertTrue(set(reasons).isdisjoint(choices[group]))
            self.assertTrue(all(reasons.values()))
        self.assertNotIn("bert", choices["backbones"])
        self.assertIn("fast tokenizer", " ".join(report["limitations"]))
        self.assertIn("last token", report["components"][0]["description"])
        self.assertEqual(report, self.discover("show", "readouts/candidate-last"))
        self.assertEqual(
            report, self.discover("show", "candidate-last", "--kind", "readouts")
        )
        failed = self.discover(
            "compatible", "--head", "mlp", "--readout", "candidate-last", expected=2
        )
        self.assertFalse(failed["ok"])
        self.assertIsNone(failed["example"])
        self.assertIn("readout.question_features", " ".join(failed["conflicts"]))
        self.assertNotIn("alternatives", failed)
        text = self.components_command(
            "compatible", "--head", "mlp", "--readout", "candidate-last", expected=2
        )
        self.assertNotIn("Change one selection", text)
        self.assertIn("one vector per question", " ".join(text.split()))
        self.assertFalse(self.component_dir.exists())

    def test_discovery_intersects_layout_tasks_and_attention(self):
        choices = self.discover("show", "ordinal")["compatible"]
        self.assertEqual(choices["types"], ["score"])
        self.assertNotIn("candidate-last", choices["readouts"])
        mixed = self.discover(
            "compatible", "--type", "score", "--type", "choice", "--layout", "joint"
        )
        self.assertEqual(mixed["compatible"]["readouts"], ["question-anchor"])
        self.assertNotIn("ordinal", mixed["compatible"]["heads"])
        self.assertEqual(mixed["example"]["types"], ["score", "choice"])
        shared = self.discover("compatible", "--shared-prefix", "--backbone", "qwen3_5")
        self.assertEqual(shared["compatible"]["attention"], ["blocks", "prefix"])
        self.assertEqual(
            shared["compatible"]["readouts"], ["question-last", "question-mean"]
        )
        self.assertTrue(shared["example"]["training"]["shared_prefix_training"])
        for args in [
            ["--head", "candidate-linear", "--backbone", "bert"],
            ["--head", "ordinal", "--type", "choice"],
            ["--layout", "joint", "--shared-prefix"],
            ["--attention", "bidirectional", "--template", "independent"],
        ]:
            with self.subTest(args=args):
                bad = self.discover("compatible", *args, expected=2)
                self.assertTrue(bad["conflicts"])
                self.assertFalse(any(bad["compatible"].values()))

    def test_discovery_reads_project_metadata_without_executing_python(self):
        self.components_command("init")
        (self.component_dir / "heads/local.py").write_text(
            'raise RuntimeError("do not import")\n'
            'class Local:\n    """Custom scoring rule."""\n    interface_version = 1\n'
            '    requires = {"task.score_only"}\n'
            "    def build(self): pass\n    def validate(self): pass\n"
            'COMPONENTS = {"local": Local, "dynamic": make_head(), "choice": Local}\n'
        )
        report = self.discover("show", "local")
        self.assertEqual(report["components"][0]["description"], "Custom scoring rule.")
        self.assertEqual(report["compatible"]["types"], ["score"])
        self.assertNotIn(
            "dynamic", self.discover("show", "score")["compatible"]["heads"]
        )
        self.assertIn(
            "Dynamic",
            self.discover("show", "heads/dynamic", expected=2)["conflicts"][0],
        )
        self.components_command("show", "choice", expected=2)
        self.assertTrue(self.discover("show", "heads/choice")["ok"])
        self.assertTrue(self.discover("show", "types/choice")["ok"])
        self.components_command("show", "missing", expected=2)
        self.components_command("compatible", expected=2)

    def test_loss_target_matching(self):
        for loss, kind in (("huber", "regression"), ("dice", "multilabel")):
            report = self.discover("show", "losses/" + loss)
            self.assertEqual(report["compatible"]["types"], [kind])
        bad = self.discover(
            "compatible", "--with", "losses/dice", "--type", "regression", expected=2
        )
        self.assertIn("task_losses.regression", str(bad["conflicts"]))
        report = self.discover("show", "losses/supervised-contrastive")
        self.assertNotIn("candidate-last", report["compatible"]["readouts"])
        self.assertEqual(report["example"]["loss"], ["nll", "supervised-contrastive"])

    def test_pipeline_requirements_filter_static_matches(self):
        self.components_command("init")
        (self.component_dir / "losses/extra.py").write_text(
            'raise RuntimeError("unexpected import")\nclass Ordered:\n    interface_version=1\n    requires=["task.score_only"]\n    conflicts=["optimizers/sgd"]\nCOMPONENTS={"ordered":Ordered}\n'
        )
        match = self.discover(
            "compatible",
            "--with",
            "losses/ordered",
            "--with",
            "metrics/f1",
            "--with",
            "processors/normalize",
        )
        self.assertEqual(match["compatible"]["types"], ["score"])
        self.assertEqual(match["example"]["loss"], "ordered")
        self.assertEqual(match["example"]["metrics"], ["f1"])
        self.assertEqual(match["example"]["data"]["processors"], ["normalize"])
        failed = self.discover(
            "compatible",
            "--with",
            "losses/ordered",
            "--with",
            "optimizers/sgd",
            expected=2,
        )
        self.assertIn("conflicts with optimizers/sgd", str(failed["conflicts"]))

    def test_discovery_checks_template_markers_and_label_tables(self):
        self.components_command("init")
        (self.component_dir / "templates/independent/plain.jinja").write_text(
            "{# puzuo\nname: plain\n-#}{{ input.material }}"
        )
        (self.component_dir / "labels/binary.json").write_text(
            json.dumps({"name": "binary", "labels": {"noul": ["F", "T"]}})
        )
        blocked = self.discover(
            "compatible", "--template", "plain", "--type", "choice"
        )["unavailable"]
        self.assertIn("question.anchor", blocked["readouts"]["question-last"])
        self.assertIn("option.end", blocked["readouts"]["candidate-last"])
        self.assertIn("no answer codes for choice", blocked["labels"]["binary"])
        self.assertEqual(
            self.discover("show", "plain")["compatible"]["readouts"],
            ["attention-pooling", "question-max", "question-mean", "weighted-mean"],
        )
        self.assertEqual(
            self.discover("show", "binary")["compatible"]["types"], ["noul"]
        )
        self.assertNotIn(
            "binary", self.discover("show", "ordinal")["compatible"]["labels"]
        )

    def test_discovery_fragments_pass_recipe_checks_for_local_qwen3(self):
        from test_inference import save_tiny_qwen3
        from puzuo.check import preview

        save_tiny_qwen3(self.root / "base")
        manifest = self.root / "model.yaml"
        for group, flag in [("heads", "--head"), ("readouts", "--readout")]:
            for item in self.discover("list", "--kind", group):
                with self.subTest(item=item["name"]):
                    report = self.discover(
                        "compatible", "--backbone", "qwen3", flag, item["name"]
                    )
                    recipe = report["example"]
                    recipe["backbone"]["path"] = "base"
                    manifest.write_text(json.dumps(recipe))
                    checked = preview(manifest, scope="recipe")
                    self.assertTrue(checked["ok"], checked["conflicts"])

    def test_discovery_matches_qwen3_assembly_for_each_readout_head_and_task(self):
        from itertools import product
        from test_inference import save_tiny_qwen3
        from puzuo.recipe.assembly import compile_recipe
        from puzuo.recipe.discovery import discover

        base = self.root / "base"
        save_tiny_qwen3(base)
        manifest = self.root / "model.yaml"
        rows = self.discover("list")

        def names(group):
            return [row["name"] for row in rows if row["group"] == group]

        for reader, head, task in product(
            names("readouts"), names("heads"), names("types")
        ):
            with self.subTest(readout=reader, head=head, task=task):
                selection = dict(
                    backbones="qwen3",
                    attention="causal",
                    readouts=reader,
                    heads=head,
                    types=[task],
                )
                recipe = dict(
                    backbone={"path": "base", "attention": "causal"},
                    question_layout="joint"
                    if reader == "question-anchor"
                    else "independent",
                    readout=reader,
                    head=head,
                    types=[task],
                )
                manifest.write_text(json.dumps(recipe))
                model = load_model(manifest, require_train=False)
                plan = compile_recipe(model.experiment, base)
                self.assertEqual(
                    discover(rows, selection)["ok"], plan.ok, plan.conflicts
                )

    def test_templates_are_selected_by_public_name_and_grouped_by_layout(self):
        self.components_command("new", "template", "my-joint", "--layout", "joint")
        path = self.component_dir / "templates/joint/my-joint.jinja"
        self.assertIn("question.anchor", path.read_text())
        rows = json.loads(
            self.components_command("list", "--kind", "templates", "--json")
        )
        layouts = {row["name"]: row["question_layout"] for row in rows}
        self.assertEqual(
            layouts,
            {"independent": "independent", "joint": "joint", "my-joint": "joint"},
        )
        recipe = self.root / "model.yaml"
        recipe.write_text(
            "question_layout: joint\ntemplate: my-joint\ndata: {train: train.jsonl}\n"
        )
        self.assertEqual(load_model(recipe).sources["template"], path)
        recipe.write_text(
            "question_layout: joint\ntemplate: independent\ndata: {train: train.jsonl}\n"
        )
        with self.assertRaisesRegex(
            ValueError, "template 'independent' is for question_layout 'independent'"
        ):
            load_model(recipe)
        wrong_dir = path.parents[1] / "independent"
        path.rename(wrong_dir / path.name)
        self.assertIn(
            "expected templates/joint/", self.components_command("check", expected=2)
        )
        loose = path.parents[1] / "override.jinja"
        loose.write_text("{# puzuo\nname: loose\n-#}{{ input.material }}")
        recipe.write_text("template: loose\ndata: {train: train.jsonl}\n")
        with self.assertRaisesRegex(ValueError, "place the template in"):
            load_model(recipe)

    def test_project_commands_default_to_components_directory(self):
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.root)
        with redirect_stdout(StringIO()):
            main(["components", "init"])
            main(["components", "new", "head", "my-head"])
            main(["components", "status", "--diff"])
        self.assertTrue((self.component_dir / "heads/my_head.py").is_file())
        with (
            redirect_stdout(StringIO()) as output,
            redirect_stderr(StringIO()) as errors,
        ):
            main(["components", "list", "--json"])
            self.assertTrue(
                any(row["name"] == "my-head" for row in json.loads(output.getvalue()))
            )
            self.assertIn(str(self.component_dir), errors.getvalue())
        with redirect_stdout(StringIO()) as output:
            main(["components", "check", "--json"])
            self.assertEqual(
                json.loads(output.getvalue())["directory"], str(self.component_dir)
            )
        for command in ("status", "update"):
            with self.subTest(command=command), redirect_stdout(StringIO()) as output:
                main(["components", command, "--json"])
                self.assertEqual(
                    json.loads(output.getvalue())["directory"], str(self.component_dir)
                )

    def test_editing_a_default_head_preserves_its_registration(self):
        init_components(self.component_dir, catalog.BUNDLED_COMPONENTS)
        recipe = self.root / "model.yaml"
        recipe.write_text("head: linear\n")
        with patch.object(catalog, "BUNDLED_COMPONENTS", self.component_dir):
            model = load_model(recipe, require_train=False)
            listing = json.loads(
                self.components_command("list", "--kind", "heads", "--json")
            )
            original = model.experiment.component_code["heads", "linear"]
            with model.sources["head"].open("a") as head_file:
                head_file.write("\n# Project customization\n")
            edited = load_model(recipe, require_train=False)
            changed = edited.experiment.component_code["heads", "linear"]
            self.assertNotEqual(original.fingerprint(), changed.fingerprint())
            self.assertEqual(
                json.loads(
                    self.components_command("list", "--kind", "heads", "--json")
                ),
                listing,
            )
            self.assertTrue(all(row["source"] == "bundled" for row in listing))
            copy_dir = self.root / "copy"
            init_components(copy_dir, self.component_dir)
            self.assertEqual(
                (copy_dir / "heads/linear.py").read_bytes(), changed.entry.read_bytes()
            )

    def test_updates_preserve_edits_deletions_and_upstream_removals(self):
        bundled = self.root / "bundled"
        init_components(bundled, catalog.BUNDLED_COMPONENTS)
        removed = "heads/cosine.py"
        with patch.object(catalog, "BUNDLED_COMPONENTS", bundled):
            self.components_command("init")
            manifest = self.component_dir / "components.yaml"
            baseline = definition(manifest)
            self.assertEqual(
                baseline["files"]["heads/linear.py"]["sha256"],
                file_sha256(bundled / "heads/linear.py"),
            )
            self.assertFalse((self.component_dir / "README.md").exists())
            self.assertNotIn("README.md", baseline["files"])
            self.assertEqual(
                baseline["components"]["heads/linear"]["source"], "heads/linear.py"
            )
            self.assertTrue(baseline["source_version"])

            untouched = "heads/linear.py"
            edited = "heads/mlp.py"
            local_only_edit = "heads/mixture.py"
            deleted = "templates/independent/independent.jinja"
            addition = "templates/independent/new.jinja"
            for name in (edited, local_only_edit):
                with (self.component_dir / name).open("a") as stream:
                    stream.write("# local edit\n")
            (self.component_dir / deleted).unlink()
            (bundled / removed).unlink()
            for name in (untouched, edited, deleted):
                with (bundled / name).open("a") as stream:
                    stream.write("# release change\n")
            (bundled / addition).write_text(
                "{# puzuo\nname: new\n-#}{{ input.material }}"
            )

            status = json.loads(self.components_command("status", "--json"))
            statuses = {row["path"]: row["status"] for row in status["files"]}
            self.assertEqual(
                {
                    name: statuses[name]
                    for name in (untouched, edited, removed, deleted, addition)
                },
                {
                    untouched: "update-available",
                    edited: "conflict",
                    removed: "removed-upstream",
                    deleted: "deleted-locally",
                    addition: "add-available",
                },
            )
            human_status = self.components_command("status")
            self.assertIn(f"{'removed-in-bundle':<20} {removed}", human_status)
            self.assertIn("puzuo components update --prune", human_status)
            diff = self.components_command("status", "--diff")
            self.assertIn("+++ bundled/heads/linear.py", diff)
            self.assertIn("+# release change", diff)
            self.assertEqual(definition(manifest), baseline)
            update = self.components_command("update", expected=2)
            for summary in (
                f"Updated 1 file\n  {untouched}",
                f"Added 1 new bundled file\n  {addition}",
                f"Kept 1 locally modified file\n  {local_only_edit}",
                f"Kept 1 local deletion\n  {deleted}",
                f"Removed in bundle: 1 (left as is locally)\n  {removed}",
                f"Conflicts requiring review: 1 (left untouched)\n  {edited}",
            ):
                self.assertIn(summary, update)
            self.assertEqual(
                (self.component_dir / untouched).read_bytes(),
                (bundled / untouched).read_bytes(),
            )
            self.assertEqual(
                (self.component_dir / addition).read_bytes(),
                (bundled / addition).read_bytes(),
            )
            for name in (edited, local_only_edit):
                self.assertTrue(
                    (self.component_dir / name).read_text().endswith("# local edit\n")
                )
            self.assertTrue((self.component_dir / removed).is_file())
            self.assertFalse((self.component_dir / deleted).exists())
            recorded = definition(manifest)["files"]
            self.assertEqual(recorded[edited], baseline["files"][edited])
            self.assertEqual(recorded[removed], baseline["files"][removed])
            self.assertEqual(
                recorded[untouched]["sha256"], file_sha256(bundled / untouched)
            )

            (self.component_dir / edited).write_bytes((bundled / edited).read_bytes())
            (self.component_dir / removed).unlink()
            self.assertNotIn(removed, self.components_command("status"))
            self.components_command("update")
            self.assertEqual(
                definition(manifest)["files"][edited]["sha256"],
                file_sha256(bundled / edited),
            )

    def test_prune_removes_only_unchanged_copies_of_upstream_removals(self):
        bundled = self.root / "bundled"
        init_components(bundled, catalog.BUNDLED_COMPONENTS)
        removed, edited, blocked = "heads/linear.py", "heads/mlp.py", "heads/cosine.py"
        with patch.object(catalog, "BUNDLED_COMPONENTS", bundled):
            self.components_command("init")
            for name in (removed, edited, blocked):
                (bundled / name).unlink()
            (self.component_dir / edited).write_text("# local changes\n")
            blocked_path = self.component_dir / blocked
            blocked_path.unlink()
            blocked_path.mkdir()
            custom = self.component_dir / "heads/custom.py"
            custom.write_text("# local file\n")

            self.components_command("update")
            self.assertTrue((self.component_dir / removed).exists())
            report = self.components_command("update", "--prune")
            self.assertIn(f"Pruned 1 obsolete bundled file\n  {removed}", report)
            self.assertFalse((self.component_dir / removed).exists())
            self.assertEqual(
                (self.component_dir / edited).read_text(), "# local changes\n"
            )
            self.assertEqual(custom.read_text(), "# local file\n")
            self.assertTrue(blocked_path.is_dir())

            repeated = json.loads(
                self.components_command("update", "--prune", "--json")
            )
            statuses = {entry["path"]: entry["status"] for entry in repeated["files"]}
            self.assertNotIn(removed, statuses)
            self.assertEqual(statuses[edited], "removed-upstream")

    def test_prune_a_retired_component_group(self):
        self.components_command("init")
        manifest = self.component_dir / "components.yaml"
        baseline = definition(manifest)
        name = "retired/qwen3.json"
        path = self.component_dir / name
        path.parent.mkdir()
        path.write_text(json.dumps({"name": "qwen3"}))
        baseline["files"][name] = {"sha256": file_sha256(path)}
        baseline["components"]["retired/qwen3"] = {"source": name}
        manifest.write_text(json.dumps(baseline))
        self.assertIn(name, self.components_command("status"))
        self.components_command("update", "--prune")
        self.assertFalse(path.exists())
        self.assertNotIn("retired/qwen3", definition(manifest)["components"])

    def test_update_without_a_baseline_preserves_unverified_files_and_missing_paths(
        self,
    ):
        self.component_dir.mkdir()
        (self.component_dir / "heads").mkdir()
        changed = self.component_dir / "heads/linear.py"
        changed.write_text("# user head\n")
        self.components_command("update", expected=2)
        self.assertEqual(changed.read_text(), "# user head\n")
        self.assertFalse((self.component_dir / "heads/mlp.py").exists())
        self.assertIsNone(
            definition(self.component_dir / "components.yaml")["files"][
                "heads/linear.py"
            ]["sha256"]
        )
        self.components_command("update", expected=2)
        self.assertFalse((self.component_dir / "heads/mlp.py").exists())

        bundled = self.root / "bundled"
        init_components(bundled, catalog.BUNDLED_COMPONENTS)
        (bundled / "heads/linear.py").unlink()
        with patch.object(catalog, "BUNDLED_COMPONENTS", bundled):
            self.components_command("update", "--prune")
        self.assertEqual(changed.read_text(), "# user head\n")

    def test_update_preserves_locally_renamed_component(self):
        self.components_command("init")
        original = self.component_dir / "heads/linear.py"
        renamed = original.with_name("project_linear.py")
        original.rename(renamed)
        with renamed.open("a") as stream:
            stream.write("# local edit after moving the component\n")

        original_path = "heads/linear.py"
        renamed_path = "heads/project_linear.py"
        human_status = self.components_command("status")
        self.assertIn(
            f"{'renamed-local':<20} {original_path} -> {renamed_path} (candidate-linear, linear)",
            human_status,
        )
        self.assertNotIn("deleted-locally", human_status)
        self.assertNotIn("local-only", human_status)
        for command in ("status", "update"):
            with self.subTest(command=command):
                report = json.loads(self.components_command(command, "--json"))
                statuses = {entry["path"]: entry["status"] for entry in report["files"]}
                self.assertEqual(statuses[original_path], "deleted-locally")
                self.assertEqual(statuses[renamed_path], "local-only")
                if command == "status":
                    self.assertEqual(
                        report["renames"],
                        [
                            {
                                "from": original_path,
                                "to": renamed_path,
                                "components": ["candidate-linear", "linear"],
                            },
                        ],
                    )

        self.assertFalse(original.exists())
        self.assertEqual(
            catalog.component_source(self.component_dir, "heads", "linear"), renamed
        )
        self.assertTrue(
            renamed.read_text().endswith("# local edit after moving the component\n")
        )
        bundled = self.root / "bundled"
        init_components(bundled, catalog.BUNDLED_COMPONENTS)
        upstream = bundled / original_path
        upstream.write_text(upstream.read_text() + "\n# upstream edit\n")
        with patch.object(catalog, "BUNDLED_COMPONENTS", bundled):
            report = json.loads(
                self.components_command("update", "--prune", "--json", expected=2)
            )
        self.assertEqual(report["components"]["heads/linear"]["status"], "conflict")
        self.assertTrue(
            renamed.read_text().endswith("# local edit after moving the component\n")
        )

    def test_status_reports_unchanged_renamed_package_after_upstream_removal(self):
        bundled = self.root / "bundled"
        init_components(bundled, catalog.BUNDLED_COMPONENTS)
        original = "heads/sample.py"
        with (bundled / original).open("w") as stream:
            stream.write(
                'COMPONENTS = {"example-tanh": TanhHead, "alternate-tanh": TanhHead}\n'
            )
        with patch.object(catalog, "BUNDLED_COMPONENTS", bundled):
            self.components_command("init")
            (bundled / original).unlink()
            target = self.component_dir / "heads/project_tanh/__init__.py"
            target.parent.mkdir()
            (self.component_dir / original).rename(target)
            report = json.loads(self.components_command("status", "--json"))
            self.assertEqual(
                report["renames"],
                [
                    {
                        "from": original,
                        "to": "heads/project_tanh/__init__.py",
                        "components": ["alternate-tanh", "example-tanh"],
                    },
                ],
            )
            self.components_command("update", "--prune")
            self.assertTrue(target.is_file())

            (self.component_dir / "heads/copy.py").write_bytes(target.read_bytes())
            self.assertEqual(
                json.loads(self.components_command("status", "--json"))["renames"], []
            )

    def test_update_detects_the_same_declared_name_at_different_paths(self):
        bundled = self.root / "bundled"
        init_components(bundled, catalog.BUNDLED_COMPONENTS)
        module = bundled / "heads/linear.py"
        package_entry = module.with_suffix("") / "__init__.py"
        package_entry.parent.mkdir()
        module.rename(package_entry)
        with patch.object(catalog, "BUNDLED_COMPONENTS", bundled):
            self.components_command("init")
            new_module = module.with_name("moved_head.py")
            package_entry.rename(new_module)
            old, new = "heads/linear/__init__.py", "heads/moved_head.py"
            pending = json.loads(self.components_command("status", "--json"))
            self.assertEqual(
                pending["components"]["heads/linear"]["status"], "move-available"
            )
            (self.component_dir / new).mkdir()
            blocked = json.loads(
                self.components_command("update", "--prune", "--json", expected=2)
            )
            self.assertEqual(
                blocked["components"]["heads/linear"]["status"], "conflict"
            )
            self.assertTrue((self.component_dir / old).is_file())
            (self.component_dir / new).rmdir()
            moved = json.loads(self.components_command("update", "--json"))
            self.assertEqual(moved["components"]["heads/linear"]["status"], "moved")
            baseline = definition(self.component_dir / "components.yaml")
            self.assertEqual(baseline["components"]["heads/linear"]["source"], new)
            self.assertFalse((self.component_dir / "heads/linear/__init__.py").exists())
            self.assertTrue((self.component_dir / "heads/moved_head.py").is_file())

    def test_scaffold_generates_valid_components_and_listing_shows_paths(self):
        self.components_command("init")
        starters = {
            "head": ("my-tanh", "heads/my_tanh.py"),
            "template": ("my-review", "templates/independent/my-review.jinja"),
            "labels": ("my-labels", "labels/my-labels.json"),
        }
        for kind, (name, path) in starters.items():
            with self.subTest(kind=kind):
                self.assertIn(
                    f"Select it in model.yaml with {kind}: {name}",
                    self.components_command("new", kind, name),
                )
                self.assertTrue((self.component_dir / path).is_file())
                self.components_command("new", kind, name, expected=2)
        with patch.object(Path, "cwd", return_value=self.root / "other-project"):
            (self.root / "other-project").mkdir()
            (self.root / "other-project/pyproject.toml").touch()
            with redirect_stdout(StringIO()) as output:
                main(["components", "list", "--kind", "heads"])
            self.assertIn(
                str(catalog.BUNDLED_COMPONENTS / "heads/linear.py"), output.getvalue()
            )
        listing = self.components_command("list", "--kind", "heads")
        self.assertIn(str(self.component_dir / "heads/my_tanh.py"), listing)
        self.assertNotIn("Source", listing)
        self.assertIn("my-labels", self.components_command("list", "--kind", "labels"))
        config = self.root / "model.yaml"
        config.write_text("template: my-review\ndata: {train: train.jsonl}\n")
        config.write_text(config.read_text() + "types: [noul, score]\n")
        self.assertEqual(
            load_model(self.root).experiment.components["types"], ["noul", "score"]
        )
        self.assertTrue(json.loads(self.components_command("check", "--json"))["ok"])

    def test_check_reports_contracts_and_bad_references_and_list_skips_imports(self):
        self.components_command("init")
        self.components_command("new", "head", "my-tanh")
        (self.component_dir / "heads/broken.py").write_text(
            'COMPONENTS = {"broken": object}\nraise RuntimeError("import marker")\n'
        )
        (self.component_dir / "heads/no_export.py").write_text(
            "class HiddenHead: pass\n"
        )
        (self.component_dir / "heads/invalid_name.py").write_text(
            'COMPONENTS = {"bad name": object}\n'
        )
        (self.component_dir / "heads/not_factory.py").write_text(
            'COMPONENTS = {"not-factory": 3}\n'
        )
        source = (self.component_dir / "heads/my_tanh.py").read_text()
        (self.component_dir / "heads/bad_version.py").write_text(
            source.replace('"my-tanh":', '"bad-version":').replace(
                "interface_version = 1", "interface_version = 2"
            )
        )
        (self.component_dir / "heads/unmet.py").write_text(
            source.replace('"my-tanh":', '"unmet":').replace(
                "interface_version = 1",
                "interface_version = 1\n    requires = {'example.missing'}",
            )
        )
        (self.component_dir / "templates/independent/broken.jinja").write_text(
            "{# puzuo\nname: broken\n-#}{% if %}"
        )
        (self.component_dir / "labels/duplicate.json").write_text(
            '{"name": "duplicate", "labels": {"choice": ["A", "A"]}}'
        )
        listed = {
            row["name"]: row
            for row in json.loads(
                self.components_command("list", "--json", "--kind", "heads")
            )
        }
        self.assertNotIn("example-tanh", listed)
        self.assertIn("my-tanh", listed)
        self.assertEqual(
            listed["linear"]["path"], str(self.component_dir / "heads/linear.py")
        )
        self.assertEqual(listed["bad-version"]["interface_version"], 2)
        self.assertIn("broken", listed)

        report = json.loads(self.components_command("check", "--json", expected=2))
        total = report["checked"]
        text = self.components_command("check", expected=2)
        self.assertTrue(
            text.startswith(f"Checked {total - 8}/{total} components; 8 failed\n"), text
        )
        broken = self.component_dir / "heads/broken.py"
        self.assertIn(
            f"{broken}: broken: cannot load component 'broken': import marker", text
        )
        self.assertEqual(text.count(str(broken)), 1)
        issues = {
            str(Path(row["path"]).relative_to(self.component_dir)): row["message"]
            for row in report["issues"]
        }
        for name, message in {
            "heads/broken.py": "import marker",
            "heads/no_export.py": "COMPONENTS",
            "heads/bad_version.py": "interface version 2",
            "heads/unmet.py": "example.missing",
            "heads/invalid_name.py": "invalid component name",
            "heads/not_factory.py": "zero-argument factory",
            "templates/independent/broken.jinja": "end of statement block",
            "labels/duplicate.json": "expected distinct nonempty answer codes",
        }.items():
            self.assertIn(message, issues[name])

    def test_declared_names_are_independent_of_filenames_and_unique_within_each_group(
        self,
    ):
        self.components_command("init")
        self.components_command("new", "head", "my-head")
        original = self.component_dir / "heads/my_head.py"
        moved = original.with_name("project_implementation.py")
        original.rename(moved)
        moved.write_text(moved.read_text().replace("MyHead", "ProjectHead"))
        manifest = self.root / "model.yaml"
        manifest.write_text(
            "head: my-head\nreadout: question-mean\ndata: {train: train.jsonl}\n"
        )
        model = load_model(self.root)
        self.assertEqual(model.sources["head"], moved)
        self.assertEqual(model.sources["readout"].name, "pooling.py")
        self.assertIn(str(moved), self.components_command("list", "--kind", "heads"))
        self.components_command("check")

        original.write_bytes(moved.read_bytes())
        report = self.components_command("check", expected=2)
        with self.assertRaisesRegex(
            ValueError, "multiple implementations for heads/my-head"
        ) as error:
            load_model(self.root)
        for path in (original, moved):
            self.assertIn(str(path), report)
            self.assertIn(str(path), str(error.exception))

    def test_one_file_can_list_and_select_multiple_heads(self):
        self.components_command("init")
        shared = self.component_dir / "heads/variants.py"
        shared.write_text(
            (self.component_dir / "heads/linear.py").read_text()
            + "\n"
            + (self.component_dir / "heads/mlp.py").read_text()
            + "\n"
            + 'COMPONENTS = {"fast-head": LinearHead, "wide-head": MLPHead}\n'
        )
        listed = json.loads(
            self.components_command("list", "--kind", "heads", "--json")
        )
        self.assertCountEqual(
            [row["name"] for row in listed if row["path"] == str(shared)],
            ("fast-head", "wide-head"),
        )
        self.components_command("check")

        config = {"data": {"train": "train.jsonl"}}
        manifest = self.root / "model.yaml"
        for name in ("fast-head", "wide-head"):
            for ref in (name, {"name": name, "options": {}}):
                with self.subTest(ref=ref):
                    manifest.write_text(json.dumps({**config, "head": ref}))
                    model = load_model(self.root)
                    self.assertEqual(model.experiment.components["head"]["type"], name)
                    self.assertEqual(model.sources["head"], shared)

        for ref, message in (
            ("./custom.py", "invalid component name"),
            (
                {"path": "./custom.py", "name": "fast-head"},
                "invalid component options",
            ),
            ("components:fast-head", "invalid component name"),
            ("entrypoint:fast-head", "invalid component name"),
        ):
            manifest.write_text(json.dumps({**config, "head": ref}))
            with self.assertRaisesRegex(ValueError, message):
                load_model(self.root)

    def test_check_counts_invalid_exports_individually_and_rejects_duplicate_keys(self):
        self.components_command("init")
        total = json.loads(self.components_command("check", "--json"))["checked"]
        (self.component_dir / "heads/variants.py").write_text(
            'COMPONENTS = {"bad-first": 1, "bad-second": 2}\n'
        )
        (self.component_dir / "heads/duplicate.py").write_text(
            'COMPONENTS = {"same-name": object, "same-name": object}\n'
        )
        report = self.components_command("check", expected=2)
        self.assertTrue(
            report.startswith(f"Checked {total}/{total + 3} components; 3 failed\n"),
            report,
        )
        self.assertIn("declares 'same-name' more than once", report)

    def test_list_and_failed_lookup_show_unreadable_declarations(self):
        self.components_command("init")
        broken = self.component_dir / "heads/draft.py"
        broken.write_text("COMPONENTS = {\n")
        text = self.components_command("list", "--kind", "heads")
        row = next(line for line in text.splitlines() if str(broken) in line)
        self.assertIn("[invalid]", row)
        self.assertIn("invalid Python component", row)
        listed = json.loads(
            self.components_command("list", "--kind", "heads", "--json")
        )
        invalid = next(item for item in listed if item["path"] == str(broken))
        self.assertIsNone(invalid["name"])
        self.assertIn("invalid Python component", invalid["error"])

        manifest = self.root / "model.yaml"
        config = {"data": {"train": "train.jsonl"}}
        manifest.write_text(json.dumps({**config, "head": "missing-head"}))
        with self.assertRaisesRegex(ValueError, "missing-head was not found") as error:
            load_model(self.root)
        self.assertIn(f"{broken}: invalid Python component", str(error.exception))
        names = sorted({item["name"] for item in listed if item["name"]})
        self.assertIn(
            f"  Available     {', '.join(names)}", str(error.exception).splitlines()
        )
        manifest.write_text(json.dumps({**config, "head": "linear"}))
        self.assertEqual(
            load_model(self.root).sources["head"],
            self.component_dir / "heads/linear.py",
        )

    def test_new_warns_when_duplicate_checks_are_incomplete(self):
        self.components_command("init")
        broken = self.component_dir / "heads/draft.py"
        broken.write_text("COMPONENTS = dict()\n")
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()) as errors:
            main(
                [
                    "components",
                    "new",
                    "head",
                    "my-head",
                ]
            )
        self.assertIn(
            "could not check all heads declarations for duplicate names",
            errors.getvalue(),
        )
        self.assertIn(f"{broken}: declare a nonempty COMPONENTS", errors.getvalue())
        self.assertTrue((self.component_dir / "heads/my_head.py").is_file())
        with (
            redirect_stderr(StringIO()) as errors,
            self.assertRaises(SystemExit) as failure,
        ):
            main(
                [
                    "components",
                    "new",
                    "head",
                    "my-head",
                ]
            )
        self.assertEqual(failure.exception.code, 2)
        self.assertIn("heads/my-head already exists", errors.getvalue())

    def test_label_references_resolve_by_name_and_track_their_sources(self):
        self.components_command("init")
        project = self.root / "model"
        project.mkdir()
        config = {"data": {"train": "train.jsonl"}}
        manifest = project / "model.yaml"
        labels = {"choice": ["甲", "乙", "丙"]}
        shared = self.component_dir / "labels/custom.json"
        shared.write_text(
            json.dumps({"name": "my-labels", "labels": labels}), encoding="utf-8"
        )
        config.update(types=["choice"], template="independent", labels="my-labels")
        manifest.write_text(json.dumps(config), encoding="utf-8")
        model = load_model(project)
        with catalog.using_components(model.experiment.component_code):
            self.assertEqual(model.experiment.components["labels"], labels)
        self.assertEqual(model.sources["labels"], shared)
        self.assertEqual(
            model.experiment.data_components["labels/my-labels"]["sha256"],
            file_sha256(shared),
        )

        default_file = self.component_dir / "labels/standard.json"
        defaults = {**labels, "noul": ["否", "是"], "score": ["低", "中", "高"]}
        default_file.write_text(
            json.dumps({"name": "standard", "labels": defaults}), encoding="utf-8"
        )
        config.pop("labels")
        config.pop("types")
        manifest.write_text(json.dumps(config), encoding="utf-8")
        model = load_model(project)
        self.assertEqual(model.sources["labels"], default_file)
        with catalog.using_components(model.experiment.component_code):
            self.assertEqual(model.experiment.components["labels"], defaults)

    def test_named_data_components_survive_renames_and_report_duplicates(self):
        self.components_command("init")
        recipe = self.root / "model.yaml"
        recipe.write_text("template: independent\ndata: {train: train.jsonl}\n")
        cases = {
            "template": "templates/independent/independent.jinja",
            "labels": "labels/standard.json",
        }
        names = {"template": "independent", "labels": "standard"}
        for field, path in cases.items():
            source = self.component_dir / path
            moved = source.with_stem("moved")
            source.rename(moved)
            self.assertEqual(load_model(recipe).sources[field], moved)
            group = Path(path).parts[0]
            status = json.loads(self.components_command("status", "--json"))
            self.assertEqual(
                status["components"][f"{group}/{names[field]}"]["status"],
                "renamed-local",
            )
            source.write_bytes(moved.read_bytes())
            listed = json.loads(
                self.components_command("list", "--kind", group, "--json")
            )
            matching = [row for row in listed if row["name"] == names[field]]
            self.assertEqual(len(matching), 1)
            self.assertTrue(
                all("multiple implementations" in row["error"] for row in matching)
            )
            check = self.components_command("check", expected=2)
            self.assertIn(f"multiple implementations for {group}/{names[field]}", check)
            with self.assertRaisesRegex(ValueError, "multiple implementations"):
                load_model(recipe)
            source.unlink()
            declared = moved.read_bytes()
            if group == "templates":
                moved.write_bytes(declared.replace(b"name: independent\n", b""))
            else:
                document = json.loads(declared)
                del document["name"]
                moved.write_text(json.dumps(document))
            self.assertIn(
                "declare a component name in the file",
                self.components_command("check", expected=2),
            )
            self.assertTrue(
                load_model(recipe)
                .sources[field]
                .is_relative_to(catalog.BUNDLED_COMPONENTS)
            )
            moved.write_bytes(declared)

        recipe.write_text("data: {train: train.jsonl}\n")
        for override in (
            {"template": "./moved.jinja"},
            {"labels": "./moved.json"},
            {"labels": {"choice": ["A", "B"]}},
        ):
            recipe.write_text(
                json.dumps(
                    {
                        "data": {"train": "train.jsonl"},
                        **override,
                    }
                )
            )
            with (
                self.subTest(override=override),
                self.assertRaisesRegex(ValueError, "invalid component name"),
            ):
                load_model(recipe)

        for field in ("profile", "unregistered"):
            recipe.write_text(
                json.dumps(
                    {"backbone": {field: "qwen3"}, "data": {"train": "train.jsonl"}}
                )
            )
            with self.assertRaisesRegex(
                ValueError, f"unknown backbone options: {field}"
            ):
                load_model(recipe)

    def test_move_keeps_package_and_helpers_when_installing_one_file_fails(self):
        from puzuo.core import component_manifest

        bundled = self.root / "bundled"
        init_components(bundled, catalog.BUNDLED_COMPONENTS)
        package = bundled / "heads/linear"
        package.mkdir()
        (bundled / "heads/linear.py").rename(package / "__init__.py")
        (package / "helper.py").write_text("WIDTH = 2\n")
        with patch.object(catalog, "BUNDLED_COMPONENTS", bundled):
            self.components_command("init")
            package.rename(package.with_name("project_linear"))
            original_install = component_manifest.install_file

            def fail_on_helper(root, bundled, name, target, state):
                if name.endswith("/helper.py"):
                    raise OSError("could not install helper")
                original_install(root, bundled, name, target, state)

            with patch.object(
                component_manifest, "install_file", side_effect=fail_on_helper
            ):
                self.components_command("update", "--prune", expected=2)
            self.assertTrue((self.component_dir / "heads/linear/helper.py").is_file())
            self.assertEqual(
                catalog.component_source(self.component_dir, "heads", "linear"),
                self.component_dir / "heads/linear",
            )
            with patch.object(
                component_manifest,
                "write_manifest",
                side_effect=OSError("baseline write failed"),
            ):
                self.components_command("update", "--prune", expected=2)
            self.assertFalse((self.component_dir / "heads/linear/helper.py").exists())
            self.assertTrue(
                (self.component_dir / "heads/project_linear/helper.py").is_file()
            )
            self.assertEqual(
                catalog.component_source(self.component_dir, "heads", "linear"),
                self.component_dir / "heads/project_linear",
            )
            self.components_command("update", "--prune")
            baseline = definition(self.component_dir / "components.yaml")
            self.assertEqual(
                baseline["components"]["heads/linear"]["source"],
                "heads/project_linear/__init__.py",
            )

    def test_components_diagnoses_recipe_fields_in_template_headers(self):
        self.components_command("new", "template", "local")
        template = self.component_dir / "templates/independent/local.jinja"
        template.write_text(
            template.read_text().replace(
                "syntax: jinja", "types: [score]\nsyntax: jinja"
            )
        )
        report = json.loads(self.components_command("check", "--json", expected=2))
        self.assertIn(
            "unknown template header fields: types",
            report["issues"][0]["message"],
        )

    def test_recipe_and_cli_use_only_the_project_root_components(self):
        self.components_command("new", "head", "local")
        nested = self.root / "recipes" / "review"
        nested.mkdir(parents=True)
        recipe = nested / "review.yaml"
        recipe.write_text("head: local")
        nested_head = nested / "components/heads/local.py"
        nested_head.parent.mkdir(parents=True)
        nested_head.write_text(
            'COMPONENTS = {"local": object, "nested-only": object}\n'
        )
        self.assertEqual(
            load_model(recipe, require_train=False).sources["head"],
            self.component_dir / "heads/local.py",
        )
        os.chdir(nested)
        paths = {
            row["path"] for row in json.loads(self.components_command("list", "--json"))
        }
        self.assertNotIn(str(nested_head), paths)
        self.components_command("new", "head", "from-nested")
        self.assertTrue((self.component_dir / "heads/from_nested.py").is_file())
        self.component_dir.rename(self.root / "retired-components")
        recipe.write_text("head: nested-only")
        with self.assertRaisesRegex(ValueError, "nested-only was not found"):
            load_model(recipe, require_train=False)
        recipe.write_text("head: local\ncomponents: ./components")
        with self.assertRaisesRegex(ValueError, "remove components from model.yaml"):
            load_model(recipe, require_train=False)
        self.components_command("new", "readout", "custom")
        self.assertTrue((self.component_dir / "readouts/custom.py").is_file())

    def test_external_jinja_references_require_a_self_contained_template(self):
        self.components_command("new", "template", "local")
        template = self.component_dir / "templates/independent/local.jinja"
        with template.open("a") as stream:
            stream.write('{% include "fragment.txt" %}')
        report = json.loads(self.components_command("check", "--json", expected=2))
        self.assertIn("self-contained", report["issues"][0]["message"])

    def test_new_recipe_uses_default_components_until_edited(self):
        self.components_command("new", "head", "local")
        target = self.root / "recipe"
        target.mkdir()
        recipe = target / "model.yaml"
        recipe.write_text("name: example\n")
        selected = load_model(recipe, require_train=False).experiment.components
        self.assertEqual(selected["readout"]["type"], "question-mean")
        self.assertEqual(selected["types"], ["noul", "choice", "score"])
        with recipe.open("a") as stream:
            stream.write("head: local\nreadout: candidate-last\n")
        model = load_model(recipe, require_train=False)
        self.assertEqual(model.experiment.components["types"], ["choice"])
        self.assertEqual(model.sources["head"], self.component_dir / "heads/local.py")

    def test_root_recipe_with_named_labels(self):
        self.components_command("init")
        self.components_command("new", "labels", "local-codes")
        (self.component_dir / "labels/standard.json").unlink()
        (self.component_dir / "labels/local-codes.json").write_text(
            json.dumps(
                {
                    "name": "local-codes",
                    "labels": {"choice": ["X", "Y"]},
                }
            )
        )
        target = self.root / "recipe"
        target.mkdir()
        with (target / "model.yaml").open("a") as stream:
            stream.write("labels: local-codes\ntypes: [choice]\n")
        self.assertEqual(definition(target / "model.yaml")["labels"], "local-codes")
        self.assertEqual(
            load_model(target, require_train=False).sources["labels"],
            self.component_dir / "labels/local-codes.json",
        )
