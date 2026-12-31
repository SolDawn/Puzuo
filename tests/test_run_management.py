"""Check the base-install run and cache commands on isolated filesystem fixtures."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import errno
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from puzuo.cache import cache_root, cache_session
from puzuo.cli import main
from puzuo.formats import DEFINITION_FORMAT


def command(*args):
    with redirect_stdout(StringIO()) as out:
        main([*map(str, args), "--json"])
    return json.loads(out.getvalue())


MODEL = {
    "base": {"path": "weights/tiny"},
    "decision": {
        "attention": "causal",
        "types": ["choice"],
        "readout": "question-mean",
        "components": {
            "backbone": {"profile": {"model_type": "qwen3"}},
            "head": {"type": "linear"},
            "template": {"type": "independent"},
        },
        "data_components": {"labels/standard": "hash"},
    },
}


class ManagementTests(unittest.TestCase):
    def test_new_training_versions_hash_only_changed_weight_files(self):
        from puzuo.recipe.configuration import file_sha256
        from puzuo.runs.snapshot import training_base_definition

        with (
            TemporaryDirectory() as folder,
            patch.dict(os.environ, {"PUZUO_CACHE": folder}),
        ):
            base = Path(folder) / "base"
            base.mkdir()
            shard = base / "a.safetensors"
            index = base / "model.safetensors.index.json"
            shard.write_bytes(b"abc")
            index.write_text("{}")
            with patch("puzuo.runs.snapshot.file_sha256", wraps=file_sha256) as digest:
                first = training_base_definition(base)
                self.assertEqual(
                    [call.args[0] for call in digest.call_args_list], [shard, index]
                )
                digest.reset_mock()
                self.assertEqual(training_base_definition(base), first)
                digest.assert_not_called()

                # Replace the shard with the same size and mtime, as a checkpoint publisher can.
                replacement = base / "pending"
                replacement.write_bytes(b"def")
                os.utime(
                    replacement, ns=(shard.stat().st_atime_ns, shard.stat().st_mtime_ns)
                )
                replacement.replace(shard)
                updated = training_base_definition(base)
                digest.assert_called_once_with(shard)
                self.assertEqual(updated["weights"][shard.name], file_sha256(shard))
                self.assertNotEqual(updated["weights"], first["weights"])

                digest.reset_mock()
                index.unlink()
                extra = base / "b.safetensors"
                extra.write_bytes(b"new")
                changed = training_base_definition(base)
                digest.assert_called_once_with(extra)
                self.assertEqual(set(changed["weights"]), {shard.name, extra.name})
                digest.reset_mock()
                self.assertEqual(training_base_definition(base), changed)
                digest.assert_not_called()

                (cache_file,) = (cache_root() / "verified-weights").glob("*.json")
                cache_file.write_text(
                    cache_file.read_text().replace(
                        changed["weights"][shard.name], "0" * 64
                    )
                )
                self.assertEqual(training_base_definition(base), changed)
                self.assertEqual(digest.call_count, 2)
                command(
                    "cache", "prune", "--kind", "verified-weights", "--older-than", 0
                )
                digest.reset_mock()
                self.assertEqual(training_base_definition(base), changed)
                self.assertEqual(digest.call_count, 2)

    def test_unstable_training_weights_do_not_publish_a_fingerprint(self):
        from puzuo.recipe.configuration import file_sha256
        from puzuo.runs.snapshot import training_base_definition

        with (
            TemporaryDirectory() as folder,
            patch.dict(os.environ, {"PUZUO_CACHE": folder}),
        ):
            base = Path(folder) / "base"
            base.mkdir()
            shard = base / "model.bin"
            shard.write_bytes(b"before")

            def replace_after_hash(path):
                digest = file_sha256(path)
                path.write_bytes(b"updated")
                return digest

            with patch(
                "puzuo.runs.snapshot.file_sha256", side_effect=replace_after_hash
            ):
                with self.assertRaisesRegex(ValueError, "weights changed while"):
                    training_base_definition(base)
            self.assertFalse((cache_root() / "verified-weights").exists())
            self.assertEqual(
                training_base_definition(base)["weights"][shard.name],
                file_sha256(shard),
            )

    def test_run_discovery_uses_saved_step_and_report_identity(self):
        with TemporaryDirectory() as folder:
            run = Path(folder) / "nested/outputs/a/v1"
            run.mkdir(parents=True)
            (run / "run.yaml").write_text(
                json.dumps(
                    {
                        "name": "a",
                        "version": 1,
                        **MODEL,
                        "run_id": "id",
                        "model": "model.yaml",
                        "prepared": {},
                        "training": {"backbone_tuning": "lora"},
                        "format": DEFINITION_FORMAT,
                    }
                )
            )
            (run.parent / "v2").mkdir()
            (row,) = command("runs", "list", folder)
            self.assertEqual(row, command("runs", "show", run))
            self.assertIsNone(row["step"])
            self.assertEqual(row["components"]["family"], "qwen3")
            self.assertFalse(row["resumable"])
            older = run / "checkpoints/step-2"
            latest = run / "checkpoints/step-10"
            for cp in (older, latest):
                cp.mkdir(parents=True)
                for file in (
                    "adapter_model.safetensors",
                    "adapter_config.json",
                    "decision_head.safetensors",
                ):
                    (cp / file).touch()
            (older / "training_state.pt").touch()
            self.assertFalse(command("runs", "show", run)["resumable"])
            (latest / "training_state.pt").touch()
            self.assertFalse(command("runs", "show", run)["resumable"])
            from puzuo.runs.checkpoints import seal

            seal(latest)
            (run / "export").mkdir()
            (run / "export/decision_config.json").touch()
            reports = run / "reports"
            reports.mkdir()
            (reports / "valid.json").write_text(
                json.dumps({"artifact_id": "id:step-2", "metrics": {}})
            )
            (reports / "other.json").write_text(
                json.dumps({"artifact_id": "other:step-2", "splits": {}})
            )
            (reports / "inspect.json").write_text("{}")
            (reports / "invalid.json").write_text("broken")
            row = command("runs", "show", run)
            self.assertEqual(row["step"], 10)
            self.assertTrue(row["resumable"])
            self.assertEqual(row["export"], str(run / "export"))
            self.assertEqual(row["reports"], [str(reports / "valid.json")])

    def test_latest_saved_summary_uses_report_time_and_evaluated_step(self):
        with TemporaryDirectory() as folder:
            run = Path(folder)
            (run / "run.yaml").write_text(
                json.dumps(
                    {
                        "name": "sample",
                        "model": "model.yaml",
                        "version": 1,
                        "format": DEFINITION_FORMAT,
                        **MODEL,
                        "run_id": "id",
                        "prepared": {},
                        "training": {"backbone_tuning": "lora"},
                    }
                )
            )
            metrics = {
                "score": {"count": 8, "accuracy": 0.5, "expected_level_mae": 0.125}
            }
            latest = {
                "saved_at": "2026-01-02T01:02:03+00:00",
                "artifact_id": "id:step-3",
                "split": "test",
                "metrics": metrics,
                "temperature": {"default": 1.0, "score": 0.75},
            }
            path = run / "a-latest.json"
            path.write_text(json.dumps(latest))
            (run / "z-earlier.json").write_text(
                json.dumps(
                    {
                        **latest,
                        "saved_at": "2026-01-01T01:02:03+00:00",
                        "artifact_id": "id:step-9",
                    }
                )
            )
            os.utime(path, (0, 0))
            summary = command("runs", "show", run)["latest_evaluation"]
            self.assertEqual((summary["path"], summary["step"]), (str(path), 3))
            self.assertEqual(
                summary["splits"]["test"]["score"],
                {**metrics["score"], "temperature": 0.75},
            )

    def test_snapshot_copies_across_filesystems_and_publishes_only_complete_runs(self):
        from puzuo.runs.snapshot import write_run

        with TemporaryDirectory() as folder:
            outputs = Path(folder) / "outputs"
            source = Path(folder) / "train.jsonl"
            source.write_bytes(b"prepared data")
            views = {"train": source}
            identity = {"snapshot_prepared": True}
            with patch(
                "puzuo.runs.snapshot.os.link",
                side_effect=OSError(errno.EXDEV, "cross-device link"),
            ):
                run = write_run(outputs, identity, {}, views)
            local = run / "prepared/train.jsonl"
            self.assertFalse(source.samefile(local))
            self.assertEqual(local.read_bytes(), source.read_bytes())
            with self.assertRaises(FileNotFoundError):
                write_run(
                    outputs,
                    identity,
                    {},
                    {**views, "test": Path(folder) / "missing.jsonl"},
                )
            self.assertEqual(list(outputs.iterdir()), [run])

    def test_cache_age_preview_groups_and_active_readers(self):
        with (
            TemporaryDirectory() as folder,
            patch.dict(os.environ, {"PUZUO_CACHE": "", "XDG_CACHE_HOME": folder}),
        ):
            root = cache_root()
            self.assertEqual(command("cache", "size")["bytes"], 0)
            self.assertFalse(root.exists())
            prepared = root / "prepared" / ("0" * 64)
            prepared.mkdir(parents=True)
            old = time.time() - 40 * 86400
            for name in ("data.jsonl", "preparation.json"):
                path = prepared / name
                path.write_bytes(b"12345")
                os.utime(path, (old, old))
            verified = root / "verified-weights" / ("1" * 64 + ".json")
            verified.parent.mkdir()
            verified.write_bytes(b"abc")
            unmanaged = root / "prepared" / ("2" * 64)
            unmanaged.mkdir()
            (unmanaged / "keep").touch()
            (prepared.parent / ("3" * 64)).symlink_to(
                unmanaged, target_is_directory=True
            )
            self.assertEqual(command("cache", "size")["bytes"], 13)
            self.assertEqual(command("cache", "prune", "--dry-run")["bytes"], 10)
            with (
                cache_session(),
                cache_session(),
                redirect_stderr(StringIO()) as err,
                self.assertRaises(SystemExit),
            ):
                command("cache", "prune")
            self.assertIn("active cache operations", err.getvalue())
            self.assertTrue(prepared.is_dir())
            deleted = command("cache", "prune")
            self.assertEqual(deleted["groups"]["prepared"], {"bytes": 10, "entries": 1})
            self.assertFalse(prepared.exists())
            self.assertTrue(verified.is_file())
            self.assertEqual(
                command(
                    "cache", "prune", "--kind", "verified-weights", "--older-than", 0
                )["bytes"],
                3,
            )
            self.assertTrue((unmanaged / "keep").exists())
            self.assertEqual(command("cache", "size")["bytes"], 0)
