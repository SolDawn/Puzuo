"""List training runs and inspect their saved artifacts without loading weights."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
from stat import S_ISREG

from ..artifacts import HEAD_FILE, PISSA_CHECKSUM, PISSA_INITIAL
from ..formats import RUN_FILE
from ..recipe.configuration import DATA_SPLITS
from .checkpoints import checkpoint_directories, complete_shards
from .snapshot import prepared_view_path, read_definition


def saved_reports(directory, run_id):
    candidates = list(directory.glob("*.json"))
    reports_dir = directory / "reports"
    if not reports_dir.is_symlink():
        candidates.extend(reports_dir.rglob("*.json"))
    index = directory / ".evaluation-reports"
    if not index.is_symlink():
        for reference in index.glob("*.json"):
            if reference.is_symlink() or not reference.is_file():
                continue
            try:
                location = json.loads(reference.read_text(encoding="utf-8"))
                if isinstance(location, str):
                    candidates.append(directory / location)
            except (OSError, ValueError):
                continue
    for path in sorted(set(candidates)):
        if path.is_symlink() or not path.is_file():
            continue
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (
            isinstance(report, dict)
            and isinstance(report.get("artifact_id"), str)
            and report["artifact_id"].startswith(f"{run_id}:step-")
            and ("metrics" in report or "splits" in report)
        ):
            yield str(path), report


def latest_summary(path, report):
    splits = report.get("splits", {report.get("split"): report})
    metrics = {}
    for split, result in splits.items():
        by_type = {}
        temperatures = result["temperature"]
        for kind, values in result["metrics"].items():
            by_type[kind] = {
                key: values[key]
                for key in ("count", "accuracy", "expected_level_mae")
                if key in values
            }
            by_type[kind]["temperature"] = temperatures.get(
                kind, temperatures["default"]
            )
        metrics[split] = by_type
    return {
        "path": path,
        "saved_at": report["saved_at"],
        "step": int(report["artifact_id"].rsplit("step-", 1)[1]),
        "splits": metrics,
    }


def last_training_step(path):
    # Read backwards: a long run normally needs just its last few log records.
    with path.open("rb") as stream:
        position = stream.seek(0, os.SEEK_END)
        pending = b""
        while position:
            length = min(position, 8192)
            position -= length
            stream.seek(position)
            lines = (stream.read(length) + pending).split(b"\n")
            pending = lines.pop(0) if position else b""
            for line in reversed(lines):
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if isinstance(event, dict) and event.get("event") == "train":
                    return {
                        k: event[k]
                        for k in (
                            "step",
                            "loss",
                            "questions_per_second",
                            "tokens_per_second",
                        )
                        if k in event
                    }
    return None


def inspect_run(directory):
    saved = read_definition(directory)
    checkpoints = checkpoint_directories(directory / "checkpoints")
    latest = checkpoints[-1] if checkpoints else None
    sharded = latest is not None and (latest / "shards").is_dir()
    required = ["training_state.pt"] if sharded else ["training_state.pt", HEAD_FILE]
    tuning = saved["training"]["backbone_tuning"]
    if tuning == "lora":
        required.extend(["adapter_config.json", "adapter_model.safetensors"])
    elif tuning == "full" and not sharded:
        required.append("backbone.safetensors")
    has_initial = True
    if saved["training"].get("lora_init", "default").startswith("pissa"):
        required.append(PISSA_CHECKSUM)
        has_initial = (directory / PISSA_INITIAL).is_file()
    exports = [
        directory / name
        for name in ("export", "export-int8")
        if (directory / name / "decision_config.json").is_file()
    ]
    paths = []
    latest_evaluation = None
    latest_time = None
    for path, report in saved_reports(directory, saved["run_id"]):
        paths.append(path)
        try:
            saved_at = datetime.fromisoformat(report["saved_at"])
            if saved_at.utcoffset() is not None and (
                latest_time is None or saved_at > latest_time
            ):
                latest_evaluation = latest_summary(path, report)
                latest_time = saved_at
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
    sizes = {}
    for view in saved["prepared"]:
        if view not in (*DATA_SPLITS, "train-evaluation"):
            raise ValueError(f"{directory}: unknown prepared view {view!r}")
        path = prepared_view_path(directory, saved, view)
        try:
            info = path.stat()
            sizes[view] = info.st_size if S_ISREG(info.st_mode) else None
        except FileNotFoundError:
            sizes[view] = None

    snapshotted = saved.get("snapshot_prepared", False)
    views_ready = None not in sizes.values()
    if not views_ready and not snapshotted:
        views_ready = all(
            Path(item["source"]).is_file() for item in saved["data"].values()
        )

    def log_path(name):
        return next(
            (
                str(path)
                for path in (directory / "logs" / name, directory / name)
                if path.is_file()
            ),
            None,
        )

    return {
        "directory": str(directory),
        "name": saved["name"],
        "version": saved["version"],
        "recipe": saved["model"],
        "step": int(latest.name[5:]) if latest else None,
        "checkpoint": str(latest) if latest else None,
        "resumable": latest is not None
        and has_initial
        and views_ready
        and (not sharded or complete_shards(latest / "shards"))
        and all((latest / name).is_file() for name in required),
        "export": str(exports[0]) if exports else None,
        "exports": [str(path) for path in exports],
        "train_log": log_path("train.log"),
        "metrics_file": log_path("metrics.jsonl"),
        "snapshot_prepared": snapshotted,
        "prepared_bytes": sizes,
        "reports": paths,
        "latest_evaluation": latest_evaluation,
    }


def discover_runs(root):
    if not root.is_dir():
        raise ValueError(f"run search directory does not exist: {root}")
    runs = []
    for current, directories, files in os.walk(root):
        directories[:] = [name for name in directories if not name.startswith(".")]
        if RUN_FILE in files:
            try:
                runs.append(inspect_run(Path(current)))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                print(f"Skipping {current}: {exc}", file=sys.stderr)
            else:
                directories.clear()
    return sorted(
        runs,
        key=lambda run: (
            Path(run["directory"]).parent,
            run["version"],
            run["directory"],
        ),
    )


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    listing = commands.add_parser("list", help="find run snapshots beneath a directory")
    listing.add_argument(
        "directory",
        type=Path,
        nargs="?",
        default=Path.cwd(),
        help="search root (default: current directory)",
    )
    show = commands.add_parser(
        "show",
        help="show checkpoints, prepared split sizes and the latest saved evaluation",
    )
    show.add_argument("directory", type=Path, help="run directory containing run.yaml")
    for command in (listing, show):
        command.add_argument(
            "--json", action="store_true", help="print machine-readable output"
        )
    args = parser.parse_args(argv)
    directory = args.directory.expanduser().resolve()
    try:
        result = (
            discover_runs(directory)
            if args.action == "list"
            else inspect_run(directory)
        )
        if args.action == "show" and result["metrics_file"]:
            result["last_training_step"] = last_training_step(
                Path(result["metrics_file"])
            )
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.action == "show":
        print_run_details(result)
    elif result:
        print("STEP  RESUME  EXPORT  REPORTS  RUN")
        for run in result:
            step = run["step"] if run["step"] is not None else "-"
            resume = "yes" if run["resumable"] else "no"
            export = "yes" if run["export"] else "no"
            print(
                f"{step!s:>4}  {resume:6}  {export:6}  {len(run['reports']):7}  {run['directory']}"
            )
    else:
        print(f"No training runs found under {directory}")


def print_run_details(result):
    for field, value in result.items():
        if field == "prepared_bytes":
            for view, size in value.items():
                print(
                    f"prepared   {view}: {size:,} bytes"
                    if size is not None
                    else f"prepared   {view}: missing"
                )
        elif field == "last_training_step" and value:
            print(
                "last training step   "
                + "  ".join(
                    f"{key}={v:.4g}" if isinstance(v, float) else f"{key}={v}"
                    for key, v in value.items()
                )
            )
        elif field == "latest_evaluation" and value:
            print(
                f"latest evaluation   {value['saved_at']}  step {value['step']}  {value['path']}"
            )
            for split, types in value["splits"].items():
                for kind, metrics in types.items():
                    summary = "  ".join(
                        f"{key}={v:.4g}" if isinstance(v, float) else f"{key}={v}"
                        for key, v in metrics.items()
                    )
                    print(f"  {split}/{kind}  {summary}")
        else:
            if field == "reports":
                value = ", ".join(value) or "-"
            print(f"{field:10} {value if value is not None else '-'}")
