"""List training runs and inspect their saved artifacts without loading weights."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
from stat import S_ISREG

from ..artifacts import HEAD_FILE, PISSA_CHECKSUM, PISSA_INITIAL
from ..cli.terminal import (
    fields,
    heading,
    location,
    memory,
    metric_table,
    quantity,
    section,
    table,
)
from ..formats import RUN_FILE
from ..recipe.configuration import DATA_SPLITS
from .checkpoints import checkpoint_directories, complete_shards
from .library import annotate, observations, query_runs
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
                for key in ("count", "accuracy", "nll", "brier", "expected_level_mae")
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


def last_event(path, kind=None):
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
                if isinstance(event, dict) and isinstance(event.get("event"), str):
                    if kind is None or event["event"] == kind:
                        return event
    return None


def last_training_step(path):
    event = last_event(path, "train")
    if event is None:
        return None
    return {
        k: event[k]
        for k in ("step", "loss", "questions_per_second", "tokens_per_second")
        if k in event
    }


def checkpoint_files_present(directory):
    """Quick structural check. Resume verifies the hashes before loading."""
    from .storage import read_json

    try:
        files = read_json(directory / "checksums.json")
        return (
            isinstance(files, dict)
            and HEAD_FILE in files
            and "training_state.pt" in files
            and all(
                not Path(name).is_absolute()
                and ".." not in Path(name).parts
                and (directory / name).is_file()
                for name in files
            )
        )
    except (ValueError, OSError):
        return False


def inspect_run(directory):
    saved = read_definition(directory)
    checkpoints = checkpoint_directories(directory / "checkpoints")
    latest = checkpoints[-1] if checkpoints else None
    sharded = latest is not None and (latest / "shards").is_dir()
    required = ["training_state.pt"]
    if latest and not sharded:
        required.append(HEAD_FILE)
    has_initial = True
    if saved["training"].get("lora_init", "default").startswith("pissa"):
        required.append(PISSA_CHECKSUM)
        has_initial = (directory / PISSA_INITIAL).is_file()
    exports = [
        directory / name
        for name in dict.fromkeys(
            [
                "export",
                "export-int8",
                *sorted(
                    p.name for p in directory.glob("export-*") if not p.is_symlink()
                ),
            ]
        )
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
            all(Path(part["source"]).is_file() for part in item.get("files", [item]))
            for item in saved["data"].values()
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

    from .health import run_health

    details = observations(directory, saved, log_path, last_event)
    beat = run_health(directory)
    if beat:
        details["status"] = "Running" if beat["alive"] else "Interrupted"
    return {
        **details,
        "heartbeat": beat,
        "directory": str(directory),
        "name": details.get("display_name", saved["name"]),
        "version": saved["version"],
        "recipe": saved["model"],
        "step": int(latest.name[5:]) if latest else None,
        "checkpoint": str(latest) if latest else None,
        "resumable": latest is not None
        and has_initial
        and views_ready
        and (
            complete_shards(latest / "shards")
            if sharded
            else checkpoint_files_present(latest)
        )
        and all((latest / name).is_file() for name in required),
        "export": str(exports[0]) if exports else None,
        "exports": [str(path) for path in exports],
        "train_log": log_path("train.log"),
        "metrics_file": log_path("metrics.jsonl"),
        "events_file": log_path("events.jsonl"),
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
    from . import maintenance

    maintenance.commands(commands)
    listing = commands.add_parser("list", help="find run snapshots beneath a directory")
    listing.add_argument(
        "directory",
        type=Path,
        nargs="?",
        default=Path.cwd(),
        help="search root (default: current directory)",
    )
    listing.add_argument("--search", default="")
    listing.add_argument("--status")
    listing.add_argument("--tag", action="append", default=[])
    listing.add_argument(
        "--sort",
        choices=(
            "path",
            "name",
            "step",
            "created_at",
            "best",
            "duration",
            "throughput",
        ),
        default="path",
    )
    listing.add_argument("--desc", action="store_true")
    tag = commands.add_parser(
        "tag", help="edit tags and notes without changing the run snapshot"
    )
    tag.add_argument("directory", type=Path)
    tag.add_argument("tags", nargs="*")
    tag.add_argument("--remove", action="append", default=[])
    tag.add_argument("--note")
    tag.add_argument("--replace", action="store_true")
    for action in ("compare", "report"):
        command = commands.add_parser(action, help="compare runs or export a report")
        command.add_argument("directories", type=Path, nargs="+")
        command.add_argument("--split", default="validation")
        command.add_argument("--output", type=Path)
        command.add_argument("--format", choices=("json", "csv", "md", "markdown"))
        command.add_argument("--json", action="store_true")
    show = commands.add_parser(
        "show",
        help="show checkpoints, prepared split sizes and the latest saved evaluation",
    )
    show.add_argument("directory", type=Path, help="run directory containing run.yaml")
    for command in (listing, show, tag):
        command.add_argument(
            "--json", action="store_true", help="print machine-readable output"
        )
    args = parser.parse_args(argv)
    try:
        if args.action in maintenance.ACTIONS:
            return maintenance.execute(args)
        if args.action in ("compare", "report"):
            return compare_command(args)
        directory = args.directory.expanduser().resolve()
        if args.action == "tag":
            entry = annotate(
                directory,
                tags=args.tags,
                remove=args.remove,
                note=args.note,
                replace=args.replace,
            )
            print(
                json.dumps(entry, ensure_ascii=False)
                if args.json
                else heading("Tags", location(directory))
                + "\n"
                + fields("Tags", ", ".join(entry["tags"]))
                + "\n"
                + fields("Note", entry["note"])
            )
            return
        if args.action == "list":
            result = query_runs(
                discover_runs(directory),
                search=args.search,
                status=args.status,
                tags=args.tag,
                sort=args.sort,
                descending=args.desc,
            )
        else:
            result = inspect_run(directory)
            if result["metrics_file"]:
                result["last_training_step"] = last_training_step(
                    Path(result["metrics_file"])
                )
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.action == "show":
        print_run_details(result)
    else:
        print_runs(directory, result)


def compare_command(args):
    from .comparison import compare_runs, display, report_text, save_report

    if args.action == "compare" and len(args.directories) < 2:
        raise ValueError("compare requires at least two runs")
    report = compare_runs(args.directories, args.split)
    fmt = "json" if args.json else args.format
    if args.output:
        save_report(
            report, args.output, fmt or args.output.suffix.lstrip(".").lower() or "json"
        )
        print(args.output)
    elif fmt or args.action == "report":
        print(report_text(report, fmt or "markdown"), end="")
    else:
        display(report)


def print_runs(directory, runs):
    print(heading("Runs", quantity(len(runs), "run")))
    print(fields("Directory", directory))
    if not runs:
        print("\n  No training runs found. Search the directory containing run.yaml.")
        return
    print()
    table(
        ["Run", "Status", "Step", "Resume", "Exports", "Reports", "Tags"],
        [
            (
                Path(run["directory"]).relative_to(directory),
                run["status"],
                run["step"],
                "yes" if run["resumable"] else "no",
                len(run["exports"]),
                len(run["reports"]),
                ", ".join(run["tags"]) or "-",
            )
            for run in runs
        ],
        numeric=("Step", "Exports", "Reports"),
    )


def print_run_details(run):
    print(heading("Runs", f"{run['name']} v{run['version']}"))
    print(fields("Directory", location(run["directory"])))
    print(fields("Recipe", location(run["recipe"])))
    print(
        fields(
            "Status",
            run["status"],
            "resumable" if run["resumable"] else "no resume checkpoint",
        )
    )
    if run["tags"]:
        print(fields("Tags", ", ".join(run["tags"])))
    if run["note"]:
        print(fields("Note", run["note"]))
    if best := run["best"]:
        print(fields("Best", best["metric"], best["value"], f"step {best['step']}"))
    if last := run.get("last_training_step"):
        values = [
            format(last[k], fmt) + suffix
            for k, fmt, suffix in [
                ("loss", ".5f", " loss"),
                ("questions_per_second", ".2f", " q/s"),
                ("tokens_per_second", ",.0f", " tok/s"),
            ]
            if isinstance(last.get(k), (float, int))
        ]
        print(fields("Last step", last.get("step"), *values))
    print(section("Artifacts"))
    print(
        fields(
            "Checkpoint", location(run["checkpoint"]) if run["checkpoint"] else "none"
        )
    )
    for path in run["exports"]:
        print(fields("Export", location(path)))
    for key, label in [
        ("train_log", "Log"),
        ("metrics_file", "Metrics"),
        ("events_file", "Events"),
    ]:
        if run[key]:
            print(fields(label, location(run[key])))
    if run["reports"]:
        print(fields("Reports", len(run["reports"])))
    if run["prepared_bytes"]:
        print(
            section(
                "Prepared data  /  "
                + ("snapshot" if run["snapshot_prepared"] else "shared cache")
            )
        )
        for name, size in run["prepared_bytes"].items():
            print(fields(name, memory(size) if size is not None else "missing"))
    if saved := run["latest_evaluation"]:
        print(section(f"Latest evaluation  /  step {saved['step']}"))
        print(fields("Report", location(saved["path"])))
        print(fields("Saved", saved["saved_at"]))
        for split, metrics in saved["splits"].items():
            print(section(split))
            metric_table(metrics)
