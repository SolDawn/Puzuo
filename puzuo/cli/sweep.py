"""Search compatible recipes, schedule training and rank evaluated checkpoints."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import subprocess
import sys

from ..core.catalog import project_root
from ..sweeps.engine import (
    execute_sweep,
    export_winner,
    list_sweeps,
    resume_sweep,
    summary,
)
from ..sweeps.planning import plan_sweep
from .terminal import fields, heading, location, section, table


def describe(report):
    if isinstance(report, list):
        print(heading("Sweeps"))
        table(
            ["Name", "Completed", "Trials", "Directory"],
            [
                (
                    r["name"],
                    len(r["leaderboard"]),
                    len(r["trials"]),
                    location(r["directory"]),
                )
                for r in report
            ],
        )
        return
    print(heading("Sweep", report["name"]))
    print(fields("Directory", location(report["directory"])))
    print(
        fields(
            "Search",
            f"{report['total']} combinations",
            f"{len(report['rejected'])} excluded",
            f"{len(report['trials'])} selected",
        )
    )
    if "objective" in report:
        print(
            fields(
                "Rank by",
                report["objective"]["metric"],
                report["objective"]["mode"],
                report["split"],
            )
        )
    rows = []
    for t in sorted(report["trials"], key=lambda t: t.get("rank", float("inf"))):
        changes = ", ".join(f"{k}={v}" for k, v in t["changes"].items())
        rows.append(
            [
                t.get("rank"),
                t["id"],
                t.get("status", "planned"),
                format(t["score"], ".5f") if "score" in t else None,
                changes,
            ]
        )
    table(["Rank", "Trial", "State", "Score", "Settings"], rows)
    if report["rejected"]:
        print(section("Excluded"))
        for item in report["rejected"]:
            print(fields("Settings", item["changes"]))
            print(fields("Reason", item["reason"]))
    if report.get("best_recipe"):
        print(fields("Best recipe", location(report["best_recipe"])))
    if report.get("export"):
        print(fields("Export", location(report["export"])))


def run(args):
    if args.source == "list":
        return list_sweeps(args.directory or project_root() / "outputs/sweeps")
    if args.source in ("show", "resume", "export") and not args.directory:
        raise ValueError("pass a sweep directory")
    if args.source in ("show", "export"):
        result = summary(args.directory)
        if args.source == "export":
            result["export"] = export_winner(result)
        return result
    kwargs = dict(
        devices=args.devices,
        retries=args.retries,
        export_best=args.export_best,
        notify=lambda *v: print(fields("Trial", *v), file=sys.stderr, flush=True),
    )
    if args.source == "resume":
        return resume_sweep(args.directory, **kwargs)
    if args.directory:
        raise ValueError("pass one experiment file")
    plan = plan_sweep(args.source)
    if args.dry_run:
        return plan
    return execute_sweep(plan, **kwargs)


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("source", help="experiment YAML or list, show, resume, export")
    parser.add_argument("directory", nargs="?", type=Path)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate all combinations without training or writing a sweep",
    )
    parser.add_argument(
        "--devices", help="comma-separated device queue, e.g. cuda:0,cuda:1"
    )
    parser.add_argument("--retries", type=int)
    parser.add_argument("--export-best", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.dry_run and args.source in ("list", "show", "resume", "export"):
            parser.error("--dry-run requires an experiment file")
        with redirect_stdout(sys.stderr):
            report = run(args)
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            describe(report)
        if isinstance(report, dict) and (
            not report["trials"]
            or (
                args.source != "show"
                and any(t.get("status") == "failed" for t in report["trials"])
            )
        ):
            parser.exit(2)
    except KeyboardInterrupt:
        parser.exit(130, "Sweep interrupted. Use puzuo sweep resume DIRECTORY.\n")
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as exc:
        parser.error(str(exc))
