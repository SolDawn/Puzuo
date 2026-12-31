"""Show the execution plan of a trusted recipe without starting training."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

from .diagnostics import print_diagnostics
from .terminal import fields, heading, location, section, table
from ..recipe.pipeline import overrides
from ..workflow import plan


def show(report):
    info = report["execution"]
    print(heading("Plan", report["name"]))
    print(fields("Recipe", location(report["model"])))
    print(fields("Output", location(report["output"])))
    print(fields("Fingerprint", info["fingerprint"][:16]))
    print(section("Assembly"))
    table(
        ("Field", "Implementation", "Source", "Code"),
        [
            (
                row["field"],
                row["id"].split("/", 1)[1],
                row["source"],
                row["sha256"][:10],
            )
            for row in info["parts"]
        ],
    )
    if graph := info["graph"].get("network"):
        print(section("Token graph"))
        for item in graph["inputs"]:
            print(fields(item["id"], item["source"], item["encoder"]))
        for node in graph["nodes"]:
            op = (
                "share " + node["share"]
                if "share" in node
                else node["block"]["name"]
                + " × "
                + str(node["repeat"])
                + (" (tied)" if node["tie"] else "")
            )
            print(fields(node["id"], ", ".join(node["from"]) + " → " + op))
        print(fields("Readout input", graph["output"]))
    print(section("Execution"))
    print(fields("Trainable", info["trainable"]))
    print(
        fields(
            "Attention",
            info["attention"],
            info["backend"],
            "shared prefix" if info["shared_prefix"] else "independent batches",
        )
    )
    if info["automatic"]:
        print(fields("Auto", ", ".join(info["automatic"])))
    for key, value in info["resources"].items():
        print(fields(key, value))
    for part in info["parts"]:
        if part["options"]:
            print(
                fields(part["field"], json.dumps(part["options"], ensure_ascii=False))
            )
    print(section("Next"))
    print(fields("Validate", f"puzuo check {location(report['model'])}"))
    print(fields("Estimate", f"puzuo analyze {location(report['model'])}"))


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--set", action="append", dest="settings", metavar="KEY=VALUE")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        with redirect_stdout(sys.stderr):
            report = plan(args.recipe, settings=overrides(args.settings))
    except ValueError as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif report["ok"]:
        show(report)
    if not report["ok"]:
        print_diagnostics(report, args.recipe, command="Plan")
        parser.exit(2)
