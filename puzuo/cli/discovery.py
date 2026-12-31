"""Terminal views for component discovery and static compatibility checks."""

import json
from shutil import get_terminal_size
import sys
from textwrap import fill, indent

from ..core.discovery import GROUPS, ALL_GROUPS, available_components
from ..core.settings import ATTENTION_MODES, QUESTION_LAYOUTS
from ..recipe.formatting import recipe_yaml
from ..recipe.discovery import DISCOVERY_GROUPS, discover, EXTRA_FIELDS, MULTIPLE
from .terminal import fields, heading, location, section, styled


OPTIONS = {
    "readouts": "readout",
    "heads": "head",
    "templates": "template",
    "types": "type",
    "labels": "labels",
    "backbones": "backbone",
    "layout": "layout",
    "attention": "attention",
    "shared_prefix": "shared-prefix",
}


def add_discovery_commands(commands):
    show = commands.add_parser(
        "show", help="explain a component, its limits and a matching recipe fragment"
    )
    show.add_argument("name", help="public name or group/name, e.g. heads/linear")
    show.add_argument("--kind", choices=ALL_GROUPS, help="resolve an ambiguous name")
    compatible = commands.add_parser(
        "compatible", help="find combinations matching all selected components"
    )
    for group in GROUPS:
        if group == "types":
            compatible.add_argument(
                "--type",
                action="append",
                dest="types",
                help="required question type (repeat to combine)",
            )
        else:
            compatible.add_argument("--" + OPTIONS[group], dest=group, metavar="NAME")
    compatible.add_argument(
        "--with",
        action="append",
        dest="extras",
        default=[],
        metavar="GROUP/NAME",
        help="require a pipeline component, e.g. losses/focal (repeatable)",
    )
    compatible.add_argument("--layout", choices=QUESTION_LAYOUTS)
    compatible.add_argument("--attention", choices=ATTENTION_MODES)
    compatible.add_argument(
        "--shared-prefix",
        action="store_true",
        help="require shared-prefix training support",
    )
    for command in (show, compatible):
        command.add_argument(
            "--json", action="store_true", help="print a machine-readable report"
        )


def selection_from_args(args, rows):
    if args.command == "compatible":
        selected = {key: getattr(args, key) for key in OPTIONS if getattr(args, key)}
        for value in args.extras:
            group, _, name = value.partition("/")
            if group not in EXTRA_FIELDS or not name:
                raise ValueError(
                    f"Expected GROUP/NAME for a pipeline component, got {value}"
                )
            if group in MULTIPLE and name not in selected.get(group, []):
                selected.setdefault(group, []).append(name)
            elif group in selected:
                raise ValueError(f"Duplicate selection: {value}")
            else:
                selected[group] = name
        if not selected:
            raise ValueError(
                "Select at least one component or constraint, e.g. --readout candidate-last"
            )
        if args.types and len(args.types) != len(set(args.types)):
            raise ValueError("Use each --type only once")
        return selected
    kind, name = args.kind, args.name
    if "/" in name:
        prefix, name = name.split("/", 1)
        if prefix not in ALL_GROUPS or (kind and prefix != kind):
            raise ValueError(
                f"Invalid or conflicting group {prefix!r}. Choose from {', '.join(GROUPS)}"
            )
        kind = "types" if prefix == "tasks" else prefix
    if kind == "tasks":
        kind = "types"
    groups = {
        row["group"]
        for row in rows
        if row["name"] == name and kind in (None, row["group"])
    }
    if not groups:
        raise ValueError(f"Unknown component {args.name!r}. Run puzuo components list")
    # Preserve unqualified model slot names when a pipeline extension reuses one.
    if len(groups.intersection(GROUPS)) == 1:
        groups.intersection_update(GROUPS)
    if len(groups) > 1:
        choices = ", ".join(f"{group}/{name}" for group in sorted(groups))
        raise ValueError(f"Ambiguous component. Choose one of {choices}")
    group = groups.pop()
    return {group: [name] if group == "types" else name}


def browse(parser, args, component_dir):
    rows = list(available_components(component_dir))
    selection = selection_from_args(args, rows)
    report = discover(rows, selection, explain=DISCOVERY_GROUPS)
    if args.command == "show" and not selection.keys() <= set(GROUPS):
        # Keep metadata at the top level for tools consuming pipeline declarations.
        report = {**report["components"][0], **report}
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print_report(report)
    if not report["ok"]:
        parser.exit(2)


def print_listing(rows):
    print(heading("Components"))
    for group in ALL_GROUPS:
        entries = [row for row in rows if row["group"] == group]
        if not entries:
            continue
        print(section(group.capitalize()))
        for row in entries:
            if "error" in row:
                print(f"  [invalid] {row['path']} ({row['error']})")
                continue
            name = row["name"]
            if group == "templates" and name != row["question_layout"]:
                name += f" ({row['question_layout']})"
            wrapped(name, row.get("description") or row["unresolved"], column=26)
            if row["path"]:
                version = (
                    f"v{row['interface_version']}  " if row["interface_version"] else ""
                )
                path = location(row["path"]) if sys.stdout.isatty() else row["path"]
                print(styled(f"    {version}{path}", "2"))
    print("\n  Inspect a component with puzuo components show NAME")


def wrapped(label, value, column=16):
    width = max(32, min(get_terminal_size().columns, 100))
    prefix = f"  {label}".ljust(column)
    if label and (len(prefix) > width - 20 or len(prefix) == len(label) + 2):
        print("  " + label)
        prefix = "    "
    print(
        fill(
            value,
            width=width,
            initial_indent=prefix,
            subsequent_indent=" " * len(prefix),
            break_on_hyphens=False,
            break_long_words=False,
        )
    )


def print_matches(report):
    print(section("Compatible choices"))
    if sum(len(values) > 1 for values in report["compatible"].values()) > 1:
        print(
            "  Each option fits your selection. Add flags to narrow the combinations.\n"
        )
    for key, names in report["compatible"].items():
        if key not in report["selection"]:
            wrapped(key.capitalize(), ", ".join(names))
    if report.get("unavailable"):
        print(section("Unavailable choices"))
        for key, blocked in report["unavailable"].items():
            for name, reason in blocked.items():
                wrapped(f"{key}/{name}", reason, column=28)
    print(section(f"Recipe fragment  /  {report['example_backbone']} example"))
    print(
        indent(
            recipe_yaml(
                report["example"],
                default_flow_style=None,
            ).rstrip(),
            "  ",
        )
    )


def print_components(report):
    for row in report["components"]:
        print(section(f"{row['group']}/{row['name']}"))
        if desc := row.get("description"):
            wrapped("", desc, column=2)
        if row["path"]:
            print(fields("File", location(row["path"])))
        if row.get("parameters"):
            wrapped(
                "Parameters",
                ", ".join(
                    key + ("*" if p.get("required") else "")
                    for key, p in row["parameters"].items()
                ),
            )
        if row.get("requires"):
            wrapped("Requires", ", ".join(row["requires"]))


def print_report(report):
    print(
        heading(
            "Components",
            styled("Static match", "1;32")
            if report["ok"]
            else styled("No compatible combination", "1;31"),
        )
    )
    selection = report["selection"]
    for key in ("layout", "attention", "shared_prefix"):
        if key in selection:
            print(
                fields(
                    OPTIONS[key].capitalize(),
                    "required" if key == "shared_prefix" else selection[key],
                )
            )
    for message in report["conflicts"]:
        wrapped("Conflict", message)
    print_components(report)
    if report["limitations"]:
        print(section("Limits"))
        for note in report["limitations"]:
            wrapped("-", note, column=4)
    if report["ok"]:
        print_matches(report)
    if report["issues"]:
        print(section("Excluded from matching"))
        for row in report["issues"]:
            wrapped(row["name"] or "Invalid", row.get("error") or row["unresolved"])
    print("\n  Verify the final combination with puzuo check MODEL.yaml.")
