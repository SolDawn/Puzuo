"""Browse, validate, and maintain project components."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import shlex
import sys

from jinja2 import Environment, StrictUndefined

from .. import __version__
from ..core import catalog
from ..core.backbones import BUILTINS
from ..core.settings import QUESTION_LAYOUTS
from ..core.tasks import CORE_TASKS
from ..core.component_manifest import (
    file_state,
    init_components,
    component_diff,
    component_status,
)


STARTERS = {
    "head": "heads",
    "readout": "readouts",
    "template": "templates",
    "labels": "labels",
}


def new_component(component_dir, kind, name, *, layout=None):
    if layout is not None and kind != "template":
        raise ValueError("--layout is only available for templates")
    name = catalog.component_name(name)
    group = STARTERS[kind]
    files = catalog.component_files(component_dir, group)
    if catalog.component_source(component_dir, group, name, files=files) is not None:
        raise ValueError(f"{group}/{name} already exists")
    if details := catalog.invalid_declaration_details(files):
        directory = shlex.quote(str(component_dir))
        print(
            f"Warning: could not check all {group} declarations for duplicate names.\n{details}\n"
            f"Run puzuo components check --dir {directory} for details.",
            file=sys.stderr,
        )
    directory = component_dir / group
    stem = name
    if group in catalog.PYTHON_GROUPS:
        stem = name.replace("-", "_")
        cls = "".join(word.capitalize() for word in re.split(r"[-_]+", name))
        class_name = ("" if cls[:1].isalpha() else "Local") + cls + kind.capitalize()
        source = Path(__file__).resolve().parents[1] / "starters" / f"{kind}.py.jinja"
        env = Environment(undefined=StrictUndefined, keep_trailing_newline=True)
        content = env.from_string(source.read_text(encoding="utf-8")).render(
            name=name, class_name=class_name
        )
    else:
        starter_name = "standard"
        if kind == "template":
            layout = layout or "independent"
            directory /= layout
            starter_name = layout
        starter = catalog.component_file(
            catalog.BUNDLED_COMPONENTS, group, starter_name, "starter"
        )
        if kind == "template":
            content = re.sub(
                r"(?m)^name:.*$",
                f"name: {json.dumps(name)}",
                starter.read_text(encoding="utf-8"),
                count=1,
            )
        else:
            document = catalog.json_component(starter)
            document["name"] = name
            content = json.dumps(document, indent=2) + "\n"
    path = directory / (stem + catalog.SUFFIXES[group])
    if (
        file_state(component_dir, path.relative_to(component_dir).as_posix())[0]
        != "missing"
    ):
        raise ValueError(f"component path already exists or is blocked: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(content)
    return path, name


def print_status(report):
    print(f"Component directory: {report['directory']}")
    print(f"Recorded release: {report['source_version'] or 'untracked'}")
    print(f"Bundled release: {report['bundled_version']}")
    renames = report["renames"]
    renamed_paths = {rename[key] for rename in renames for key in ("from", "to")}
    for rename in renames:
        names = ", ".join(rename["components"])
        print(f"{'renamed-local':<20} {rename['from']} -> {rename['to']} ({names})")
    moved_sources = set()
    for name, component in report["components"].items():
        before, after = component["baseline_source"], component["bundled_source"]
        if (
            before
            and after
            and before != after
            and component["status"] in {"move-available", "conflict"}
        ):
            print(f"{component['status']:<20} {name} ({before} -> {after})")
            moved_sources.update((before, after))
        elif (
            component["status"] == "conflict"
            and after is not None
            and len(component["local_sources"]) == 1
        ):
            (local,) = component["local_sources"]
            if local != after:
                print(f"{'conflict':<20} {name} (bundled {after}, local {local})")
                moved_sources.update((after, local))
    changed = [
        entry
        for entry in report["files"]
        if entry["status"] != "up-to-date"
        and entry["path"] not in renamed_paths | moved_sources
    ]
    for entry in changed:
        status = (
            "removed-in-bundle"
            if entry["status"] == "removed-upstream"
            else entry["status"]
        )
        print(f"{status:<20} {entry['path']}")
    if not changed and not renames and not moved_sources:
        print("Project component directory matches the bundled files.")
    elif any(entry["status"] == "removed-upstream" for entry in changed):
        directory = shlex.quote(report["directory"])
        print(
            f"Use puzuo components update --prune --dir {directory} to remove unchanged copies marked removed-in-bundle."
        )


def print_update(report):
    paths = defaultdict(list)
    for entry in report["files"]:
        paths[entry["status"]].append(entry["path"])
    for status, label in (
        ("updated", "Updated {count} file{plural}"),
        ("added", "Added {count} new bundled file{plural}"),
        ("moved", "Changed {count} file{plural} during component moves"),
        ("pruned", "Pruned {count} obsolete bundled file{plural}"),
        ("modified-locally", "Kept {count} locally modified file{plural}"),
        ("deleted-locally", "Kept {count} local deletion{plural}"),
        ("removed-upstream", "Removed in bundle: {count} (left as is locally)"),
        ("conflict", "Conflicts requiring review: {count} (left untouched)"),
    ):
        count = len(paths[status])
        if count or status in {"updated", "added"}:
            print(label.format(count=count, plural="" if count == 1 else "s"))
        for path in paths[status]:
            print(f"  {path}")


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser(
        "list", help="list supported question types, backbones and available components"
    )
    listing.add_argument(
        "--kind", choices=sorted((*catalog.SUFFIXES, "types", "backbones"))
    )
    checking = commands.add_parser(
        "check", help="validate heads, readouts, templates and label tables"
    )
    init = commands.add_parser(
        "init", help="copy the bundled components to a new project directory"
    )
    status = commands.add_parser(
        "status",
        help="compare a project component directory with its baseline and the bundled components",
    )
    update = commands.add_parser(
        "update", help="sync unmodified components with the bundled components"
    )
    update.add_argument(
        "--prune",
        action="store_true",
        help="delete unchanged local copies removed from the bundle",
    )
    status_output = status.add_mutually_exclusive_group()
    status_output.add_argument(
        "--diff",
        action="store_true",
        help="show file differences from the bundled components",
    )
    status_output.add_argument(
        "--json", action="store_true", help="print machine-readable output"
    )
    new = commands.add_parser("new", help="create a component from a starter")
    new.add_argument("kind", choices=STARTERS)
    new.add_argument("name")
    new.add_argument(
        "--layout",
        choices=QUESTION_LAYOUTS,
        help="template layout (default: independent)",
    )
    nearest = catalog.default_component_dir()
    for command in (init, listing, checking, status, update, new):
        default = Path("./components")
        default_label = "./components"
        if command in (listing, checking):
            default_label = "nearest components directory starting at the working directory, otherwise bundled"
            default = nearest
        elif command is not init:
            default_label = (
                "nearest project components directory, otherwise ./components"
            )
            if nearest != catalog.BUNDLED_COMPONENTS:
                default = nearest
        command.add_argument(
            "--dir",
            type=Path,
            default=default,
            help=f"component directory (default: {default_label})",
        )
    for command in (listing, checking):
        command.add_argument(
            "--mode",
            choices=("overlay", "standalone"),
            help="component resolution mode",
        )
    for command in (listing, checking, update):
        command.add_argument(
            "--json", action="store_true", help="print machine-readable output"
        )
    args = parser.parse_args(argv)
    try:
        if args.command == "init":
            init_components(args.dir, catalog.BUNDLED_COMPONENTS)
            print(f"Created component directory at {args.dir}")
            return
        component_dir = args.dir.expanduser().resolve()
        if not component_dir.is_dir() and (
            args.command != "new" or component_dir.exists()
        ):
            raise ValueError(f"component directory does not exist: {component_dir}")
        if args.command in ("list", "check"):
            print(f"Component directory: {component_dir}", file=sys.stderr)
        run_command(parser, args, component_dir)
    except (OSError, ValueError, ImportError) as exc:
        parser.error(str(exc))


def run_command(parser, args, component_dir):
    if args.command == "new":
        path, name = new_component(
            component_dir, args.kind, args.name, layout=args.layout
        )
        print(f"Created {path}")
        print(f"Select it in model.yaml with {args.kind}: {name}")
        if args.layout == "joint":
            print("Set question_layout: joint in the same recipe.")
    elif args.command == "list":
        list_available_components(args, component_dir)
    elif args.command == "check":
        from ..core.component_check import check_components

        report = check_components(component_dir, mode=args.mode)
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            total = report["checked"]
            failed = len(report["issues"])
            print(
                f"Checked {total - failed}/{total} components; {failed} failed"
                if failed
                else f"Checked {total} components"
            )
            print(f"Component groups: {', '.join(report['groups'])}")
            for issue in report["issues"]:
                print(f"{issue['path']}: {issue['message']}")
        if not report["ok"]:
            parser.exit(2)
    else:
        update = args.command == "update"
        report = component_status(
            component_dir,
            catalog.BUNDLED_COMPONENTS,
            update=update,
            prune=update and args.prune,
        )
        if args.command == "status" and args.diff:
            for line in component_diff(
                component_dir, catalog.BUNDLED_COMPONENTS, report
            ):
                print(line)
        elif args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        elif update:
            print_update(report)
        else:
            print_status(report)
        if update and any(entry["status"] == "conflict" for entry in report["files"]):
            parser.exit(2)


def list_available_components(args, component_dir):
    groups = [group for group in sorted(catalog.SUFFIXES) if args.kind in (None, group)]
    records = list(catalog.list_components(component_dir, groups, args.mode))
    core = []
    if args.kind in (None, "types"):
        core.extend(
            {
                "source": "core",
                "group": "types",
                "name": name,
                "interface_version": None,
                "path": None,
            }
            for name in CORE_TASKS
        )
    if args.kind in (None, "backbones"):
        core.extend(
            {
                "source": "core",
                "group": "backbones",
                "name": name,
                "interface_version": None,
                "path": None,
                "attention_modes": list(adapter.attention_modes),
            }
            for name, adapter in sorted(BUILTINS.items())
        )
    if args.json:
        print(json.dumps(core + records, ensure_ascii=False, indent=2))
    else:
        if core:
            print("Framework support")
            for item in core:
                modes = ", ".join(item.get("attention_modes", []))
                print(f"{item['group']:<10} {item['name']:<20} {modes}".rstrip())
        if not records:
            return
        source_width = len(f"[builtin {__version__}]")
        print(
            f"{'Group':<10} {'Component':<33} {'Interface':<10} {'Source':<{source_width}} Path"
        )
        for row in records:
            version = (
                row["interface_version"]
                if row["interface_version"] is not None
                else "-"
            )
            source = (
                f"[builtin {__version__}]"
                if row["source"] == "builtin"
                else f"[{row['source']}]"
            )
            name, path = row["name"], row["path"]
            if "question_layout" in row:
                name = f"{name} ({row['question_layout']})"
            if "error" in row:
                name, path = name or "[invalid]", f"{path} ({row['error']})"
            print(
                f"{row['group']:<10} {name:<33} {version!s:<10} {source:<{source_width}} {path}"
            )
