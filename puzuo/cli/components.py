"""Browse, validate, and maintain project components."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys

from jinja2 import Environment, StrictUndefined

from . import packs as pack_commands
from . import index as pack_index
from ..core import catalog
from ..core.discovery import ALL_GROUPS as GROUPS, available_components
from ..core.settings import QUESTION_LAYOUTS
from .discovery import add_discovery_commands, browse, print_listing
from ..core.component_manifest import (
    file_state,
    init_components,
    component_diff,
    component_status,
)


from ..core.kinds import COMPONENT_GROUPS

STARTERS = COMPONENT_GROUPS


def new_component(component_dir, kind, name, *, layout=None):
    if layout is not None and kind != "template":
        raise ValueError("--layout is only available for templates")
    name = catalog.component_name(name)
    group = STARTERS[kind]
    files = catalog.component_files(component_dir, group)
    if catalog.component_source(component_dir, group, name, files=files) is not None:
        raise ValueError(f"{group}/{name} already exists")
    if details := catalog.invalid_declaration_details(files):
        print(
            f"Warning: could not check all {group} declarations for duplicate names.\n{details}\n"
            "Run puzuo components check for details.",
            file=sys.stderr,
        )
    directory = component_dir / group
    stem = name
    if group in catalog.PYTHON_GROUPS:
        stem = name.replace("-", "_")
        cls = "".join(word.capitalize() for word in re.split(r"[-_]+", name))
        class_name = ("" if cls[:1].isalpha() else "Local") + cls + kind.capitalize()
        source = Path(__file__).resolve().parents[1] / "starters" / f"{kind}.py.jinja"
        if not source.is_file():
            from .conformance import starter

            content = starter(group, name, class_name)
        else:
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
    if not path.resolve().is_relative_to(component_dir.resolve()):
        raise ValueError(f"component path is outside {component_dir}: {path}")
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
        print(
            "Use puzuo components update --prune to remove unchanged copies marked removed-in-bundle."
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
    pack_commands.add_commands(commands)
    pack_index.add_commands(commands)
    docs = commands.add_parser("docs", help="generate a Markdown component reference")
    docs.add_argument("--lang", choices=("en", "zh"), default="en")
    docs.add_argument(
        "--bundled", action="store_true", help="include only shipped components"
    )
    packs = commands.add_parser(
        "packs",
        help="inspect installed component distributions without loading their code",
    )
    packs.add_argument("--json", action="store_true")
    test = commands.add_parser(
        "test",
        help="verify the interface and optionally compare resumed and uninterrupted training",
    )
    test.add_argument("kind", choices=STARTERS)
    test.add_argument("name")
    test.add_argument("--weights", type=Path)
    test.add_argument("--recipe", type=Path)
    test.add_argument("--device", default="cpu")
    test.add_argument("--json", action="store_true")
    listing = commands.add_parser(
        "list", help="list core choices and project components"
    )
    listing.add_argument("--kind", choices=GROUPS)
    add_discovery_commands(commands)
    checking = commands.add_parser(
        "check", help="validate heads, templates and label tables"
    )
    commands.add_parser("init", help="copy bundled components to the project root")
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
    for command in (listing, checking, update):
        command.add_argument(
            "--json", action="store_true", help="print machine-readable output"
        )
    args = parser.parse_args(argv)
    try:
        if args.command in pack_index.COMMANDS:
            return pack_index.command(args)
        if args.command in ("pack", "inspect", "install"):
            return pack_commands.command(args)
        if args.command == "docs":
            from .reference import documentation

            print(
                documentation(
                    catalog.active_component_dir(), args.lang, bundled=args.bundled
                ),
                end="",
            )
            return
        if args.command == "packs":
            from ..core.registry import Registry

            installed = Registry().packs
            if args.json:
                print(json.dumps(installed, indent=2))
            else:
                for name, pack in installed.items():
                    print(name, pack["package"], pack["version"], pack["path"])
                if not installed:
                    print("No installed component packs.")
            return
        component_dir = catalog.project_component_dir()
        if args.command == "init":
            init_components(component_dir, catalog.BUNDLED_COMPONENTS)
            print(f"Created component directory at {component_dir}")
            return
        if args.command in ("status", "update") and not component_dir.is_dir():
            raise ValueError(f"component directory does not exist: {component_dir}")
        if args.command in ("show", "compatible"):
            browse(parser, args, catalog.active_component_dir())
            return
        if args.command in ("list", "check"):
            component_dir = catalog.active_component_dir()
            print(f"Component directory: {component_dir}", file=sys.stderr)
        run_command(parser, args, component_dir)
    except (OSError, ValueError, ImportError) as exc:
        parser.error(str(exc))


def run_command(parser, args, component_dir):
    if args.command == "test":
        from .conformance import smoke

        result = smoke(
            STARTERS[args.kind], args.name, args.weights, args.recipe, args.device
        )
        print(
            json.dumps(result, indent=2)
            if args.json
            else "  ".join(f"{k} {v}" for k, v in result.items())
        )
    elif args.command == "new":
        if not component_dir.exists():
            init_components(component_dir, catalog.BUNDLED_COMPONENTS)
        path, name = new_component(
            component_dir, args.kind, args.name, layout=args.layout
        )
        print(f"Created {path}")
        from ..core.kinds import BY_GROUP

        slot = BY_GROUP[STARTERS[args.kind]]
        field = "tasks" if args.kind == "task" else slot.field
        example = f"[{name}]" if slot.multiple else name
        print(f"Select it in model.yaml with {field}: {example}")
        if args.layout == "joint":
            print("Set question_layout: joint in the same recipe.")
    elif args.command == "list":
        list_available_components(args, component_dir)
    elif args.command == "check":
        from ..core.component_check import check_components

        report = check_components(component_dir)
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
    rows = list(available_components(component_dir, args.kind))
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    else:
        print_listing(rows)
