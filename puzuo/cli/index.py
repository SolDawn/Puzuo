"""Read local release lists. Never import or install code when browsing an index."""

import json
import os
from pathlib import Path
import re

from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import Version

from .. import __version__
from ..core import catalog
from ..core.registry import Registry
from .packs import inspect_wheel

BUNDLED = Path(__file__).resolve().parents[1] / "starters/index.json"
COMMANDS = {
    "index": "validate a local component pack index",
    "search": "search indexed packages, sources and components",
    "info": "show indexed releases and source pins for a package",
    "outdated": "compare installed packs with compatible indexed releases",
}


def index_path():
    return Path(os.getenv("PUZUO_INDEX", str(BUNDLED)))


def add_commands(commands):
    for name, help_text in COMMANDS.items():
        parser = commands.add_parser(name, help=help_text)
        parser.add_argument(
            "--index",
            type=Path,
            default=index_path(),
            help="JSON file, defaults to PUZUO_INDEX or the bundled example",
        )
        parser.add_argument("--json", action="store_true")
        if name == "search":
            parser.add_argument("query", nargs="?", default="")
        elif name == "info":
            parser.add_argument("package")
        elif name == "index":
            parser.add_argument(
                "--verify",
                action="store_true",
                help="also inspect each listed wheel against its SHA-256 and declared contents",
            )


def source_pins(entry):
    sources = entry["sources"]
    if not isinstance(sources, dict) or not sources:
        raise ValueError("sources must map pack names to component lists")
    pins = {}
    for source, parts in sources.items():
        catalog.component_name(source)
        if source in {"bundled", "project"} or not isinstance(parts, list) or not parts:
            raise ValueError(f"invalid source {source}")
        for part in parts:
            if not isinstance(part, str) or part in pins:
                raise ValueError(f"invalid or duplicate component {part}")
            group, _, name = part.partition("/")
            if group not in catalog.SUFFIXES:
                raise ValueError(f"unknown component group {group}")
            catalog.component_name(name)
            pins[part] = f"{source}=={entry['version']}"
    return pins


def checked_release(entry, root, verify):
    required = {"package", "version", "requires_puzuo", "summary", "sources"}
    if (
        not isinstance(entry, dict)
        or not required <= entry.keys()
        or entry.keys() - required - {"project", "wheel", "sha256"}
    ):
        raise ValueError(
            "expected package, version, requires_puzuo, summary and sources"
        )
    for field in entry.keys() - {"sources"}:
        value = entry[field]
        if not isinstance(value, str) or not value.strip() or not value.isprintable():
            raise ValueError(f"invalid {field}")
    package = canonicalize_name(entry["package"], validate=True)
    version = Version(entry["version"])
    compatible = __version__ in SpecifierSet(entry["requires_puzuo"])
    pins = source_pins(entry)
    if "wheel" in entry or "sha256" in entry:
        if not re.fullmatch(
            "[0-9a-fA-F]{64}", entry.get("sha256", "")
        ) or not entry.get("wheel", "").endswith(".whl"):
            raise ValueError("wheel and sha256 must be provided together")
        path = (root / entry["wheel"]).resolve()
        if Path(entry["wheel"]).is_absolute() or not path.is_relative_to(root):
            raise ValueError(
                "wheel must be relative to the index directory and stay within it"
            )
        if verify:
            inspected = inspect_wheel(path, entry["sha256"])
            if (
                canonicalize_name(inspected["package"]) != package
                or inspected["version"] != entry["version"]
                or inspected["sources"] != pins
            ):
                raise ValueError("package, version or sources differ from the wheel")
    elif not entry.get("project"):
        raise ValueError("expected a project location or wheel with sha256")
    return {**entry, "package": package, "compatible": compatible, "pins": pins}, (
        package,
        version,
    )


def load_index(path, *, verify=False):
    document = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(document, dict)
        or type(document.get("format")) is not int
        or document["format"] != 1
        or not isinstance(document.get("releases"), list)
    ):
        raise ValueError(f"{path}: expected format 1 and a releases list")
    releases = {}
    for i, entry in enumerate(document["releases"]):
        try:
            row, key = checked_release(entry, path.resolve().parent, verify)
            if key in releases:
                raise ValueError(f"duplicate release {key[0]} {key[1]}")
            releases[key] = row
        except ValueError as exc:
            raise ValueError(f"{path}: releases[{i}]: {exc}") from exc
    return sorted(releases.values(), key=lambda r: Version(r["version"]), reverse=True)


def select(rows, command, installed, *, query="", name=None):
    versions = {
        canonicalize_name(info["package"]): info["version"]
        for info in installed.values()
    }
    selected = {}
    for release in rows:
        package = release["package"]
        current = versions.get(package)
        row = {**release, "installed": current}
        if command == "outdated":
            version = Version(row["version"])
            if (
                not current
                or not row["compatible"]
                or version <= Version(current)
                or (version.is_prerelease and not Version(current).is_prerelease)
            ):
                continue
        if command == "info":
            if package == canonicalize_name(name):
                selected[package, row["version"]] = row
            continue
        if command == "search":
            fields = [package, row["summary"], *row["sources"], *row["pins"]]
            if not any(query.casefold() in field.casefold() for field in fields):
                continue
        if package not in selected or (
            row["compatible"] and not selected[package]["compatible"]
        ):
            selected[package] = row
    if not selected and command == "info":
        raise ValueError(f"{name} is absent from the local index")
    return sorted(selected.values(), key=lambda row: row["package"])


def command(args):
    releases = load_index(args.index, verify=getattr(args, "verify", False))
    if args.command == "index":
        wheels = sum("wheel" in row for row in releases)
        result = dict(
            releases=len(releases), wheels=wheels, verified=wheels if args.verify else 0
        )
        print(
            json.dumps(result)
            if args.json
            else f"{len(releases)} releases · {wheels} wheels · {result['verified']} verified"
        )
        return
    rows = select(
        releases,
        args.command,
        Registry().packs,
        query=getattr(args, "query", ""),
        name=getattr(args, "package", None),
    )
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return
    if not rows:
        print(
            "No compatible upgrades in this index."
            if args.command == "outdated"
            else "No matching packages."
        )
    for row in rows:
        status = "compatible" if row["compatible"] else "incompatible"
        before = f"{row['installed']} → " if row["installed"] else ""
        print(
            f"{row['package']}  {before}{row['version']}  ·  {status} with Puzuo {__version__}"
        )
        print(f"  {row['summary']}")
        for key, pin in row["pins"].items():
            print(f"  {key}  ·  {pin}")
        if args.command == "info":
            print(f"  Requires   puzuo{row['requires_puzuo']}")
            if "project" in row:
                print("  Project   ", row["project"])
            if "wheel" in row:
                print("  Wheel     ", args.index.parent / row["wheel"])
                print("  SHA-256   ", row["sha256"])
