"""Build and inspect ordinary component wheels before an explicit local installation."""

import argparse
import configparser
from email.parser import BytesParser
import json
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import yaml
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.tags import sys_tags
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

from ..core import catalog
from ..core.extensions import check_interface_version
from ..core.registry import Registry, check_version, dependency_versions, metadata
from ..recipe.configuration import file_sha256


def add_commands(commands):
    build = commands.add_parser(
        "pack", help="build a trusted component project as a local wheel"
    )
    build.add_argument("project", type=Path)
    build.add_argument("--output", type=Path, default=Path("dist"))
    inspect = commands.add_parser(
        "inspect", help="check a component wheel without importing it"
    )
    install = commands.add_parser(
        "install",
        help="install a trusted local component wheel without fetching dependencies",
    )
    for cmd in (inspect, install):
        cmd.add_argument("wheel", type=Path)
        cmd.add_argument(
            "--sha256", required=cmd is install, help="expected wheel digest"
        )
    for cmd in (build, inspect, install):
        cmd.add_argument("--json", action="store_true")


def dependencies(info):
    python = info.get("Requires-Python", "")
    if python and platform.python_version() not in SpecifierSet(python):
        raise ValueError(f"Wheel requires Python {python}")
    result = {}
    for entry in info.get_all("Requires-Dist", []):
        req = Requirement(entry)
        if req.marker and not req.marker.evaluate({"extra": ""}):
            continue
        if req.url or req.extras:
            raise ValueError(
                f"Cannot verify optional extras or direct references offline: {req}"
            )
        if canonicalize_name(req.name) == "puzuo":
            check_version(str(req.specifier), info["Name"])
        else:
            result.update(dependency_versions([req.name + str(req.specifier)]))
    return result


class EntryPoints(configparser.ConfigParser):
    def optionxform(self, optionstr: str) -> str:
        return optionstr


def wheel_info(archive, filename):
    package, release, _, tags = parse_wheel_filename(filename)
    if tags.isdisjoint(sys_tags()):
        raise ValueError("Wheel is incompatible with this Python or platform")
    if len(set(archive.namelist())) != len(archive.namelist()):
        raise ValueError("Duplicate wheel paths")
    paths = [
        name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
    ]
    if len(paths) != 1:
        raise ValueError("Expected one wheel METADATA file")
    info = BytesParser().parsebytes(archive.read(paths[0]))
    if (
        not info["Name"]
        or not info["Version"]
        or canonicalize_name(info["Name"]) != package
        or Version(info["Version"]) != release
    ):
        raise ValueError("Wheel name or version differs from METADATA")
    path = paths[0].removesuffix("METADATA") + "entry_points.txt"
    entries = EntryPoints(interpolation=None)
    if path in archive.namelist():
        entries.read_string(archive.read(path).decode())
    if "puzuo.components" not in entries or not entries["puzuo.components"]:
        raise ValueError("Wheel has no puzuo.components entry point")
    return info, entries["puzuo.components"]


def declarations(root):
    parts = {}
    for group in catalog.SUFFIXES:
        for file in catalog.component_files(root, group):
            if file.error:
                raise ValueError(f"{file.path.name}: {file.error}")
            for name in file.declarations:
                key = f"{group}/{name}"
                if key in parts:
                    raise ValueError(f"Duplicate component {key}")
                row = metadata(file, name)
                if group in catalog.PYTHON_GROUPS:
                    check_interface_version(row.get("interface_version"), group, key)
                    check_version(row.get("requires_puzuo"), key)
                parts[key] = dict(
                    version=row["version"],
                    interface_version=row.get("interface_version"),
                    requires_puzuo=row.get("requires_puzuo"),
                    dependencies=dependency_versions(row["dependencies"]),
                )
    if not parts:
        raise ValueError(
            f"No components in {root.name}. Include component files in wheel package data."
        )
    return parts


def read_pack(archive, root, source, module, package):
    catalog.component_name(source)
    if source in {"bundled", "project"} or not all(
        s.isidentifier() for s in module.split(".")
    ):
        raise ValueError(f"Invalid component source {source} = {module}")
    installed = Registry().packs.get(source)
    if installed and canonicalize_name(installed["package"]) != canonicalize_name(
        package
    ):
        raise ValueError(f"Source {source} already belongs to {installed['package']}")
    prefix = module.replace(".", "/") + "/"
    for member in archive.infolist():
        if not member.filename.startswith(prefix) or member.is_dir():
            continue
        path = root / catalog.relative_file(member.filename[len(prefix) :])
        if path.parts[len(root.parts)] not in catalog.SUFFIXES:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream, archive.open(member) as content:
            shutil.copyfileobj(content, stream)
    return declarations(root)


def inspect_wheel(wheel, expected=None):
    digest = file_sha256(wheel)
    if expected is not None and digest != expected.lower():
        raise ValueError(f"SHA-256 mismatch for {wheel.name}")
    try:
        with ZipFile(wheel) as archive, TemporaryDirectory() as temp:
            if (
                sum(member.file_size for member in archive.infolist())
                > 128 * 1024 * 1024
            ):
                raise ValueError(
                    "Component wheels must expand to at most 128 MiB for local inspection"
                )
            info, entries = wheel_info(archive, wheel.name)
            report = dict(
                wheel=str(wheel),
                sha256=digest,
                package=info["Name"],
                version=info["Version"],
                dependencies=dependencies(info),
                packs={},
                sources={},
            )
            for name, module in entries.items():
                parts = read_pack(
                    archive, Path(temp) / name, name, module, info["Name"]
                )
                report["packs"][name] = parts
                for key in parts:
                    if key in report["sources"]:
                        raise ValueError(f"Ambiguous sources for {key} in this wheel")
                    report["sources"][key] = f"{name}=={info['Version']}"
            return report
    except (BadZipFile, configparser.Error, RuntimeError, TypeError) as exc:
        raise ValueError(f"Invalid component wheel: {exc}") from exc


def run(*args):
    result = subprocess.run(
        [sys.executable, "-m", *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if result.returncode:
        raise ValueError(
            f"{args[0]} failed with exit code {result.returncode}\n{result.stdout[-3000:]}"
        )


def build_pack(project, output):
    if not (project / "pyproject.toml").is_file():
        raise ValueError("Expected a component project containing pyproject.toml")
    with TemporaryDirectory() as temp:
        source = Path(temp) / "project"
        shutil.copytree(
            project,
            source,
            ignore=shutil.ignore_patterns(
                ".git", "build", "dist", "*.egg-info", "__pycache__", ".venv"
            ),
        )
        run("build", "--wheel", "--no-isolation", str(source))
        (wheel,) = (source / "dist").glob("*.whl")
        report = inspect_wheel(wheel)
        output.mkdir(parents=True, exist_ok=True)
        dest = output / wheel.name
        with dest.open("xb") as stream, wheel.open("rb") as content:
            shutil.copyfileobj(content, stream)
        report["wheel"] = str(dest)
        return report


def install_pack(wheel, expected):
    with TemporaryDirectory() as temp:
        copy = Path(temp) / wheel.name
        shutil.copyfile(wheel, copy)
        report = inspect_wheel(copy, expected)
        try:
            installed = version(report["package"])
        except PackageNotFoundError:
            installed = None
        if installed and Version(installed) == Version(report["version"]):
            raise ValueError(
                f"{report['package']} {installed} is already installed. Use a fresh environment or increment the package version."
            )
        run(
            "pip",
            "install",
            "--no-index",
            "--no-deps",
            "--disable-pip-version-check",
            str(copy),
        )
        report["wheel"] = str(wheel)
        report["installed"] = True
        return report


def command(args: argparse.Namespace):
    if args.command == "pack":
        report = build_pack(args.project, args.output)
    elif args.command == "install":
        report = install_pack(args.wheel, args.sha256)
    else:
        report = inspect_wheel(args.wheel, args.sha256)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"{report['package']} {report['version']}  ·  {report['wheel']}")
        print(f"SHA-256  {report['sha256']}")
        for source, parts in report["packs"].items():
            for key, part in parts.items():
                print(
                    f"  {source}  {key}  v{part['version']}  puzuo{part['requires_puzuo'] or ''}"
                )
                for requirement, installed in part["dependencies"].items():
                    print(f"    {requirement}  ·  {installed}")
        print(yaml.safe_dump({"sources": report["sources"]}, sort_keys=False))
