"""A versioned local repository of immutable, verified deployment copies."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from uuid import uuid4

from .core.catalog import component_name
from .runs.storage import read_json, write_json
from .recipe.configuration import file_sha256


def key_path(root, key):
    name, _, version = key.partition("/")
    root = Path(root).resolve()
    directory = root / component_name(name)
    if directory.is_symlink():
        raise ValueError("model directory cannot be a symlink")
    if not version:
        versions = [
            int(p.name[1:])
            for p in directory.glob("v*")
            if p.name[1:].isdigit() and (p / "card.json").is_file()
        ]
        if not versions:
            raise ValueError(f"unknown model {name}")
        version = f"v{max(versions)}"
    path = directory / component_name(version)
    if path.is_symlink() or not (path / "card.json").is_file():
        raise ValueError(f"unknown model version {key}")
    return path


def cards(root="models"):
    return [
        read_json(path)
        for path in sorted(Path(root).glob("*/v*/card.json"))
        if not path.parent.parent.name.startswith(".")
        and path.resolve().is_relative_to(Path(root).resolve())
    ]


def register(source, *, root="models", name=None, description="", report=None):
    from .artifacts.deployment import check_integrity, provenance_path

    source = Path(source).resolve()
    check_integrity(source)
    config = read_json(source / "decision_config.json")
    name = component_name(name or config["name"])
    container = Path(root).resolve() / name
    if container.is_symlink() or container.is_relative_to(source):
        raise ValueError("choose a model repository outside the export")
    if any(path.is_symlink() for path in source.rglob("*")):
        raise ValueError("deployment copies require regular files")
    container.mkdir(parents=True, exist_ok=True)
    versions = [int(p.name[1:]) for p in container.glob("v*") if p.name[1:].isdigit()]
    number = (
        max(versions + [read_json(container / "counter.json", {}).get("last", 0)]) + 1
    )
    target = container / f"v{number}"
    provenance = read_json(provenance_path(source), {})
    scores = read_json(Path(report)) if report else {}
    identity = read_json(source / "integrity.json", {})
    if report and (
        not scores
        or not scores.get("artifact_id")
        or scores["artifact_id"]
        not in {file_sha256(source / "integrity.json"), provenance.get("checkpoint")}
    ):
        raise ValueError(
            "the evaluation report must refer to this export or its exact checkpoint"
        )
    card = {
        "key": f"{name}/v{number}",
        "name": name,
        "version": number,
        "description": description,
        "created": datetime.now(timezone.utc).isoformat(),
        "path": str(target / "export"),
        "source": str(source),
        "run_id": provenance.get("run_id"),
        "export_id": identity.get("export_id"),
        "metrics": scores.get("metrics", {}),
        "performance": {
            k: scores[k]
            for k in ("questions_per_second", "peak_allocated_bytes", "weight_bytes")
            if k in scores
        },
        "components": {k: config[k] for k in ("backbone", "tasks", "readout", "head")},
        "requires_trust": bool(config.get("python_components")),
    }
    with TemporaryDirectory(dir=container) as temp:
        stage = Path(temp) / "entry"
        copytree(source, stage / "export")
        check_integrity(stage / "export")
        write_json(stage / "card.json", card)
        if provenance:
            write_json(stage / "provenance/export.json", provenance)
        if scores:
            write_json(stage / "evaluation.json", scores)
        stage.rename(target)
        write_json(container / "counter.json", {"last": number})
    return card


def manage(action, *, root="models", key=None, apply=False, **options):
    if action == "list":
        return cards(root)
    if action == "register":
        return register(key, root=root, **options)
    path = key_path(root, key)
    card = read_json(path / "card.json")
    if action == "show":
        return card
    if action != "delete":
        raise ValueError("unknown model action")
    result = {"delete": card["key"], "applied": apply}
    if apply:
        folder = Path(root) / ".trash"
        if folder.is_symlink():
            raise ValueError("invalid trash directory")
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / uuid4().hex
        path.rename(target)
        result["trash"] = str(target)
    return result


def main(argv=None, *, prog):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    for action in ("list", "show", "register", "delete"):
        cmd = subs.add_parser(action)
        cmd.add_argument("--root", type=Path, default=Path("models"))
        cmd.add_argument("--json", action="store_true")
        if action != "list":
            cmd.add_argument("key")
        if action == "register":
            cmd.add_argument("--name")
            cmd.add_argument("--description", default="")
            cmd.add_argument("--report", type=Path)
        if action == "delete":
            cmd.add_argument("--apply", action="store_true")
    args = vars(parser.parse_args(argv))
    args.pop("json")
    try:
        print(json.dumps(manage(**args), ensure_ascii=False, indent=2))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
