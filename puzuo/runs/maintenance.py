"""Filesystem-only maintenance with explicit plans, pinning and recoverable removal."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from shutil import copyfileobj, rmtree
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import ZipFile, ZIP_STORED, BadZipFile

from .checkpoints import checkpoint_directories, best_selection
from .library import annotations
from .snapshot import read_definition
from .storage import read_json, write_json
from ..recipe.configuration import file_sha256
from ..formats import RUN_FILE

ACTIONS = (
    "size",
    "delete",
    "clean",
    "archive",
    "restore",
    "pin",
    "unpin",
    "rename",
    "verify",
    "purge",
)


def files(path):
    if path.is_symlink():
        raise ValueError(f"refusing symlink {path}")
    if path.is_file():
        yield path
        return
    for item in path.rglob("*"):
        if item.is_symlink():
            raise ValueError(f"refusing symlink {item}")
        if item.is_file():
            yield item


def size(paths):
    inodes: dict[tuple[int, int], tuple[int, int, int]] = {}
    for path in paths:
        for file in files(path):
            stat = file.stat()
            key = (stat.st_dev, stat.st_ino)
            count = inodes.get(key, (0, 0, 0))[0] + 1
            inodes[key] = (count, stat.st_size, stat.st_nlink)
    return {
        "bytes": sum(n for _, n, _ in inodes.values()),
        "reclaimable_bytes": sum(
            n for count, n, links in inodes.values() if count == links
        ),
    }


def verify(run):
    from .snapshot import run_components
    from ..artifacts.adapter import checkpoint_id
    from ..artifacts.deployment import check_integrity
    from ..training.checkpoints import read_checkpoint
    from .checkpoints import complete_shards, verify_files

    saved = read_definition(run)
    run_components(run, saved)
    checks = []
    for path in checkpoint_directories(run / "checkpoints"):
        if (path / "shards").is_dir() and not complete_shards(path / "shards"):
            raise ValueError(f"{path}: incomplete shards")
        identifier = checkpoint_id(path, saved)
        resume = (path / "training_state.pt").is_file()
        if resume:
            read_checkpoint(path)
        else:
            verify_files(path, weights_only=True)
        checks.append({"path": str(path), "id": identifier, "training_state": resume})
    exports = []
    for path in run.glob("export*"):
        if (path / "decision_config.json").is_file():
            check_integrity(path)
            exports.append(str(path))
    if not checks and not exports:
        raise ValueError("no checkpoint or export to verify")
    return {"checkpoints": checks, "exports": exports}


def archive(run, output):
    if not output or output.exists() or output.resolve().is_relative_to(run):
        raise ValueError("choose a new archive path outside the run")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        bundle = Path(temp) / "bundle"
        manifest = {}
        with ZipFile(bundle, "w", compression=ZIP_STORED) as out:
            for path in files(run):
                name = path.relative_to(run).as_posix()
                manifest[name] = file_sha256(path)
                out.write(path, "run/" + name)
            out.writestr("manifest.json", json.dumps(manifest))
        os.link(bundle, output)
    return {
        "archive": str(output),
        "external_inputs": "Base weights and datasets remain external. Use --base after relocating weights.",
    }


def unpack(path, output):
    if output is None or output.exists() or output.is_symlink():
        raise ValueError("choose an unused destination with --output")
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path) as archive, TemporaryDirectory(dir=output.parent) as temp:
        manifest = json.loads(archive.read("manifest.json"))
        if not isinstance(manifest, dict) or RUN_FILE not in manifest:
            raise ValueError("missing run snapshot")
        stage = Path(temp) / "run"
        for name, digest in manifest.items():
            if (
                not name
                or name.startswith("/")
                or "\\" in name
                or ".." in Path(name).parts
                or Path(name).as_posix() != name
            ):
                raise ValueError(f"unsafe archive member {name!r}")
            dest = stage / name
            dest.parent.mkdir(exist_ok=True, parents=True)
            with archive.open("run/" + name) as source, dest.open("xb") as target:
                copyfileobj(source, target)
            if file_sha256(dest) != digest:
                raise ValueError(f"checksum mismatch for {name}")
        read_definition(stage)
        stage.rename(output)
    return {"restored": str(output)}


def trash(run, paths):
    folder = run.parent / ".trash"
    if folder.is_symlink():
        raise ValueError("trash directory cannot be a symlink")
    key = folder / uuid4().hex
    key.mkdir(parents=True)
    relative = [str(p.relative_to(run.parent)) for p in paths]
    write_json(key / "receipt.json", {"paths": relative, "run": run.name})
    transfer(key, relative, restore=False)
    return {"trash": str(key), "undo": f"puzuo runs restore {key} --apply"}


def transfer(key, relative, *, restore):
    base = key.parent.parent
    moved = []
    try:
        for name in relative:
            if (
                Path(name).is_absolute()
                or ".." in Path(name).parts
                or not name
                or name.startswith(".")
            ):
                raise ValueError("unsafe trash path")
            live = base / name
            dead = key / "items" / name
            if not live.resolve().is_relative_to(
                base
            ) or not dead.resolve().is_relative_to(key):
                raise ValueError("trash entry escapes its directory")
            src, dest = (dead, live) if restore else (live, dead)
            if dest.exists() or dest.is_symlink() or src.is_symlink():
                raise ValueError(f"refusing to overwrite or follow a link at {name}")
            dest.parent.mkdir(exist_ok=True, parents=True)
            src.rename(dest)
            moved.append((src, dest))
    except Exception:
        for src, dest in reversed(moved):
            dest.rename(src)
        raise


def recover(key, action, output, apply):
    if action == "restore" and key.is_file():
        return (
            unpack(key, output)
            if apply
            else {"archive": str(key), "destination": str(output)}
        )
    if key.parent.name != ".trash" or not (receipt := read_json(key / "receipt.json")):
        raise ValueError("expected a trash receipt directory")
    result = {"paths": receipt["paths"], **size([key])}
    if apply:
        if action == "restore":
            transfer(key, receipt["paths"], restore=True)
        rmtree(key)
    return result


def selection(run, mode):
    if mode == "run":
        return [
            run
        ], "Removes all artifacts including checkpoints, reports and exports."
    paths = checkpoint_directories(run / "checkpoints")
    if mode == "best":
        best = best_selection(run)
        if not best or not any(int(p.name[5:]) == best["step"] for p in paths):
            raise ValueError("no recorded best checkpoint")
        return [
            p for p in paths if int(p.name[5:]) != best["step"]
        ], "Keeps only the best checkpoint. Later steps will be unavailable."
    if mode == "optimizer":
        if any((p / "shards").exists() for p in paths):
            raise ValueError("cannot separate optimizer data in sharded checkpoints")
        return (
            [
                p / "training_state.pt"
                for p in paths
                if (p / "training_state.pt").is_file()
            ],
            "Removes optimizer and RNG state. Evaluation and export remain available, resume is disabled.",
        )
    if mode == "reports":
        return (
            [
                p
                for p in run.iterdir()
                if p.name in ("checkpoints", "prepared", "provenance")
                or p.name.startswith("export")
            ],
            "Retains reports, recipes, components and logs. Removes model weights and resume state.",
        )
    raise ValueError("invalid pruning mode")


def maintain(
    action,
    directory,
    *,
    apply=False,
    mode="run",
    output=None,
    name=None,
    failed=False,
    older_than=None,
):
    from .inspect import discover_runs, inspect_run

    root = Path(directory).expanduser().resolve()
    if action not in ACTIONS:
        raise ValueError("unsupported operation")
    output = Path(output).expanduser().absolute() if output else None
    if action in ("restore", "purge"):
        return {
            "action": action,
            "applied": apply,
            **recover(root, action, output, apply),
        }
    if action == "clean" and not failed and older_than is None:
        raise ValueError("clean requires --failed or --older-than DAYS")
    runs = discover_runs(root) if action in ("size", "clean") else [inspect_run(root)]
    plans = []
    for run in runs:
        path = Path(run["directory"])
        if failed and run["status"] not in ("Failed", "Interrupted", "Unfinished"):
            continue
        if (
            older_than is not None
            and (
                datetime.now(timezone.utc).timestamp()
                - (path / RUN_FILE).stat().st_mtime
            )
            < 86400 * older_than
        ):
            continue
        plans.append(plan_run(action, path, run, mode, apply, output, name))
    return {
        "action": action,
        "applied": apply,
        "runs": plans,
        "bytes": sum(item.get("bytes", 0) for item in plans),
        "reclaimable_bytes": sum(item.get("reclaimable_bytes", 0) for item in plans),
    }


def plan_run(action, path, run, mode, apply, output, name):
    entry = annotations(path)
    row = {
        "path": str(path),
        "pinned": entry.get("pinned", False),
        "status": run["status"],
    }
    if action == "verify":
        return {**row, **verify(path)}
    if action == "size":
        return {**row, **size([path])}
    if action in ("pin", "unpin", "rename"):
        if action == "rename":
            if not name or not name.strip() or not name.isprintable():
                raise ValueError("provide a display name")
            entry["display_name"] = name.strip()
        else:
            entry["pinned"] = action == "pin"
        if apply:
            write_json(path / "annotations.json", entry)
        return {**row, **entry}
    if run["status"] == "Running" or (row["pinned"] and action != "archive"):
        return {**row, "skipped": "protected"}
    if action == "archive":
        return {**row, **(archive(path, output) if apply else size([path]))}
    paths, impact = selection(path, mode)
    if any(not p.resolve().is_relative_to(path) for p in paths):
        raise ValueError("unsafe run path")
    row.update(size(paths), impact=impact, files=[str(p) for p in paths])
    if apply and paths:
        row.update(trash(path, paths))
    return row


def commands(subs):
    for action in ACTIONS:
        cmd = subs.add_parser(action, help=f"{action} run artifacts")
        cmd.add_argument("directory", type=Path)
        cmd.add_argument(
            "--apply", action="store_true", help="perform the previewed operation"
        )
        cmd.add_argument("--json", action="store_true")
        if action == "clean":
            cmd.add_argument("--failed", action="store_true")
            cmd.add_argument("--older-than", type=int)
        if action in ("clean", "delete"):
            cmd.add_argument(
                "--mode", choices=("run", "best", "optimizer", "reports"), default="run"
            )
        if action == "rename":
            cmd.add_argument("name")
        if action in ("archive", "restore"):
            cmd.add_argument("--output", type=Path)


def execute(args):
    options = vars(args).copy()
    options.pop("json")
    try:
        result = maintain(**options)
    except BadZipFile as exc:
        raise ValueError("invalid run archive") from exc
    print(json.dumps(result, indent=2, ensure_ascii=False))
