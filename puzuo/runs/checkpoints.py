"""Locate saved checkpoints by run directory or training step."""

import json
import re

CHECKPOINT_NAME = re.compile(r"step-(\d+)")


def checkpoint_directories(directory):
    if not directory.is_dir():
        return []
    checkpoints = [
        (int(match[1]), path)
        for path in directory.iterdir()
        if (match := CHECKPOINT_NAME.fullmatch(path.name))
        and path.is_dir()
        and not path.is_symlink()
    ]
    return [path for _, path in sorted(checkpoints)]


def latest_resumable(paths):
    """Take newest-first paths, ignoring unsealed and incomplete saves."""
    for path in paths:
        if not path or not (path / "training_state.pt").is_file():
            continue
        try:
            verify_files(path, require_state=True)
        except (OSError, ValueError):
            continue
        return path
    return None


def complete_shards(directory):
    try:
        parts = json.loads((directory / "files.json").read_text())
        return (
            isinstance(parts, dict)
            and bool(parts)
            and (directory / ".metadata").is_file()
            and all(
                re.fullmatch(r"[^/\\]+\.distcp", name)
                and type(size) is int
                and size >= 0
                and (directory / name).stat().st_size == size
                for name, size in parts.items()
            )
        )
    except (OSError, ValueError):
        return False


def run_checkpoint(directory, *, best=False):
    path = directory.expanduser().resolve()
    if best:
        record = best_selection(path)
        if record is None:
            raise ValueError(
                f"{path}: no best checkpoint. Pass a run trained with training.best_model."
            )
        checkpoint = path / "checkpoints" / f"step-{record['step']:08d}"
        if checkpoint.is_symlink() or not checkpoint.is_dir():
            raise ValueError(f"missing best checkpoint: {checkpoint}")
        return path, checkpoint
    if path.parent.name == "checkpoints" and CHECKPOINT_NAME.fullmatch(path.name):
        if not path.is_dir():
            raise ValueError(f"checkpoint does not exist: {path}")
        return path.parent.parent, path
    checkpoints = checkpoint_directories(path / "checkpoints")
    if not checkpoints:
        raise ValueError(f"{path}: no saved checkpoints")
    return path, checkpoints[-1]


def best_selection(run):
    from .storage import read_json

    record = read_json(run / "checkpoints/best.json")
    if record is None:
        return None
    if (
        not isinstance(record, dict)
        or type(record.get("step")) is not int
        or record["step"] < 1
    ):
        raise ValueError(f"{run}: invalid best checkpoint metadata")
    return record


def publish_selection(path, progress, limit):
    """Publish after all shards are durable. Always protect the last and best."""
    from shutil import rmtree
    from .storage import write_json

    selection = progress.get("selection")
    best = None
    if selection:
        best = path.parent / f"step-{selection['step']:08d}"
        if best.is_symlink() or not best.is_dir():
            raise ValueError(f"missing selected checkpoint: {best}")
        write_json(path.parent / "best.json", selection)
    recent = [item for item in checkpoint_directories(path.parent) if item != best]
    keep = max(1 if best != path else 0, limit - int(best is not None))
    for stale in recent[: max(0, len(recent) - keep)]:
        rmtree(stale)


def inherit_best(root, source, progress):
    """A resumed version must keep its selected checkpoint even if the parent moves."""
    import os
    from pathlib import Path
    from shutil import copy2, copytree
    from tempfile import TemporaryDirectory
    from .storage import write_json

    def link_or_copy(src, dst):
        try:
            os.link(src, dst)
        except OSError:
            copy2(src, dst)

    selection = progress.selection
    if not selection:
        return
    path = source.parent / f"step-{selection['step']:08d}"
    if (
        path.is_symlink()
        or not path.is_dir()
        or any(item.is_symlink() for item in path.rglob("*"))
    ):
        raise ValueError(f"selected checkpoint not available for resume: {path}")
    destination = root / "checkpoints"
    destination.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=destination) as tmp:
        staged = Path(tmp) / "best"
        copytree(path, staged, copy_function=link_or_copy)
        staged.rename(destination / path.name)
    write_json(destination / "best.json", selection)


def seal(directory):
    from ..recipe.configuration import file_sha256
    from .storage import write_json

    write_json(
        directory / "checksums.json",
        {
            p.relative_to(directory).as_posix(): file_sha256(p)
            for p in directory.rglob("*")
            if p.is_file()
        },
    )


def verify_files(directory, *, weights_only=False, require_state=False):
    from ..recipe.configuration import file_sha256
    from .storage import read_json

    hashes = read_json(directory / "checksums.json")
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError(f"{directory}: missing checkpoint checksums")
    if require_state and "training_state.pt" not in hashes:
        raise ValueError(f"{directory}: missing training state checksum")
    for name, digest in hashes.items():
        if weights_only and name == "training_state.pt":
            continue
        path = directory / name
        if (
            not path.resolve().is_relative_to(directory.resolve())
            or not path.is_file()
            or file_sha256(path) != digest
        ):
            raise ValueError(f"{directory}: checkpoint checksum mismatch for {name}")
