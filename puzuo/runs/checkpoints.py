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


def run_checkpoint(directory):
    path = directory.expanduser().resolve()
    if path.parent.name == "checkpoints" and CHECKPOINT_NAME.fullmatch(path.name):
        if not path.is_dir():
            raise ValueError(f"checkpoint does not exist: {path}")
        return path.parent.parent, path
    checkpoints = checkpoint_directories(path / "checkpoints")
    if not checkpoints:
        raise ValueError(f"{path}: no saved checkpoints")
    return path, checkpoints[-1]
