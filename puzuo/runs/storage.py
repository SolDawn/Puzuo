"""Atomic project metadata. Readers never see a half-written document."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        temp = Path(staging) / "metadata"
        temp.write_text(
            json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temp.replace(path)


def read_json(path, default=None):
    if path.is_symlink():
        raise ValueError(f"metadata cannot be a symlink: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default
