"""Read-only workspace diagnostics, with an optional cache consistency scan."""

import hashlib
import json
from pathlib import Path
import os
import shutil
import sqlite3
from contextlib import closing

from ..cache import GROUPS, DIGEST, cache_root, entries


def locations(directory):
    root = Path(directory or ".").resolve()
    paths = {
        key: root / key
        for key in ("components", "recipes", "data", "weights", "outputs")
    }
    paths["cache"] = cache_root()
    result = {}
    for key, path in paths.items():
        parent = path
        while not parent.exists() and parent != parent.parent:
            parent = parent.parent
        result[key] = {
            "path": str(path),
            "exists": path.exists(),
            "readable": path.is_dir() and os.access(path, os.R_OK | os.X_OK),
            "writable": parent.is_dir() and os.access(parent, os.W_OK | os.X_OK),
            "free_gib": round(shutil.disk_usage(parent).free / 2**30, 2),
        }
    return result


def verify_entry(path, group):
    from ..recipe.assembly import encode_spec

    if group == "teachers":
        from ..training.distillation import cached_targets

        cached_targets(path, "cpu")
    elif group == "features":
        with closing(
            sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
        ) as db:
            if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
                raise ValueError("feature database failed quick_check")
            if not db.execute(
                "SELECT idx, paired, metadata, value FROM features LIMIT 1"
            ).fetchone():
                raise ValueError("empty feature cache")
    elif group == "prepared":
        with (path / "data.jsonl").open("rb") as data:
            header = json.loads(data.readline())
            if hashlib.sha256(encode_spec(header)).hexdigest() != path.name:
                raise ValueError("prepared header differs from the cache key")
            spec = (path / "preparation.json").read_bytes()
            if hashlib.sha256(spec).hexdigest() != header["spec_sha256"]:
                raise ValueError("preparation fingerprint mismatch")
            count = 0
            for line in data:
                if not isinstance(json.loads(line), dict):
                    raise ValueError("invalid prepared row")
                count += 1
            if not count:
                raise ValueError("no prepared records")
    else:
        entry = json.loads(path.read_bytes())
        record = entry.get("record", entry)
        if (
            "record" in entry
            and entry["sha256"] != hashlib.sha256(encode_spec(record)).hexdigest()
        ):
            raise ValueError("invalid weight cache fingerprint")
        if (
            not isinstance(record["path"], str)
            or record["weight_stats"].keys() != record["weights"].keys()
        ):
            raise ValueError("invalid weight inventory")


def audit_cache():
    root = cache_root()
    checked = 0
    errors = []
    for group in GROUPS:
        folder = root / group
        if not folder.is_dir() or folder.is_symlink():
            continue
        valid = {p for p, _, _ in entries(folder, group)}
        for path in folder.iterdir():
            if not DIGEST.fullmatch(path.stem):
                continue
            checked += 1
            try:
                if path not in valid:
                    raise ValueError("incomplete or unexpected cache files")
                verify_entry(path, group)
            except (
                ValueError,
                TypeError,
                KeyError,
                AttributeError,
                OSError,
                sqlite3.Error,
            ) as exc:
                errors.append({"path": str(path), "error": str(exc)})
    return {"checked": checked, "errors": errors, "ok": not errors}
