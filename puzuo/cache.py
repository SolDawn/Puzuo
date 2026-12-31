"""Measure and prune Puzuo's published local cache entries."""

import argparse
from contextlib import closing, contextmanager, nullcontext
import errno
import json
import os
from pathlib import Path
import re
import sqlite3
from stat import S_ISDIR, S_ISREG
from tempfile import TemporaryDirectory
import time


GROUPS = ("prepared", "verified-weights", "features", "teachers")
DIGEST = re.compile(r"[0-9a-f]{64}")


def cache_root():
    if override := os.environ.get("PUZUO_CACHE"):
        return Path(override).expanduser().absolute()
    directory = os.environ.get("XDG_CACHE_HOME")
    return (
        Path(directory).expanduser() if directory else Path.home() / ".cache"
    ) / "puzuo"


@contextmanager
def cache_session(*, prune=False):
    """Shared transactions protect lazy dataset readers; pruning needs exclusive access."""
    root = cache_root()
    lock = root / ".usage.sqlite3"
    try:
        if not lock.exists():
            root.mkdir(parents=True, exist_ok=True)
            lock.touch(exist_ok=False)
    except FileExistsError:
        pass  # Another cache user created the coordination file.
    except OSError as exc:
        if prune or exc.errno not in (errno.EACCES, errno.EROFS, errno.EPERM):
            raise
        # A read-only cache can still serve already prepared data.
        yield
        return
    uri = lock.resolve().as_uri() + ("?mode=rw" if prune else "?mode=ro")
    try:
        connection = sqlite3.connect(uri, uri=True, timeout=0 if prune else 5)
    except sqlite3.Error as exc:
        raise ValueError(f"cannot lock cache {root}: {exc}") from exc
    with closing(connection):
        try:
            connection.execute("BEGIN EXCLUSIVE" if prune else "BEGIN")
            connection.execute("SELECT count(*) FROM sqlite_master").fetchone()
        except sqlite3.Error as exc:
            raise ValueError(
                f"cannot lock cache {root} ({exc}); retry after active cache operations finish"
            ) from exc
        yield


def entries(directory, group):
    if directory.is_symlink() or not directory.is_dir():
        return
    for path in directory.iterdir():
        try:
            info = path.lstat()
            if group in ("verified-weights", "features", "teachers"):
                suffix = {
                    "verified-weights": ".json",
                    "features": ".sqlite3",
                    "teachers": ".pt",
                }[group]
                if (
                    S_ISREG(info.st_mode)
                    and path.suffix == suffix
                    and DIGEST.fullmatch(path.stem)
                ):
                    yield path, info.st_size, info.st_mtime
            elif DIGEST.fullmatch(path.name) and S_ISDIR(info.st_mode):
                files = list(path.iterdir())
                if {file.name for file in files} != {"preparation.json", "data.jsonl"}:
                    continue
                stats = [file.lstat() for file in files]
                if all(S_ISREG(stat.st_mode) for stat in stats):
                    yield (
                        path,
                        sum(stat.st_size for stat in stats),
                        max(stat.st_mtime for stat in stats),
                    )
        except FileNotFoundError:
            continue


def cache_summary(groups, *, days=None, remove=False):
    root = cache_root()
    if remove and root.is_symlink():
        raise ValueError(f"refusing to prune a symbolic link: {root}")
    now = time.time()
    counts = {group: {"entries": 0, "bytes": 0} for group in groups}
    if not root.exists():
        return {"root": str(root), "groups": counts, "bytes": 0}
    with cache_session(prune=True) if remove else nullcontext():
        for group in groups:
            count = size = 0
            for path, length, modified in entries(root / group, group):
                if days and (now - modified) / 86400 < days:
                    continue
                if remove:
                    if group == "prepared":
                        # Remove the published directory atomically before deleting its contents.
                        with TemporaryDirectory(
                            dir=path.parent, prefix=".prune-"
                        ) as pending:
                            path.rename(Path(pending) / "entry")
                    else:
                        path.unlink()
                count += 1
                size += length
            counts[group] = {"entries": count, "bytes": size}
    return {
        "root": str(root),
        "groups": counts,
        "bytes": sum(row["bytes"] for row in counts.values()),
    }


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    size = commands.add_parser(
        "size", help="show logical bytes by type in the shared user cache"
    )
    prune = commands.add_parser(
        "prune", help="remove shared cache entries by modification age"
    )
    prune.add_argument(
        "--older-than",
        type=int,
        default=30,
        metavar="DAYS",
        help="minimum age in days (default: 30; 0 for all)",
    )
    prune.add_argument(
        "--dry-run", action="store_true", help="show what would be removed"
    )
    for command in (size, prune):
        command.add_argument(
            "--kind", choices=GROUPS, help="limit the operation to one cache type"
        )
        command.add_argument(
            "--json", action="store_true", help="print machine-readable output"
        )
    args = parser.parse_args(argv)
    days = getattr(args, "older_than", None)
    if days is not None and days < 0:
        parser.error("--older-than must be a nonnegative number of days")
    remove = args.action == "prune" and not args.dry_run
    try:
        report = cache_summary(
            [args.kind] if args.kind else GROUPS, days=days, remove=remove
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if days is not None:
        report.update(older_than_days=days, dry_run=args.dry_run)
    if args.json:
        print(json.dumps(report, indent=2))
        return
    action = "Removed" if remove else "Would remove" if days is not None else "Cached"
    print(f"{action} under {report['root']}")
    for group, counts in report["groups"].items():
        print(f"{group:18} {counts['entries']} entries, {counts['bytes']:,} bytes")
    print(f"Total logical size of shared cache entries: {report['bytes']:,} bytes")
