"""Publish new report files only after all requested outputs have been written."""

from contextlib import ExitStack, contextmanager
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def check_destinations(paths):
    destinations = []
    for path in paths:
        if os.path.lexists(path):
            raise FileExistsError(f"output already exists: {path}")
        resolved = path.resolve()
        parent = next(p for p in resolved.parents if os.path.lexists(p))
        if not parent.is_dir() or not os.access(parent, os.W_OK | os.X_OK):
            raise ValueError(f"output needs a writable parent directory: {path}")
        if any(
            p.is_relative_to(resolved) or resolved.is_relative_to(p)
            for p in destinations
        ):
            raise ValueError(
                "report and prediction outputs require separate file paths"
            )
        destinations.append(resolved)


@contextmanager
def staged_reports(paths):
    with ExitStack() as stack:
        files = {}
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            directory = stack.enter_context(TemporaryDirectory(dir=path.parent))
            files[path] = Path(directory) / "report"
        yield files
        published = []
        try:
            for path, staged in files.items():
                os.link(staged, path)
                published.append((path, staged))
        except OSError:
            for path, staged in published:
                if path.exists() and path.samefile(staged):
                    path.unlink()
            raise


def record_evaluation(run, output):
    """Remember nonstandard report locations without copying potentially large reports."""
    path = output.resolve()
    if path.suffix == ".json" and (
        path.parent == run or path.is_relative_to(run / "reports")
    ):
        return
    location = str(path.relative_to(run) if path.is_relative_to(run) else path)
    index = run / ".evaluation-reports"
    if index.is_symlink():
        raise OSError(f"report index is a symbolic link: {index}")
    index.mkdir(exist_ok=True)
    key = hashlib.sha256(os.fsencode(location)).hexdigest()
    with TemporaryDirectory(dir=index) as temporary:
        reference = Path(temporary) / "location"
        reference.write_text(json.dumps(location), encoding="utf-8")
        reference.replace(index / (key + ".json"))
