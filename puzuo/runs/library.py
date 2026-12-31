"""Searchable run observations and editable annotations outside immutable snapshots."""

from pathlib import Path
import os
import socket

from .checkpoints import best_selection
from .snapshot import read_definition
from .storage import read_json, write_json


def annotations(directory):
    return read_json(directory / "annotations.json", {"tags": [], "note": ""})


def annotate(directory, *, tags=None, note=None, remove=(), replace=False):
    directory = Path(directory)
    read_definition(directory)
    entry = annotations(directory)
    before = [] if replace else entry["tags"]
    tags = [] if tags is None else tags
    if not isinstance(tags, (list, tuple)) or not isinstance(remove, (list, tuple)):
        raise ValueError("tags and remove must be lists")
    if any(
        not isinstance(t, str) or not t.strip() or len(t) > 80 or not t.isprintable()
        for t in [*tags, *remove]
    ):
        raise ValueError("tags must be nonempty printable strings up to 80 characters")
    entry["tags"] = sorted(
        {tag.strip() for tag in [*before, *tags]} - {tag.strip() for tag in remove}
    )
    if note is not None:
        if (
            not isinstance(note, str)
            or len(note) > 10000
            or any(not c.isprintable() and c not in "\n\t" for c in note)
        ):
            raise ValueError("note must be at most 10000 printable characters")
        entry["note"] = note
    write_json(directory / "annotations.json", entry)
    return entry


def status(last, saved):
    states = {
        "run_completed": "Completed",
        "run_failed": "Failed",
        "run_interrupted": "Interrupted",
        "run_paused": "Paused",
    }
    if last and last["event"] in states:
        return states[last["event"]]
    owner = saved.get("owner", {})
    if (
        os.name == "posix"
        and owner.get("host") == socket.gethostname()
        and type(owner.get("pid")) is int
        and owner["pid"] > 0
    ):
        try:
            os.kill(owner["pid"], 0)
            return "Running"
        except OSError:
            pass
    return "Unfinished"


def components(saved):
    spec = saved["decision"]
    components = spec["components"]
    return {
        "backbone": Path(saved["base"]["path"]).name,
        "family": components["backbone"]["profile"]["model_type"],
        "attention": spec["attention"],
        "tasks": spec["types"],
        "layout": spec.get("question_layout", "independent"),
        "template": components["template"]["type"],
        "labels": next(
            (
                k.split("/", 1)[1]
                for k in spec["data_components"]
                if k.startswith("labels/")
            ),
            None,
        ),
        "readout": spec["readout"],
        "head": components["head"]["type"],
    }


def observations(directory, saved, log_path, last_event):
    def read(file, name=None):
        path = log_path(file)
        return last_event(Path(path), name) if path else None

    summary = read("metrics.jsonl", "training_summary") or {}
    last = read("events.jsonl")
    return {
        **annotations(directory),
        "run_id": saved["run_id"],
        "job_id": saved.get("job_id"),
        "created_at": saved.get("created_at"),
        "resumed_from": saved.get("resumed_from"),
        "status": status(last, saved),
        "last_event": last,
        "components": components(saved),
        "best": best_selection(directory),
        "performance": {
            k: summary.get(k)
            for k in (
                "total_seconds",
                "training_seconds",
                "questions_per_second",
                "peak_allocated_bytes_by_rank",
                "trainable_parameters",
                "backend",
                "parallelism",
                "world_size",
                "device",
                "by_task",
                "run_questions",
            )
        },
        "last_validation": read("metrics.jsonl", "validation"),
    }


def query_runs(runs, *, search="", tags=(), status=None, sort="path", descending=False):
    def key(run):
        if sort == "path":
            return (Path(run["directory"]).parent, run["version"])
        if sort == "throughput":
            return run["performance"]["questions_per_second"]
        if sort == "duration":
            return run["performance"]["total_seconds"]
        if sort == "best":
            return (run["best"] or {}).get("value")
        if sort in ("name", "step", "created_at"):
            return run[sort]
        raise ValueError(f"unknown sort key {sort}")

    matched = []
    for run in runs:
        if status and status.casefold() != run["status"].casefold():
            continue
        if not set(tags).issubset(run["tags"]):
            continue
        fields = [
            run["name"],
            run["directory"],
            run["note"],
            *run["tags"],
            *run["components"].values(),
        ]
        if search.casefold() not in " ".join(map(str, fields)).casefold():
            continue
        matched.append(run)
    available = [r for r in matched if key(r) is not None]
    return sorted(available, key=key, reverse=descending) + [
        r for r in matched if key(r) is None
    ]
