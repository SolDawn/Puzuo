"""Local dataset conversion, grouped splitting and paged rendering."""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from .inspect import canonical, fingerprint, inspect_data
from .records import validate_record, record_context
from ..runs.reports import staged_reports, check_destinations


def parquet_modules():
    from importlib import import_module

    try:
        return import_module("pyarrow"), import_module("pyarrow.parquet")
    except ImportError as exc:
        raise ImportError(
            "Parquet support requires pip install 'puzuo[parquet]'"
        ) from exc


def records(path):
    path = Path(path)
    suffix = path.suffix.lower()
    from .sources import read_records

    if suffix not in {".jsonl", ".json", ".csv", ".parquet"}:
        raise ValueError(f"{path}: use JSONL, JSON, CSV or Parquet")
    yield from read_records(path)


def write_rows(path, rows, suffix):
    if suffix == ".csv":
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=sorted(set().union(*(r.keys() for r in rows)))
            )
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {k: json.dumps(v, ensure_ascii=False) for k, v in row.items()}
                )
    elif suffix == ".parquet":
        pa, pq = parquet_modules()

        # Nested question identifiers differ from record to record. Preserve them losslessly.
        pq.write_table(
            pa.table({"record": [json.dumps(r, ensure_ascii=False) for r in rows]}),
            path,
        )
    elif suffix == ".json":
        path.write_text(
            json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    elif suffix == ".jsonl":
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=handle)
    else:
        raise ValueError("output extension must be .csv, .json, .jsonl or .parquet")


def save(output, rows):
    output = Path(output)
    check_destinations([output])
    with staged_reports([output]) as staged:
        write_rows(staged[output], rows, output.suffix.lower())


def grouped_split(rows, fraction, seed):
    """Assign whole material groups, minimizing deviations in size and task-label counts."""
    if not 0 < fraction < 1:
        raise ValueError("validation fraction must be between zero and one")
    groups = defaultdict(list)
    for row in rows:
        state = row["state"]
        key = " ".join(state.casefold().split()) if isinstance(state, str) else state
        groups[fingerprint(key)].append(row)
    if len(groups) < 2:
        raise ValueError(
            "at least two distinct materials are required to avoid leakage"
        )

    def labels(group):
        return Counter(
            (question["type"], canonical(row["targets"][qid]))
            for row in group
            for qid, question in row["questions"].items()
        )

    total = labels(rows)
    target = round(fraction * len(rows))
    desired = max(1, min(len(rows) - 1, target))
    train: list[dict] = []
    validation: list[dict] = []
    remaining: Counter[tuple[str, str]] = Counter()
    blocks = list(groups.values())
    random.Random(seed).shuffle(blocks)
    blocks.sort(key=len, reverse=True)
    for i, block in enumerate(blocks):
        counts = labels(block)

        def error(amount, current):
            return abs(amount - desired) / len(rows) + sum(
                abs(current[k] - total[k] * fraction) / total[k] for k in counts
            ) / len(total)

        better = error(len(validation) + len(block), remaining + counts) < error(
            len(validation), remaining
        )
        last = i == len(blocks) - 1
        if (better and (not last or train)) or (last and not validation):
            validation.extend(block)
            remaining.update(counts)
        else:
            train.extend(block)
    return train, validation


def transform(action, source, output, *, seed=42, fraction=0.2):
    rows = []
    seen = set()
    duplicates = 0
    for line, row in records(source):
        with record_context(source, line):
            validate_record(row)
            if action == "deduplicate":
                key = fingerprint(row)
                if key in seen:
                    duplicates += 1
                    continue
                seen.add(key)
            rows.append(row)
    if not rows:
        raise ValueError("input has no records")
    output = Path(output)
    if action == "split":
        train, val = grouped_split(rows, fraction, seed)
        if output.exists():
            raise FileExistsError(f"{output} already exists")
        output.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=output.parent) as folder:
            stage = Path(folder) / "split"
            stage.mkdir()
            for key, part in (("train", train), ("validation", val)):
                save(stage / (key + ".jsonl"), part)
            stage.rename(output)
        return {
            "train": len(train),
            "validation": len(val),
            "seed": seed,
            "output": str(output),
        }
    save(output, rows)
    return {"records": len(rows), "removed": duplicates, "output": str(output)}


def browse(path, *, search="", offset=0, limit=20, task=None):
    if offset < 0 or not 1 <= limit <= 200:
        raise ValueError("offset must be nonnegative and limit must be 1–200")
    items = []
    total = 0
    for line, row in records(path):
        if search and search.casefold() not in canonical(row).casefold():
            continue
        if task and not any(q["type"] == task for q in row["questions"].values()):
            continue
        if offset <= total < offset + limit:
            items.append({"line": line, "record": row})
        total += 1
    return {"total": total, "offset": offset, "items": items}


def inspect(source, *, validate=False):
    from ..recipe.model_directory import load_model
    from ..check import preview

    path = Path(source)
    if path.is_dir() or path.suffix in (".yaml", ".yml"):
        model = load_model(path, require_train=False)
        exp = model.experiment
        result = inspect_data(exp.data_files, experiment=exp)
        if validate:
            report = preview(path, scope="data")
            if not report["ok"]:
                raise ValueError(" ".join(c["message"] for c in report["conflicts"]))
            result["coverage"] = report["coverage"]
        return result
    if path.suffix == ".jsonl":
        return inspect_data({"train": path})
    with TemporaryDirectory() as folder:
        target = Path(folder) / "train.jsonl"
        transform("convert", path, target)
        result = inspect_data({"train": target})
        result["splits"]["train"]["path"] = str(path)
        return result


def preview_record(recipe, *, split="train", line=1):
    from ..check import preview

    report = preview(recipe, split=split, line=line)
    if not report["ok"]:
        raise ValueError(" ".join(c["message"] for c in report["conflicts"]))
    source = Path(report["data_files"][split])
    from ..core.catalog import using_components
    from ..recipe.model_directory import load_model
    from .sources import read_records

    exp = load_model(recipe, require_train=False).experiment
    with using_components(exp.component_code):
        reader = exp.data.get("readers", {}).get(split)
        record = next(r for n, r in read_records(source, reader) if n == line)
    return {
        "record": record,
        "line": line,
        "split": split,
        "rendered": report["previews"],
    }
