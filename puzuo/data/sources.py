"""Resolve data readers by split and stream records in reproducible order."""

from pathlib import Path

from ..core.catalog import instantiate, selected_codes, default_plugin
from .records import load_record_json, record_context


def format_name(path):
    suffix = Path(path).suffix.lower()
    return suffix[1:] if suffix in {".csv", ".parquet", ".json"} else "jsonl"


def map_paths(value, transform):
    """Apply path relocation and dashboard containment checks to every input."""
    if isinstance(value, list):
        return [map_paths(v, transform) for v in value]
    if isinstance(value, dict) and "path" in value:
        return {**value, "path": transform(value["path"])}
    return transform(value)


def select_sources(data, selection, root):
    from ..recipe.configuration import DATA_SPLITS, local_path
    from ..recipe.model_directory import reference
    import math

    default = data.pop("source", None)

    def resolve(value, field, *, mixed):
        if isinstance(value, str):
            value = {"path": value}
        allowed = {"path", "source", "weight"} if mixed else {"path", "source"}
        if (
            not isinstance(value, dict)
            or not value.get("path")
            or value.keys() - allowed
        ):
            raise ValueError(
                f"{field} expects path and optional source"
                + (" and weight" if mixed else "")
            )
        path = local_path(value["path"], root, field)
        weight = value.get("weight")
        if "weight" in value and (
            type(weight) not in (float, int) or not math.isfinite(weight) or weight <= 0
        ):
            raise ValueError(f"{field}.weight must be positive and finite")
        source = value.get("source", default)
        name, opts = reference(
            source if source is not None else format_name(path), field + ".source"
        )
        from ..recipe.structure import select_part

        reader = select_part(
            selection, {"name": name, **opts}, "sources", field + ".source"
        )
        return {"path": str(path), "reader": reader, "weight": weight}

    readers = {}
    for split in DATA_SPLITS:
        value = data.get(split)
        if value is None:
            continue
        if isinstance(value, list):
            if not value:
                raise ValueError(f"data.{split} requires at least one source")
            files = [
                resolve(item, f"data.{split}.{i}", mixed=True)
                for i, item in enumerate(value)
            ]
            if split != "train" and any(item["weight"] is not None for item in files):
                raise ValueError("only data.train accepts sampling weights")
            readers[split] = {"files": files}
            data[split] = files[0]["path"]
        else:
            item = resolve(value, f"data.{split}", mixed=False)
            readers[split] = item["reader"]
            data[split] = value["path"] if isinstance(value, dict) else value
    return readers


def source_paths(path, reader):
    if reader and "files" in reader:
        return [Path(item["path"]) for item in reader["files"]]
    return [Path(path)]


def combined_digest(hashes):
    import hashlib

    if len(hashes) == 1:
        return hashes[0]
    return hashlib.sha256("".join(hashes).encode("ascii")).hexdigest()


def source_digest(path, reader):
    from ..recipe.configuration import file_sha256

    return combined_digest([file_sha256(file) for file in source_paths(path, reader)])


def mixture(files):
    """Deterministic, weighted round robin. One epoch has the total source row count."""
    import heapq
    import math

    def records(item):
        yield from source_rows(item["path"], item["reader"])

    if all(item["weight"] is None for item in files):
        for item in files:
            for _, row in records(item):
                yield row
        return
    counts = [sum(1 for _ in records(item)) for item in files]
    if not all(counts):
        raise ValueError(
            f"empty source in weighted mixture: {files[counts.index(0)]['path']}"
        )
    weights = [item["weight"] or 1.0 for item in files]
    total = sum(counts)
    scale = sum(weights)
    if not math.isfinite(scale):
        raise ValueError("sum of source weights is too large")
    ideal = [w / scale * total for w in weights]
    quota = [int(q) for q in ideal]
    for i in sorted(range(len(files)), key=lambda i: quota[i] - ideal[i])[
        : total - sum(quota)
    ]:
        quota[i] += 1
    queue = [(0.5 / q, i, 0) for i, q in enumerate(quota) if q]
    heapq.heapify(queue)
    streams = [records(item) for item in files]
    try:
        while queue:
            _, i, used = heapq.heappop(queue)
            try:
                _, row = next(streams[i])
            except StopIteration:
                streams[i] = records(files[i])
                _, row = next(streams[i])
            yield row
            used += 1
            if used < quota[i]:
                heapq.heappush(queue, ((used + 0.5) / quota[i], i, used))
    finally:
        for stream in streams:
            stream.close()


def source_rows(path, reader=None):
    if reader and "files" in reader:
        yield from enumerate(mixture(reader["files"]), 1)
        return
    path = Path(path)
    name = reader["name"] if reader else format_name(path)
    opts = reader["options"] if reader else {}
    code = next((c for c in selected_codes("sources") if c.name == name), None)
    if reader and not code:
        raise ValueError(f"missing selected data source {name!r}")
    factory = instantiate(code) if code else default_plugin("sources", name)
    previous = 0
    for number, raw in factory.read(path, opts):
        if type(number) is not int or number <= previous:
            raise ValueError(
                f"{path}: source {name} must yield increasing positive record numbers"
            )
        previous = number
        yield number, raw


def processed_records(path, reader=None):
    from ..core.catalog import plugins

    processors = [(impl, {}, params) for _, impl, params in plugins("processors")]
    for number, record in read_records(path, reader):
        with record_context(path, number):
            for processor, state, params in processors:
                record = processor.process(record, state, params)
                if record is None:
                    break
            else:
                yield number, record


def read_records(path, reader=None):
    for number, raw in source_rows(path, reader):
        with record_context(path, number):
            record = load_record_json(raw) if isinstance(raw, str) else raw
        yield number, record
