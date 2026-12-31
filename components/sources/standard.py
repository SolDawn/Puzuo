class JSONLines:
    """Stream one UTF-8 JSON object per physical line, preserving line numbers."""

    interface_version = 1

    def read(self, path, options):
        from puzuo.data.records import jsonl_lines

        yield from jsonl_lines(path)


class JSON:
    """Load a single JSON object or an array of records."""

    interface_version = 1

    def read(self, path, options):
        from puzuo.data.records import load_record_json

        items = load_record_json(path.read_text(encoding="utf-8"))
        yield from enumerate(items if isinstance(items, list) else [items], 1)


class CSV:
    """Stream a header and JSON-encoded columns, including nested question mappings."""

    interface_version = 1
    parameters = {"delimiter": {"type": "string", "default": ","}}

    def validate(self, options):
        if len(options.get("delimiter", ",")) != 1:
            raise ValueError("CSV delimiter must be one character")

    def read(self, path, options):
        import csv
        from puzuo.data.records import load_record_json, record_context

        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream, delimiter=options.get("delimiter", ","))
            if not rows.fieldnames or len(set(rows.fieldnames)) != len(rows.fieldnames):
                raise ValueError(f"{path}: expected distinct CSV column names")
            for row in rows:
                with record_context(path, rows.line_num):
                    if None in row:
                        raise ValueError("too many CSV columns")
                    record = {k: load_record_json(v) for k, v in row.items() if v}
                yield rows.line_num, record


class Parquet:
    """Stream Arrow batches with nested columns or a single record column."""

    interface_version = 1
    dependencies = ["pyarrow"]
    parameters = {"batch_size": {"type": "integer", "minimum": 1, "default": 512}}

    def read(self, path, options):
        from puzuo.data.tools import parquet_modules

        _, pq = parquet_modules()
        line = 0
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=options.get("batch_size", 512)
        ):
            for row in batch.to_pylist():
                line += 1
                yield line, row["record"] if set(row) == {"record"} else row


COMPONENTS = {"jsonl": JSONLines, "json": JSON, "csv": CSV, "parquet": Parquet}
