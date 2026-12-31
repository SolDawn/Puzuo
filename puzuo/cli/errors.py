"""Filter per-question predictions and export matching labeled records."""

import argparse
from pathlib import Path
import json

from ..reports import filter_predictions
from ..data.tools import save, records
from ..recipe.configuration import file_sha256


def main(argv=None, *, prog):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("predictions", nargs="+", type=Path)
    parser.add_argument(
        "--mode",
        choices=("all", "wrong", "intersection", "disagreement"),
        default="wrong",
    )
    parser.add_argument("--min-confidence", type=float, default=0)
    parser.add_argument("--max-confidence", type=float, default=1)
    parser.add_argument("--task")
    parser.add_argument("--label")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        rows = list(
            filter_predictions(
                args.predictions,
                mode=args.mode,
                task=args.task,
                label=args.label,
                minimum=args.min_confidence,
                maximum=args.max_confidence,
            )
        )
        if args.data:
            digest = file_sha256(args.data)
            if any(row["source_sha256"] != digest for row in rows):
                raise ValueError(
                    "the supplied dataset differs from the evaluated source"
                )
            lines = {r["line"] for r in rows}
            rows = [r for n, r in records(args.data) if n in lines]
        if args.output:
            save(args.output, rows)
        print(
            json.dumps(
                {"count": len(rows), "items": rows[:100]}, ensure_ascii=False, indent=2
            )
        )
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
