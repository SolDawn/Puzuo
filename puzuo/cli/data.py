"""Inspect, validate, convert and split labeled records without modifying the originals."""

import argparse
import json
from pathlib import Path

from ..data.tools import inspect, browse, transform, preview_record


def main(argv=None, *, prog):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    for name in (
        "inspect",
        "validate",
        "split",
        "convert",
        "deduplicate",
        "preview",
        "browse",
    ):
        cmd = subs.add_parser(name)
        cmd.add_argument("source", type=Path)
        cmd.add_argument("--json", action="store_true")
        if name in ("split", "convert", "deduplicate"):
            cmd.add_argument("--output", type=Path, required=True)
        if name == "split":
            cmd.add_argument("--seed", type=int, default=42)
            cmd.add_argument("--validation", type=float, default=0.2)
        if name == "preview":
            cmd.add_argument("--split", default="train")
            cmd.add_argument("--line", type=int, default=1)
        if name == "browse":
            cmd.add_argument("--search", default="")
            cmd.add_argument("--offset", type=int, default=0)
            cmd.add_argument("--limit", type=int, default=20)
            cmd.add_argument("--task")
    args = parser.parse_args(argv)
    try:
        if args.action in ("inspect", "validate"):
            result = inspect(args.source, validate=args.action == "validate")
        elif args.action == "browse":
            result = browse(
                args.source,
                search=args.search,
                offset=args.offset,
                limit=args.limit,
                task=args.task,
            )
        elif args.action == "preview":
            result = preview_record(args.source, split=args.split, line=args.line)
        else:
            result = transform(
                args.action,
                args.source,
                args.output,
                seed=getattr(args, "seed", 42),
                fraction=getattr(args, "validation", 0.2),
            )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (ValueError, TypeError, KeyError, ImportError, OSError) as exc:
        parser.error(str(exc))
