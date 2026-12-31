"""Compare matching offline runs and exit nonzero on a regression or workload drift."""

import argparse
import json
import math
from pathlib import Path


def check_validation(old, new, name, measure, quality_drop):
    for task, scores in old["validation"].items():
        for metric, before in scores.items():
            after = new["validation"][task][metric]
            if metric == "count":
                if before != after:
                    raise ValueError(f"{name}: different validation count for {task}")
                continue
            higher = metric in {"accuracy", "f1"}
            measure(
                task + "." + metric,
                before,
                after,
                before + (-quality_drop if higher else quality_drop),
                higher=higher,
            )


def compare(
    reference,
    current,
    *,
    slowdown=0.20,
    memory_growth=0.10,
    quality_drop=0.01,
    cases=None,
):
    if not all(0 <= v < 1 for v in (slowdown, memory_growth, quality_drop)):
        raise ValueError("tolerances must be fractions in [0, 1)")
    for key in ("device", "devices", "steps"):
        if reference[key] != current[key]:
            raise ValueError(f"incompatible {key} in benchmark reports")
    rows = []
    for name in cases or reference["cases"]:
        if name not in reference["cases"] or name not in current["cases"]:
            raise ValueError(f"missing benchmark case {name}")
        old, new = reference["cases"][name], current["cases"][name]
        for key in (
            "model",
            "recipe",
            "overrides",
            "step",
            "world_size",
            "batch_size",
            "gradient_accumulation",
            "run_questions",
            "forward_tokens",
            "feature_cache_hit",
            "trainable_parameters",
        ):
            if old[key] != new[key]:
                raise ValueError(f"{name}: workload differs in {key}")
        if old["status"] != "completed" or new["status"] != "completed":
            raise ValueError(f"{name}: incomplete benchmark")

        def measure(metric, before, after, limit, *, higher):
            if not (math.isfinite(before) and math.isfinite(after)):
                raise ValueError(f"{name}: non-finite {metric}")
            rows.append(
                {
                    "case": name,
                    "metric": metric,
                    "baseline": before,
                    "current": after,
                    "limit": limit,
                    "passed": after >= limit if higher else after <= limit,
                }
            )

        measure(
            "questions_per_second",
            old["questions_per_second"],
            new["questions_per_second"],
            old["questions_per_second"] * (1 - slowdown),
            higher=True,
        )
        if old["peak_allocated_bytes_by_rank"]:
            peak = max(old["peak_allocated_bytes_by_rank"])
            measure(
                "peak_bytes",
                peak,
                max(new["peak_allocated_bytes_by_rank"]),
                peak * (1 + memory_growth),
                higher=False,
            )
        check_validation(old, new, name, measure, quality_drop)
        for batch, timing in old.get("inference", {}).items():
            before = timing["median_batch_ms"]
            measure(
                "median_batch_ms." + batch,
                before,
                new["inference"][batch]["median_batch_ms"],
                before * (1 + slowdown),
                higher=False,
            )
    if not rows:
        raise ValueError("no cases to compare")
    return {"ok": all(row["passed"] for row in rows), "checks": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--slowdown", type=float, default=0.20)
    parser.add_argument("--memory-growth", type=float, default=0.10)
    parser.add_argument("--quality-drop", type=float, default=0.01)
    args = parser.parse_args()
    try:
        result = compare(
            json.loads(args.baseline.read_bytes()),
            json.loads(args.current.read_bytes()),
            cases=args.cases,
            slowdown=args.slowdown,
            memory_growth=args.memory_growth,
            quality_drop=args.quality_drop,
        )
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    if not result["ok"]:
        parser.exit(1)


if __name__ == "__main__":
    main()
