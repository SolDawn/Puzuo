"""Compare two local Puzuo source trees on fixed-shape offline training loads."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import yaml


def bench(root, weights, name):
    with TemporaryDirectory() as t:
        d = Path(t)
        graph = name == "graph"
        recipe = "dual-tower" if graph else "example"
        rows = []
        orig = json.loads(
            (root / "data/example/train.jsonl").read_text().splitlines()[0]
        )
        lengths = {"prefix": 12, "graph": 39, "long": 100, "auto": 100}
        for i in range(162):
            text = (
                f"Case {i}."
                + " Details of the order should match the original document."
                * lengths[name]
            )
            if graph:
                row = {
                    "state": {"query": text},
                    "questions": {
                        "relevant": {
                            "type": "matching",
                            "criteria": "Document matches.",
                        }
                    },
                    "targets": {"relevant": bool(i % 2)},
                }
            else:
                questions = {
                    str(k): {
                        **orig["questions"]["needs_review"],
                        "instructions": f"Check {k}. "
                        + "Review the whole message in detail. "
                        * (78 if name in ("long", "auto") else 8),
                    }
                    for k in range(4)
                }
                row = {
                    "state": text,
                    "questions": questions,
                    "targets": {k: bool((int(k) + i) % 2) for k in questions},
                }
            rows.append(json.dumps(row))
        for split, vals in [("train", rows[:-2]), ("validation", rows[-2:])]:
            (d / (split + ".jsonl")).write_text("\n".join(vals) + "\n")
        doc = yaml.safe_load((root / "recipes" / recipe / "model.yaml").read_text())
        doc.pop("extends", None)
        doc.update(
            backbone={"path": str(weights / "Qwen3-0.6B")},
            output=str(d / "runs"),
            data={"train": "train.jsonl", "validation": "validation.jsonl"},
            training=dict(
                batch_size=4,
                epochs=2,
                gradient_accumulation=1,
                max_steps=60,
                eval_steps=60,
                save_total_limit=0,
                gradient_checkpointing=False,
                bf16_autocast=True,
                attention_backend="sdpa",
                shared_prefix_training=not graph,
                seed=17,
            ),
        )
        if name == "auto":
            doc["training"].pop("attention_backend")
            doc["training"]["strategy"] = "auto"
        if graph:
            doc["tuner"] = "frozen"
            doc["network"]["inputs"][1]["source"] = "state.query"
            doc["network"]["nodes"][1] = {
                "id": "right",
                "from": "document",
                "block": {"name": "project", "width": 64},
            }
        (d / "model.yaml").write_text(yaml.safe_dump(doc))
        now = time.perf_counter()
        subprocess.run(
            [
                sys.executable,
                "-m",
                "puzuo",
                "train",
                str(d / "model.yaml"),
                "--device",
                "cuda",
            ],
            check=True,
            cwd=root,
            env=dict(
                os.environ,
                PUZUO_CACHE=str(d / "cache"),
                PYTHONPATH=str(root),
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
            ),
            stdout=sys.stderr,
        )
        summary = json.loads(
            next((d / "runs").glob("*/logs/metrics.jsonl")).read_text().splitlines()[-1]
        )
        if summary["step"] != 60 or summary["status"] != "completed":
            raise RuntimeError("training did not complete")
        return dict(
            case=name,
            wall=time.perf_counter() - now,
            **{
                k: summary.get(k)
                for k in (
                    "training_seconds",
                    "questions_per_second",
                    "peak_allocated_bytes_by_rank",
                    "shared_prefix_batches",
                    "forward_tokens",
                    "step",
                    "status",
                    "backend",
                )
            },
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--before", type=Path, required=True, help="Unmodified reference checkout"
    )
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=("prefix", "graph", "long", "auto"),
        default=["prefix", "graph", "long", "auto"],
    )
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("repeat must be positive")
    before = args.before.resolve()
    if not (before / "puzuo" / "__init__.py").is_file():
        parser.error(
            "--before must point to a Puzuo source tree containing puzuo/__init__.py"
        )
    roots = [
        ("before", before),
        ("after", Path(__file__).resolve().parents[1]),
    ]
    with args.output.open("x") as out:
        for i in range(args.repeat):
            for name in args.cases:
                for side, root in roots[:: (-1 if i % 2 else 1)]:
                    row = bench(root, args.weights.resolve(), name)
                    print(
                        json.dumps(dict(side=side, trial=i + 1, **row)),
                        file=out,
                        flush=True,
                    )


if __name__ == "__main__":
    main()
