"""Run repeatable, offline end-to-end comparisons. See README.md for interpretation."""

import argparse
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from puzuo.recipe.fingerprints import versions, package_digest
from puzuo.runs.inspect import last_event

ROOT = Path(__file__).resolve().parents[1]
SUITES = {
    "accuracy": ["baseline", "last", "mlp", "qwen2", "bert"],
    "throughput": ["baseline", "batch3", "bf16"],
    "memory": ["baseline", "bf16", "full", "frozen"],
    "shared_prefix": ["unpacked", "packed"],
    "feature_cache": ["frozen", "warm"],
    "distributed": ["single", "ddp"],
    "inference": ["baseline"],
}
CASES = {
    "last": ["readout=question-last"],
    "mlp": ["head=mlp"],
    "batch3": ["training.batch_size=3", "training.gradient_accumulation=1"],
    "bf16": ["training.bf16_autocast=true"],
    "single": ["training.gradient_accumulation=2"],
    "ddp": ["training.gradient_accumulation=1"],
}
KEYS = """step status run_questions world_size batch_size gradient_accumulation
    training_seconds questions_per_second forward_tokens peak_allocated_bytes_by_rank
    trainable_parameters backend bf16_autocast feature_cache_hit feature_seconds
    shared_prefix_batches local_batches model_setup_seconds checkpoint_seconds""".split()


def inference(run, args):
    import torch
    from puzuo.inference import DecisionModel

    subprocess.run([sys.executable, "-m", "puzuo", "export", str(run)], check=True)
    model = DecisionModel(run / "export", device=args.device)
    record = json.loads((ROOT / "recipes/multi-task/request.json").read_bytes())
    results = {}
    for count in (1, 4):
        times = []
        for i in range(2 + args.repeat):
            start = time.perf_counter()
            output = model.predict_batch([record] * count)
            if model.device.type == "cuda":
                torch.cuda.synchronize(model.device)
            elapsed = time.perf_counter() - start
            if len(output) != count:
                raise RuntimeError("missing predictions")
            if i >= 2:
                times.append(elapsed)
        results[str(count)] = {
            "median_batch_ms": statistics.median(times) * 1000,
            "requests_per_second": count / statistics.mean(times),
            "batch_seconds": times,
        }
    return results


def train(args, case, temp, workspace):
    recipe = {
        "full": "full-finetuning",
        "ddp": "multi-gpu",
        "warm": "frozen-backbone",
        "frozen": "frozen-backbone",
    }.get(case, "quickstart")
    model = {"bert": "bge-small-zh-v1.5", "qwen2": "Qwen2.5-0.5B"}.get(
        case, args.backbone
    )
    base = args.weights.resolve() / model
    if not base.is_dir():
        raise ValueError(f"Missing checkpoint {base}")
    options = list(CASES.get(case, []))
    if case in {"packed", "unpacked"}:
        options.extend(
            [
                *CASES["batch3"],
                f"data.train={workspace / 'long.jsonl'}",
                f"training.shared_prefix_training={case == 'packed'}",
            ]
        )
    cmd = [sys.executable, "-m"]
    if case == "ddp":
        cmd.extend(
            ["torch.distributed.run", "--standalone", "--nproc-per-node=2", "--module"]
        )
    cmd.extend(
        [
            "puzuo",
            "train",
            str(ROOT / "recipes" / recipe / "model.yaml"),
            "--device",
            args.device,
            "--max-steps",
            str(args.steps),
            "--eval-steps",
            str(args.steps),
        ]
    )
    settings = [
        "training.save_total_limit=0",
        f"training.epochs={args.steps}",
        *(
            []
            if any("gradient_accumulation=" in opt for opt in options)
            else ["training.gradient_accumulation=3"]
        ),
        *options,
    ]
    for setting in [f"backbone.path={base}", f"output={temp}", *settings]:
        cmd.extend(["--set", setting])
    start = time.perf_counter()
    subprocess.run(cmd, check=True, stdout=sys.stderr)
    seconds = time.perf_counter() - start
    (log,) = Path(temp).glob("*/logs/metrics.jsonl")
    summary = last_event(log, "training_summary")
    result = {k: summary[k] for k in KEYS}
    if result["step"] != args.steps or result["status"] != "completed":
        raise RuntimeError(f"{case} ended early")
    if case in ("warm", "frozen") and result["feature_cache_hit"] != (case == "warm"):
        raise RuntimeError(f"unexpected feature cache state in {case}")
    if case == "packed" and not result["shared_prefix_batches"]:
        raise RuntimeError("no shared prefixes in this workload")
    scores = last_event(log, "validation")["metrics"]
    result.update(
        recipe=recipe,
        model=model,
        overrides=[s.replace(str(workspace), "<temp>") for s in settings],
        wall_seconds=seconds,
        validation={
            task: {
                k: m[k]
                for k in ("count", "accuracy", "f1", "expected_level_mae", "nll")
                if k in m
            }
            for task, m in scores.items()
            if isinstance(m, dict)
        },
    )
    if case == "baseline" and "inference" in args.suites:
        result["inference"] = inference(log.parents[1], args)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "weights")
    parser.add_argument("--backbone", default="Qwen3-0.6B")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--suites", nargs="+", choices=SUITES, default=["throughput"])
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.steps, args.repeat) < 1:
        parser.error("steps and repeat must be positive")
    import torch

    devices = (
        [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        if args.device == "cuda"
        else []
    )
    if args.device == "cuda" and len(devices) < (
        2 if "distributed" in args.suites else 1
    ):
        parser.error("insufficient visible CUDA devices")
    cases = dict.fromkeys(name for suite in args.suites for name in SUITES[suite])
    result = dict(
        python=platform.python_version(),
        device=args.device,
        devices=devices,
        cuda=torch.version.cuda,
        packages=versions(("torch", "transformers", "peft", "puzuo")),
        package_digest=package_digest(),
        steps=args.steps,
        suites=args.suites,
        cases={},
    )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.output.exists():
        parser.error("choose an unused output file")
    with TemporaryDirectory() as scratch:
        workspace = Path(scratch)
        os.environ.update(PUZUO_CACHE=str(workspace / "cache"), HF_HUB_OFFLINE="1")
        with (workspace / "long.jsonl").open("w") as out:
            for line in (ROOT / "data/example/train.jsonl").read_text().splitlines():
                record = json.loads(line)
                record["state"] = " ".join([record["state"]] * 24)
                print(json.dumps(record), file=out)
        for case in cases:
            print(f"Running {case}", file=sys.stderr, flush=True)
            with TemporaryDirectory(dir=workspace) as temp:
                result["cases"][case] = train(args, case, temp, workspace)
            args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
