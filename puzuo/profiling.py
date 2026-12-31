"""Isolated trial training and conservative recommendations from measured runs."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def advice(row):
    timing = row["seconds"]
    wall = max(sum(timing.values()), 1e-9)
    if timing["data"] / wall > 0.2:
        yield "Batch construction is expensive. Try more workers or a prepared cache."
    if timing["optimizer"] / wall > 0.25:
        yield "Try fused AdamW on CUDA or accumulate gradients over more microbatches."
    if timing["synchronization"] / wall > 0.15:
        yield "Check rank imbalance and increase local batch size if memory permits."
    ratio = row.get("memory_fraction")
    if ratio and ratio > 0.85:
        yield "Reduce the token budget or enable gradient checkpointing."
    elif ratio and ratio < 0.5:
        yield "Increase the microbatch size while preserving the effective batch."
    if row["steps"] < 3:
        yield "Measure at least three steps to reduce the effect of kernel warmup."


def profile(recipe, *, device=None, settings=None, steps=3):
    if steps < 1:
        raise ValueError("steps must be positive")
    from .runs.inspect import last_event

    with TemporaryDirectory(prefix="puzuo-profile-") as folder:
        cmd = [
            sys.executable,
            "-m",
            "puzuo",
            "train",
            str(recipe),
            "--max-steps",
            str(steps),
        ]
        if device:
            cmd.extend(["--device", str(device)])
        for key, value in {
            **(settings or {}),
            "output": folder,
            "training.export_on_finish": False,
            "training.oom_retries": 0,
        }.items():
            cmd.extend(["--set", key + "=" + json.dumps(value)])
        child = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            env={**os.environ, "PUZUO_PROFILE": "1"},
        )
        if child.returncode:
            raise ValueError((child.stderr or child.stdout)[-1800:])
        paths = list(Path(folder).rglob("metrics.jsonl"))
        summary = last_event(paths[0], "training_summary") if paths else None
        if not summary:
            raise ValueError("profile ended without a training summary")
        timings = summary["timings"]
        timings["data"] = summary["batch_seconds"]
        available = summary["available_bytes"]
        peak = summary["peak_allocated_bytes"] or 0
        row = {
            "device": summary["device"],
            "steps": summary["step"],
            "last_loss": (last_event(paths[0], "train") or {}).get("loss"),
            "questions": summary["run_questions"],
            "questions_per_second": summary["questions_per_second"],
            "tokens_per_second": summary["forward_tokens"]
            / max(summary["training_seconds"], 1e-9),
            "seconds": timings,
            "peak_bytes": peak,
            "memory_fraction": peak / available if available else None,
            "backend": summary["backend"],
            "feature_cache_hit": summary["feature_cache_hit"],
            "feature_seconds": summary["feature_seconds"],
            "setup_seconds": summary["preparation_seconds"]
            + summary["model_setup_seconds"],
            "settings": settings or {},
        }
        row["suggestions"] = list(advice(row))
        return row


def candidates(recipe, device, settings, *, preserve=False):
    from .recipe.model_directory import load_model
    from .recipe.pipeline import overrides
    from .analysis import analyze
    from .core.backbones import runtime_device

    changes = overrides([key + "=" + json.dumps(v) for key, v in settings.items()])
    analysis = analyze(recipe, device=device, settings=changes)
    model = load_model(recipe, changes=changes)
    training = model.experiment.training
    length = analysis["tokens"]["maximum"]
    size = training["batch_size"]
    effective = size * training["gradient_accumulation"]
    cuda = runtime_device(device).type == "cuda"
    packed = (
        training["trainable"] != "head"
        and model.experiment.components["question_layout"] != "joint"
    )
    variants: list[dict[str, str | int | bool]] = [
        {},
        {"batch_size": 1, "gradient_checkpointing": True, "workers": 0},
    ]
    for factor in (2, 4, 8, 16):
        batch = min(effective, size * factor)
        while effective % batch:
            batch -= 1
        variants.append(
            {
                "batch_size": batch,
                "max_batch_tokens": batch * length,
                "gradient_checkpointing": factor in (4, 16),
                "attention_backend": "sdpa" if factor != 8 else "eager",
                "shared_prefix_training": packed and factor in (4, 16),
                "bf16_autocast": cuda and factor != 8,
                "workers": 2 if factor in (8, 16) else 0,
            }
        )
    for variant in variants:
        if variant:
            variant["gradient_accumulation"] = effective // variant["batch_size"]
        if preserve:
            auto = set(training.get("automatic_options", ()))
            if not {"batch_size", "gradient_accumulation"} <= auto:
                auto -= {"batch_size", "gradient_accumulation"}
            variant = {
                k: v
                for k, v in variant.items()
                if k in auto
                or k in ("workers", "max_batch_tokens")
                and k not in training
            }
        yield {**settings, **{"training." + k: v for k, v in variant.items()}}


def tune(
    recipe,
    *,
    device=None,
    settings=None,
    steps=3,
    trials=4,
    margin=0.15,
    objective="speed",
    preserve=False,
    lr_find=None,
):
    if not 0 <= margin < 1 or not 1 <= trials <= 6:
        raise ValueError("margin must be in [0,1) and trials between 1 and 6")
    results = []
    options = candidates(recipe, device, settings or {}, preserve=preserve)
    if lr_find:
        options = (
            {
                **(settings or {}),
                "training." + lr_find: 10 ** (-6 + i * 4 / max(1, trials - 1)),
            }
            for i in range(trials)
        )
    for candidate in options:
        try:
            measurement = profile(
                recipe, device=device, steps=steps, settings=candidate
            )
            measurement["accepted"] = (
                measurement["memory_fraction"] or 0
            ) <= 1 - margin
        except ValueError as exc:
            measurement = {"settings": candidate, "error": str(exc), "accepted": False}
        results.append(measurement)
        if len(results) >= trials:
            break
    winner = max(
        (r for r in results if r["accepted"]),
        key=lambda r: rank_trial(r, "quality" if lr_find else objective),
        default=None,
    )
    return {
        "trials": results,
        "margin": margin,
        "best": winner,
        "recommended": winner["settings"] if winner else None,
    }


def rank_trial(row, objective):
    rate = row["questions_per_second"]
    if objective in ("memory", "stable"):
        return (-row["peak_bytes"], rate)
    if objective == "quality":
        return (
            -(
                row.get("last_loss")
                if row.get("last_loss") is not None
                else float("inf")
            ),
            rate,
        )
    if objective == "balanced":
        return (rate / (1 + (row["memory_fraction"] or 0)), rate)
    return (rate, rate)
