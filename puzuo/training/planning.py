"""Explicit plans are additive to the existing backend and token planner."""

import json
import os
import sys

from ..recipe.pipeline import overrides


def auto_trials(args, config):
    if (
        args.resume
        or config.get("strategy") != "auto"
        or os.getenv("PUZUO_PROFILE") == "1"
        or int(os.getenv("WORLD_SIZE", "1")) > 1
    ):
        return False
    trials = config.get("plan_trials")
    if not trials or hasattr(args, "measurements"):
        return False
    from ..profiling import tune

    settings = overrides(args.settings, flat=True)
    report = tune(
        args.model,
        settings=settings,
        device=args.device,
        steps=config.get("plan_steps", 3),
        trials=trials,
        margin=1 - config["memory_utilization"],
        objective=config["optimize_for"],
        preserve=True,
    )
    if not report["best"]:
        raise ValueError(f"no training plan met memory_utilization: {report['trials']}")
    args.settings = [
        key + "=" + json.dumps(v) for key, v in report["recommended"].items()
    ]
    args.measurements = report
    return True


def save_plan(args, root, config, distributed, backend, amp, parallelism, progress):
    if config.get("strategy") != "auto" and not progress.micro_limit:
        return
    from torch import cuda

    device = distributed.device
    memory = cuda.mem_get_info(device) if device.type == "cuda" else (None, None)
    report = {
        "device": str(device),
        "available_bytes": memory[0],
        "total_bytes": memory[1],
        "world_size": distributed.world,
        "parallelism": parallelism,
        "backend": backend,
        "bf16_autocast": amp,
        "resume_microbatch_limit": progress.micro_limit,
        "effective_batch_ceiling": config["batch_size"]
        * config["gradient_accumulation"]
        * distributed.world,
        **{
            k: config.get(k)
            for k in (
                "optimize_for",
                "memory_utilization",
                "batch_size",
                "gradient_accumulation",
                "max_batch_tokens",
                "workers",
                "prefetch_factor",
                "shared_prefix_training",
                "bucket_window",
                "compile",
                "trainable",
                "gradient_checkpointing",
                "automatic_options",
            )
        },
        "measurements": getattr(args, "measurements", None),
    }
    path = root / "reports" / "planning.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"  Plan          {config.get('optimize_for', 'recovery')}  |  {parallelism}  |  {backend}  |  {path}"
    )


def check_modes(config, world):
    """Reject incompatible training modes before allocating weights or a run."""
    from ..core.catalog import selected_codes
    from ..core.contracts import Conflict, DiagnosticError

    dynamic = config.get("multi_task", "static") != "static"
    single_device = [
        "training." + key
        for key, enabled in (
            ("multi_task", dynamic),
            ("compile", config.get("compile")),
            ("ema_decay", "ema_decay" in config),
            ("swa_start", "swa_start" in config),
        )
        if enabled
    ]
    if world is not None and world > 1 and single_device:
        raise DiagnosticError(
            Conflict(
                "training.single_device",
                "training",
                f"{', '.join(single_device)} require a single device. Select one GPU or remove these options.",
                fields=("distributed.devices", *single_device),
            )
        )
    if dynamic and selected_codes("distillers"):
        raise DiagnosticError(
            Conflict.rule(
                "training.distillation",
                "training",
                "dynamic multi_task requires per-task losses without distillation",
                fields=("training.multi_task", "distillation"),
            )
        )
    if config.get("parameter_groups") or config.get("diagnostics"):
        from .sharding import use_fsdp

        if config.get("parallelism") in ("deepspeed", "fsdp") or (
            world is not None and use_fsdp(config, world)
        ):
            raise ValueError(
                "parameter_groups and gradient diagnostics require unsharded gradients"
            )


def recover_oom(args, config, attempt):
    from ..runs.checkpoints import checkpoint_directories, latest_resumable
    from ..runs.health import retry_settings

    size = getattr(args, "micro_limit", None) or config["batch_size"]
    if attempt > config.get("oom_retries", 0) or size <= 1:
        return False
    root = getattr(args, "retry_root", None)
    paths = (
        checkpoint_directories(root / "checkpoints")
        if root and (root / "checkpoints").exists()
        else []
    )
    if path := latest_resumable([*reversed(paths), args.resume]):
        args.model = None
        args.resume = path
        args.best = False
        args.settings = []
        args.micro_limit = max(1, size // 2)
        print(
            f"CUDA OOM. Resuming from {path} with microbatches <= {args.micro_limit} (attempt {attempt})",
            file=sys.stderr,
        )
        return True
    if args.resume:
        return False
    updated = retry_settings(config, attempt)
    print(
        f"CUDA OOM. No resumable checkpoint. Restarting from initial weights (attempt {attempt}): {updated}",
        file=sys.stderr,
    )
    replaced = {item.split("=", 1)[0] for item in updated}
    args.settings = [
        item for item in args.settings or [] if item.split("=", 1)[0] not in replaced
    ] + updated
    return True
