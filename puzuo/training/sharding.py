"""Full-tuning memory accounting, FSDP2 parameter groups and distributed checkpoints."""

from concurrent.futures import Future
from functools import partial
import json
import os
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    get_model_state_dict,
    get_optimizer_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)
from torch.distributed.fsdp import (
    MixedPrecisionPolicy,
    CPUOffloadPolicy,
    fully_shard,
    register_fsdp_forward_method,
)

from ..core.tuning import Lifecycle
from ..core.backbones import backbone_adapter
from ..core.heads import build_head, head_config
from ..formats import CHECKPOINT_FORMAT
from ..runs.checkpoints import publish_selection, complete_shards

GIB = 2**30
INITIAL_CHECKPOINT_WRITE_BYTES_PER_SECOND = GIB


def use_fsdp(config, world):
    strategy = config.get("parallelism", "auto")
    if strategy == "fsdp" and world == 1:
        raise ValueError(
            "training.parallelism: fsdp requires a distributed launch with at least two GPUs"
        )
    from ..core.catalog import plugin

    optimizer, _ = plugin("optimizers", "adamw")
    return (
        world > 1
        and getattr(optimizer, "supports_fsdp", True)
        and (
            strategy == "fsdp"
            or (strategy == "auto" and config["backbone_tuning"] == "full")
        )
        and getattr(Lifecycle(config["backbone_tuning"]), "supports_fsdp", False)
    )


def full_memory_budget(config, distributed):
    sharded = use_fsdp(config, distributed.world)
    if (
        distributed.device.type != "cuda"
        or config["backbone_tuning"] != "full"
        or config.get("cpu_offload")
    ):
        return None
    free, _ = torch.cuda.mem_get_info(distributed.device)
    free += torch.cuda.memory_reserved(
        distributed.device
    ) - torch.cuda.memory_allocated(distributed.device)
    available = torch.tensor(free, device=distributed.device, dtype=torch.int64)
    if distributed.world > 1:
        dist.all_reduce(available, op=dist.ReduceOp.MIN)
    return available.item(), distributed.world if sharded else 1


def check_full_memory(plan, header, config, budget):
    if budget is None:
        return
    available, copies = budget
    adapter = backbone_adapter(plan.profile["model_type"])
    with torch.random.fork_rng(devices=[]), torch.device("meta"):
        backbone = adapter.meta_model(plan.backbone_config)
        head = build_head(
            head_config(plan.spec),
            plan.backbone_config.hidden_size,
            len(header["label_ids"]),
            "meta",
        )
    backbone_count = sum(p.numel() for p in backbone.parameters())
    head_count = sum(p.numel() for p in head.module.parameters())
    updated = backbone_count + (head_count if config["trainable"] == "all" else 0)
    # FP32 weights plus gradients and both AdamW moments. Exclude transient
    # allocations: this check rejects only a provably insufficient budget.
    minimum = (4 * (backbone_count + head_count) + 12 * updated) // copies
    gib = GIB
    if minimum > available:
        raise ValueError(
            f"full tuning needs at least {minimum / gib:.2f} GiB per GPU for FP32 parameters, gradients "
            f"and AdamW state; least available: {available / gib:.2f} GiB. Use more FSDP ranks or LoRA."
        )
    print(
        f"Full tuning: at least {minimum / gib:.2f} GiB/GPU before activations and temporary buffers"
    )


def shard_decider(decider, config, *, amp=False):
    # Native transformer blocks declare their boundaries. For conditional
    # forwards (paired views, packed recurrent layers), ranks can take different
    # paths through those blocks. Gather at the enclosing decision forward.
    if getattr(decider.head, "task_scorers", None):
        decider.head.sharded = True
    backbone = decider.backbone
    block_names = set(getattr(backbone, "_no_split_modules", ()) or ())
    hybrid = set(getattr(backbone.config, "layer_types", None) or ()) - {
        "full_attention"
    }
    mixed = amp and bool(config.get("optimize_for"))
    policy = (
        MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        if mixed
        else MixedPrecisionPolicy()
    )
    offload: dict[str, Any] = (
        {"offload_policy": CPUOffloadPolicy()} if config.get("cpu_offload") else {}
    )
    blocks = 0
    if not config["choice_consistency_weight"] and not (
        config["shared_prefix_training"] and hybrid
    ):
        for layer in list(backbone.modules()):
            if type(layer).__name__ in block_names:
                fully_shard(
                    layer, reshard_after_forward=True, mp_policy=policy, **offload
                )
                blocks += 1
    # Keep the root (including the scoring head) in its original precision.
    fully_shard(decider, reshard_after_forward=True, **offload)
    register_fsdp_forward_method(decider, "validation_scores")
    return mixed and blocks > 0


def clip_offloaded_grads(parameters, limit, device):
    """Only FSDP shards reside on the host. Reduce a single scalar over NCCL."""
    shards = [p.grad.to_local() for p in parameters if p.grad is not None]
    squared = sum((g.float().norm().square() for g in shards), torch.zeros(()))
    global_sum = squared.to(device)
    dist.all_reduce(global_sum)
    norm = global_sum.sqrt().cpu()
    if not torch.isfinite(norm):
        raise RuntimeError("nonfinite gradient norm in CPU-offloaded shards")
    scale = (limit / (norm + 1e-6)).clamp(max=1.0)
    for g in shards:
        g.mul_(scale)
    return norm


def host_memory_available():
    try:
        available = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        # Honor cgroup v2 memory limits on container and scheduler-managed hosts.
        groups = Path("/proc/self/cgroup")
        if groups.is_file():
            for line in groups.read_text().splitlines():
                if not line.startswith("0::"):
                    continue
                location = PurePosixPath(line[3:])
                root = Path("/sys/fs/cgroup")
                for group in (location, *location.parents):
                    if ".." in group.parts:
                        continue
                    directory = root.joinpath(*group.parts[1:])
                    limit = directory / "memory.max"
                    if limit.is_file():
                        capacity = limit.read_text().strip()
                        if capacity != "max":
                            available = min(
                                available,
                                int(capacity)
                                - int((directory / "memory.current").read_text()),
                            )
        return max(0, available)
    except (OSError, ValueError):
        return 0


def checkpoint_snapshot_bytes(model):
    return sum(
        p.numel() * p.element_size() * (3 if p.requires_grad else 1)
        for p in model.parameters()
    )


def checkpoint_can_overlap(compute_seconds, snapshot_bytes, previous_write):
    # Before the first write, estimate at one GiB per second. Use measured
    # storage latency after any synchronous or overdue save.
    needed = (
        snapshot_bytes / INITIAL_CHECKPOINT_WRITE_BYTES_PER_SECOND
        if previous_write is None
        else previous_write / 2
    )
    return compute_seconds >= max(0.1, needed)


def background_checkpoint_group(snapshot_bytes, distributed):
    if not dist.is_gloo_available():
        return None
    # Estimate a complete model and optimizer on this host, plus working space.
    # Logical parameter sizes remain valid even if their local FSDP shards are empty.
    enough = host_memory_available() >= 2 * snapshot_bytes + GIB
    ready = torch.tensor(int(enough), device=distributed.device)
    dist.all_reduce(ready, op=dist.ReduceOp.MIN)
    return dist.new_group(backend="gloo") if ready.item() else None


def stage_sharded(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"checkpoint already exists: {path}")
    return TemporaryDirectory(dir=path.parent, prefix=".sharded-")


def publish_sharded(pending, path, state, limit):
    parts = {
        part.name: part.stat().st_size for part in (pending / "shards").glob("*.distcp")
    }
    if not parts:
        raise ValueError(f"no model shards written for {path}")
    (pending / "shards/files.json").write_text(json.dumps(parts, sort_keys=True))
    if state is not None:
        torch.save(state, pending / "training_state.pt")
    from ..runs.checkpoints import seal

    seal(pending)
    pending.rename(path)
    publish_selection(path, state["progress"] if state else {}, limit)


def publish_after_write(written, published: Future[None], publish):
    try:
        written.result()
        publish()
    except BaseException as exc:
        published.set_exception(exc)
    else:
        published.set_result(None)


def save_sharded(
    path,
    model,
    optimizer,
    scheduler,
    identity,
    progress,
    rng,
    limit,
    distributed,
    *,
    background=None,
):
    # All ranks write into one unpublished directory on the run filesystem.
    # The rank-zero rename publishes weights and resumable state together.
    staging = None

    def prepare():
        nonlocal staging
        staging = stage_sharded(path)

    distributed.on_primary(prepare)
    pending = (
        Path(distributed.broadcast([staging.name if staging else None])) / "checkpoint"
    )
    state = None
    job = None
    published: Future[None] | None = (
        Future() if background is not None and distributed.rank == 0 else None
    )

    def cleanup():
        if staging is not None:
            staging.cleanup()

    def publish():
        publish_sharded(pending, path, state, limit)

    def complete():
        try:
            if job is not None:
                job.result()
                distributed.on_primary(
                    published.result if published is not None else lambda: None
                )
            else:
                distributed.on_primary(publish)
        except dcp.CheckpointException as exc:
            raise RuntimeError(f"failed to save checkpoint {path}: {exc}") from exc
        finally:
            cleanup()

    try:
        weights: dict[str, Any] = {"model": get_model_state_dict(model)}
        if limit:
            weights["optimizer"] = get_optimizer_state_dict(model, optimizer)
            if distributed.rank == 0:
                state = {
                    "format": CHECKPOINT_FORMAT,
                    "identity": identity,
                    "progress": dict(progress),
                    "scheduler": scheduler.state_dict() if scheduler else None,
                    "rng": rng,
                }
        if background is not None:
            # DCP stages the tensors on CPU before returning the future. The
            # writer uses its own process group while GPU training resumes.
            write = dcp.async_save(
                weights, checkpoint_id=pending / "shards", process_group=background
            )
            job = write if isinstance(write, Future) else write.upload_completion
            if published is not None:
                job.add_done_callback(
                    partial(publish_after_write, published=published, publish=publish)
                )
            return complete
        dcp.save(weights, checkpoint_id=pending / "shards")
    except BaseException:
        cleanup()
        raise
    complete()


def restore_sharded(path, model, optimizer, scheduler, state):
    if not complete_shards(path / "shards"):
        raise ValueError(f"{path}: incomplete distributed checkpoint")
    weights: dict[str, Any] = {
        "model": get_model_state_dict(model),
        "optimizer": get_optimizer_state_dict(model, optimizer),
    }
    dcp.load(weights, checkpoint_id=path / "shards")
    set_model_state_dict(model, weights["model"])
    set_optimizer_state_dict(model, optimizer, weights["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(state["scheduler"])
