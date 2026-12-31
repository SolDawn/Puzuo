"""Resolve optional fast paths against the current device and batch."""

import torch
import torch.distributed as dist

from ..core.tuning import Lifecycle
from ..core.attention import native_visibility
from ..core.backbones import (
    BIDIRECTIONAL_VARLEN,
    CAUSAL_VARLEN,
    VARLEN_BACKENDS,
    backbone_adapter,
)
from ..core.flash_blocks import flash_blocks_attention
from .sampling import UnbalancedBatches, training_batches


def training_backend(plan, config, device):
    auto = config.get("automatic_options", ())
    amp = config["bf16_autocast"]
    if "bf16_autocast" in auto:
        amp = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    from ..core.catalog import plugin
    from ..core.attention import check_attention_path
    from ..core.backbones import validate_attention_backend

    factory, options = plugin("backends", "transformers")
    backend = factory.resolve(plan, config, device, amp, automatic_backend, options)
    if not isinstance(backend, str) or not backend:
        raise ValueError("backend.resolve must return a kernel name")
    if backend in VARLEN_BACKENDS:
        if backend != automatic_backend(plan, config, device, amp):
            raise ValueError("incompatible automatic variable-length attention backend")
    else:
        validate_attention_backend(
            plan.profile, plan.template.attention, backend, device
        )
    check_attention_path(
        backbone_adapter(plan.profile["model_type"]), plan.template.attention, backend
    )
    return backend, amp


def automatic_backend(plan, config, device, amp):
    auto = config.get("automatic_options", ())
    backend = config["attention_backend"]
    if not native_visibility():
        return backend
    attention = plan.template.attention
    adapter = backbone_adapter(plan.profile["model_type"])
    candidate = None
    if attention == "causal" and adapter.supports_causal_varlen:
        candidate = CAUSAL_VARLEN
    elif attention == "bidirectional" and adapter.supports_bidirectional_varlen(
        plan.backbone_config
    ):
        candidate = BIDIRECTIONAL_VARLEN
    if (
        "attention_backend" in auto
        and device.type == "cuda"
        and torch.cuda.get_device_capability(device)[0] in (8, 9)
        and candidate is not None
        and (
            amp
            or (
                not getattr(
                    Lifecycle(config["backbone_tuning"]), "full_precision", False
                )
                and getattr(plan.backbone_config, "puzuo_backbone_dtype", None)
                != "float32"
            )
        )
    ):
        cfg = plan.backbone_config
        width = (
            getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        )
        if width <= 256 and width % 8 == 0:
            try:
                from flash_attn import flash_attn_varlen_func
            except (ImportError, OSError):
                pass
            else:
                from transformers import AttentionInterface

                if callable(flash_attn_varlen_func):
                    AttentionInterface.register(candidate, flash_blocks_attention)
                    backend = candidate
    return backend


def automatic_batching(
    rows, config, model_config, trainable, distributed, backend, amp
):
    automatic = config.get("automatic_options", ())
    device, world = distributed.device, distributed.world
    if (
        "batch_size" not in automatic
        or device.type != "cuda"
        or config["trainable"] == "head"
    ):
        return {}
    hidden = getattr(model_config, "hidden_size", None)
    intermediate = getattr(model_config, "intermediate_size", None)
    layers = getattr(model_config, "num_hidden_layers", None)
    if (
        not isinstance(hidden, int)
        or not isinstance(intermediate, int)
        or not isinstance(layers, int)
    ):
        return {}
    if min(hidden, intermediate, layers) <= 0:
        return {}
    units = getattr(rows, "joint_units", None)
    count = len(units) if units is not None else len(rows)
    free, _ = torch.cuda.mem_get_info(device)
    reserve = 3 * sum(
        (p.to_local() if hasattr(p, "to_local") else p).nbytes for p in trainable
    )
    if any(hasattr(p, "to_local") for p in trainable):
        reserve += sum(p.numel() * p.element_size() for p in trainable)
    profile = config["optimize_for"]
    fraction, ceiling = {
        "quality": (0.18, 4),
        "stable": (0.1, 2),
        "memory": (0.12, 2),
        "balanced": (0.25, 4),
        "speed": (0.40, 8),
    }[profile]
    longest = getattr(rows, "longest", None) or max(
        max(row.length, row.pair_length) for row in rows.metadata
    )
    attention = 0 if backend in VARLEN_BACKENDS else longest
    bytes_per_token = (
        layers * (hidden * 12 + intermediate * 6 + attention) * (2 if amp else 4)
    )
    budget = int(
        max(0, free * config.get("memory_utilization", 1) - reserve)
        * fraction
        / bytes_per_token
    )
    if world > 1:
        pooled = torch.tensor(budget, device=device, dtype=torch.int64)
        dist.all_reduce(pooled, op=dist.ReduceOp.MIN)
        budget = int(pooled.item())
    capacity = min(ceiling, count // world)
    if capacity <= 1 or budget <= 0:
        return {}
    settings = {
        "batch_size": capacity,
        "max_batch_tokens": min(budget, config.get("max_batch_tokens", budget)),
    }
    # Use a larger length-sorting window for uneven data. Respect user windows
    # and keep the original shuffling for homogeneous or streaming workloads.
    if (
        "bucket_window" not in config
        and hasattr(rows, "metadata")
        and count > 128
        and not config.get("shared_prefix_training")
        and longest >= 2 * (sum(r.length for r in rows.metadata) / len(rows.metadata))
    ):
        settings["bucket_window"] = min(512, count)
    if world > 1:
        settings["keep_all_examples"] = True
    if world > 1 or "gradient_accumulation" in automatic:
        try:
            batches = training_batches(
                rows, {**config, **settings}, config["seed"], 0, world, backend=backend
            )
        except UnbalancedBatches:
            return {}
        if "gradient_accumulation" in automatic:
            typical = count / (len(batches) * world)
            settings["gradient_accumulation"] = max(
                1, round(config["gradient_accumulation"] / typical)
            )
    return settings


class RecomputePolicy:
    def __init__(self, decider, config, device, parameters):
        self.layers = []
        self.limit = 0
        self.active = bool(
            config["gradient_checkpointing"] and config["backbone_tuning"]
        )
        self.packed_batches = self.recomputed_batches = self.batches = 0
        backbone = decider.backbone
        self.varlen = (
            backbone is not None
            and backbone.config._attn_implementation in VARLEN_BACKENDS
        )
        if (
            not self.active
            or "gradient_checkpointing" not in config.get("automatic_options", ())
            or device.type != "cuda"
            or config["optimize_for"] in ("memory", "stable")
        ):
            return
        # Account for full-sized optimizer moments, gradients and AdamW temporaries before the first step.
        free, _ = torch.cuda.mem_get_info(device)
        budget = max(
            0,
            free * config.get("memory_utilization", 1)
            - 4
            * sum(
                (p.to_local() if hasattr(p, "to_local") else p).nbytes
                for p in parameters
            ),
        )
        cfg = backbone.config
        if not all(
            getattr(cfg, key, None)
            for key in ("hidden_size", "intermediate_size", "num_hidden_layers")
        ):
            return
        bytes_per_token = (
            cfg.num_hidden_layers
            * (cfg.hidden_size * 12 + cfg.intermediate_size * 6)
            * 2
        )
        fraction = 0.55 if config["optimize_for"] == "speed" else 0.28
        self.limit = int(budget * fraction / bytes_per_token)
        self.layers = [
            layer
            for layer in backbone.modules()
            if getattr(layer, "gradient_checkpointing", False)
        ]

    def should_recompute(self, batch):
        if self.varlen:
            slots = batch.token_counts()[1]
        else:
            slots = (batch.packed.ids if batch.packed else batch.main[0]).numel()
            if batch.paired is not None:
                slots += (
                    batch.packed_paired.ids if batch.packed_paired else batch.paired[0]
                ).numel()
        return slots > self.limit

    def configure(self, batch, shared=None):
        if self.layers:
            self.active = self.should_recompute(batch) if shared is None else shared
            for layer in self.layers:
                layer.gradient_checkpointing = self.active
        self.batches += 1
        self.recomputed_batches += int(self.active)
        self.packed_batches += int(batch.packed is not None)
