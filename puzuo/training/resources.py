"""Build the trainable model and its optimizer and schedule."""

import random
from ..core.catalog import plugin
from ..core.tuning import Lifecycle
from typing import Any

import torch


from ..cli.terminal import fields, quantity
from ..core.backbones import load_backbone
from ..core.heads import build_head, head_config
from .session import TrainingDecider, training_batches
from .sharding import use_fsdp


def build_training_model(
    plan, base, header, config, distributed, backend, amp, root, resume
):
    device = distributed.device
    attention = header["attention"]
    initial_ids = header["init_label_ids"]
    profile = plan.profile
    random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if device.type == "cuda" and config["attention_backend"] == "sdpa":
        # The cuDNN SDPA backward can produce non-finite gradients in BF16 Qwen2 training.
        torch.backends.cuda.enable_cudnn_sdp(False)
    sharded = use_fsdp(config, distributed.world)
    load_device = torch.device("cpu") if sharded else device
    tuner = Lifecycle(config["backbone_tuning"])
    if (
        distributed.world > 1
        and not sharded
        and not getattr(tuner, "supports_ddp", False)
    ):
        raise ValueError("selected tuner does not support DDP. Use one device.")
    loaded: Any = None
    if config["trainable"] != "head" or initial_ids or plan.template.network_inputs:
        if distributed.rank == 0:
            print(
                fields("Loading", base.name, quantity(distributed.world, "rank")),
                flush=True,
            )
        loaded = load_backbone(
            base,
            load_device,
            plan.backbone_config,
            initial_ids or None,
            attn_implementation=backend,
            attention=attention,
            full_precision=sharded or getattr(tuner, "full_precision", False),
            execution_device=device,
            **tuner.loading(device, training=True),
        )
    backbone, initial_head = loaded if initial_ids else (loaded, None)
    tuning = config["backbone_tuning"]
    if tuning and config["gradient_checkpointing"]:
        backbone.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    backbone, pissa_seconds = tuner.call(
        "apply", backbone, (config, profile, distributed, root, resume)
    )
    if backbone is not None:
        backbone.train(tuning is not None)
    head = build_head(
        head_config(plan.spec),
        plan.backbone_config.hidden_size,
        len(header["label_ids"]),
        device,
        initial_head,
    )
    graph = getattr(head.module, "token_graph", None)
    if graph is not None and config.get("optimize_for") == "memory":
        graph.max_streams_per_call = 1
    head.module.requires_grad_(config["trainable"] != "backbone").train(
        config["trainable"] != "backbone"
    )
    return TrainingDecider(
        backbone,
        head,
        device,
        attention,
        bf16_autocast=amp,
        ordinal_weight=config["ordinal_loss_weight"],
        consistency_weight=config["choice_consistency_weight"],
        task_weights=config.get("task_weights"),
        task_losses=plan.spec.get("task_losses"),
        readout=plan.template.readout_impl,
        tasks=plan.template.view_tasks,
    ), pissa_seconds


def layer_groups(groups, backbone, decay):
    from ..core.adaptation import layer_index

    depth = backbone.config.num_hidden_layers
    indices = {id(p): layer_index(name) for name, p in backbone.named_parameters()}
    for group in groups:
        by_layer: dict[Any, list] = {}
        for p in group["params"]:
            by_layer.setdefault(indices[id(p)], []).append(p)
        for index, params in by_layer.items():
            factor = decay ** (depth - 1 - index) if index is not None else 1.0
            suffix = f"block{index}" if index is not None else "other"
            yield {
                **group,
                "name": f"{group['name']}_{suffix}",
                "params": params,
                "lr": group["lr"] * factor,
            }


def training_optimizer(decider, config):
    tuner = Lifecycle(config["backbone_tuning"])
    groups = [
        {**group, "params": list(group["params"])}
        for group in tuner.call("groups", decider.backbone, config)
    ]
    params = [id(p) for group in groups for p in group["params"]]
    expected = (
        {id(p) for p in decider.backbone.parameters() if p.requires_grad}
        if decider.backbone is not None
        else set()
    )
    if len(params) != len(expected) or set(params) != expected:
        raise ValueError(
            "tuner optimizer groups must cover each trainable backbone parameter exactly once"
        )
    if "layer_decay" in config:
        groups = list(layer_groups(groups, decider.backbone, config["layer_decay"]))
    head_parameters = [
        param for param in decider.head.parameters() if param.requires_grad
    ]
    if head_parameters:
        groups.append(
            {"name": "head", "params": head_parameters, "lr": config["head_lr"]}
        )
    factory, options = plugin("optimizers", "adamw")
    if rules := config.get("parameter_groups"):
        from .optimization import component_groups

        groups = component_groups(groups, decider, rules)
    optimizer = factory.build(groups, config, options)
    return optimizer, [param for group in groups for param in group["params"]]


def training_schedule(
    config, max_steps, optimizer, rows, distributed, backend, *, fallback=None
):
    batch_counts = [
        len(
            training_batches(
                rows,
                config,
                config["seed"] + epoch,
                distributed.rank,
                distributed.world,
                backend=backend,
                fallback=fallback,
            )
        )
        for epoch in range(config["epochs"])
    ]
    accumulation = config["gradient_accumulation"]
    epoch_steps = [(count + accumulation - 1) // accumulation for count in batch_counts]
    total_steps = sum(epoch_steps)
    if max_steps is not None:
        total_steps = min(total_steps, max_steps)
    scheduler = schedule_steps = None
    if (warmup_ratio := config.get("cosine_warmup_ratio")) is not None:
        schedule_steps = config.get("cosine_schedule_steps", total_steps)
        if type(schedule_steps) is not int or schedule_steps < total_steps:
            raise ValueError(
                "cosine_schedule_steps must be an integer at least as large as the run's step limit"
            )
        warmup_steps = round(schedule_steps * warmup_ratio)
        factory, options = plugin("schedulers", "cosine")
        scheduler = factory.build(optimizer, warmup_steps, schedule_steps, options)
        if distributed.rank == 0:
            print(
                fields(
                    config.get("schedule_name", "cosine").title(),
                    quantity(schedule_steps, "step"),
                    f"warmup {warmup_steps}",
                ),
                flush=True,
            )
    return total_steps, batch_counts, epoch_steps, scheduler, schedule_steps
