"""Build the trainable model and its optimizer and schedule."""

import random
from time import monotonic
from typing import Any

import torch
from peft import get_peft_model
from transformers import get_cosine_schedule_with_warmup

from ..core.backbones import load_backbone, lora_config, missing_lora_targets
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
    loaded: Any = None
    if config["trainable"] != "head" or initial_ids:
        if distributed.rank == 0:
            print(f"Loading {base.name} on {distributed.world} rank(s)", flush=True)
        loaded = load_backbone(
            base,
            load_device,
            plan.backbone_config,
            initial_ids or None,
            attn_implementation=backend,
            attention=attention,
            full_precision=config["backbone_tuning"] == "full",
            execution_device=device,
        )
    backbone, initial_head = loaded if initial_ids else (loaded, None)
    tuning = config["backbone_tuning"]
    if tuning and config["gradient_checkpointing"]:
        backbone.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    pissa_seconds = None
    if tuning == "lora":
        targets = profile["lora_target_modules"]
        missing = missing_lora_targets(
            [name for name, _ in backbone.named_modules()], targets
        )
        if missing:
            raise ValueError(
                f"{profile['model_type']}: missing LoRA target modules: {', '.join(missing)}"
            )
        adapter = lora_config(config, targets)
        init = config.get("lora_init", "default")
        if init.startswith("pissa"):
            from ..artifacts.pissa import initialize_pissa

            start = monotonic()
            if distributed.rank == 0:
                print(
                    "Restoring PiSSA initial factors"
                    if resume
                    else f"Computing PiSSA initial factors ({init})",
                    flush=True,
                )
            backbone = initialize_pissa(
                backbone, adapter, init, root, resume, distributed
            )
            pissa_seconds = monotonic() - start
            if distributed.rank == 0:
                print(
                    f"PiSSA initialization took {pissa_seconds:.2f}s: {backbone.puzuo_pissa_timings}",
                    flush=True,
                )
        else:
            backbone = get_peft_model(backbone, adapter)
    elif tuning == "full":
        backbone.float()
    elif backbone is not None:
        backbone.requires_grad_(False)
    if backbone is not None:
        backbone.train(tuning is not None)
    head = build_head(
        head_config(plan.spec),
        plan.backbone_config.hidden_size,
        len(header["label_ids"]),
        device,
        initial_head,
    )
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
        readout=plan.template.readout_impl,
        tasks=plan.template.view_tasks,
    ), pissa_seconds


def training_optimizer(decider, config):
    groups = []
    if "lora_plus_lr_ratio" in config:
        params: dict[str, list[torch.nn.Parameter]] = {"lora_A": [], "lora_B": []}
        for name, param in decider.backbone.named_parameters():
            if param.requires_grad:
                group = next((key for key in params if key in name.split(".")), None)
                if group is None:
                    raise ValueError(
                        f"LoRA+ requires linear A/B adapter parameters, got {name}"
                    )
                params[group].append(param)
        for name, tensors in params.items():
            if not tensors:
                raise ValueError(f"LoRA+ found no {name} parameters")
            ratio = config["lora_plus_lr_ratio"] if name == "lora_B" else 1
            groups.append(
                {"name": name, "params": tensors, "lr": config["lora_lr"] * ratio}
            )
    elif config["backbone_tuning"]:
        name = "lora" if config["backbone_tuning"] == "lora" else "backbone"
        groups.append(
            {
                "name": name,
                "params": [p for p in decider.backbone.parameters() if p.requires_grad],
                "lr": config[name + "_lr"],
            }
        )
    head_parameters = [
        param for param in decider.head.parameters() if param.requires_grad
    ]
    if head_parameters:
        groups.append(
            {"name": "head", "params": head_parameters, "lr": config["head_lr"]}
        )
    optimizer = torch.optim.AdamW(
        groups,
        fused=config.get("fused_adamw"),
        weight_decay=config.get("weight_decay", 0.01),
    )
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
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, warmup_steps, schedule_steps
        )
        if distributed.rank == 0:
            print(
                f"cosine_schedule_steps={schedule_steps} warmup_steps={warmup_steps}",
                flush=True,
            )
    return total_steps, batch_counts, epoch_steps, scheduler, schedule_steps
