"""Persist and restore state at completed optimizer steps."""

import random
from shutil import rmtree

import torch
import torch.distributed as dist
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file, load_model

from ..artifacts.adapter import save_checkpoint_model
from ..artifacts.head import load_head
from ..formats import CHECKPOINT_FORMAT
from ..runs.checkpoints import checkpoint_directories

RUN_CONTROLS = {
    "epochs",
    "max_steps",
    "logging_steps",
    "save_steps",
    "save_total_limit",
    "eval_steps",
    "eval_batch_size",
    "export_on_finish",
}


def gather_rng(device, rank, world):
    state = {
        "python": random.getstate(),
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }
    if world == 1:
        return [state]
    states = [None] * world if rank == 0 else None
    dist.gather_object(state, states, dst=0)
    return states


def restore_rng(state, device):
    random.setstate(state["python"])
    torch.set_rng_state(state["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def read_checkpoint(directory):
    path = directory / "training_state.pt"
    if not path.is_file():
        raise ValueError(f"{directory} has no resumable training state")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{directory}: unsupported training checkpoint format")
    return state


def check_checkpoint_identity(directory, state, identity):
    mismatches = [
        key for key, value in identity.items() if state["identity"].get(key) != value
    ]
    if mismatches:
        raise ValueError(
            f"{directory}: training checkpoint differs in {', '.join(mismatches)}"
        )


def restore_checkpoint(directory, state, model, head, optimizer, scheduler):
    tuning = state["identity"]["training_settings"]["backbone_tuning"]
    if tuning == "full":
        load_model(model, directory / "backbone.safetensors")
    elif tuning == "lora":
        weights = load_file(directory / "adapter_model.safetensors")
        if weights.keys() != get_peft_model_state_dict(model).keys():
            raise ValueError(
                f"{directory}: checkpoint LoRA weights do not match the model"
            )
        set_peft_model_state_dict(model, weights)
    load_head(directory, head)
    optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(state["scheduler"])


def save_checkpoint(
    path, model, head, identity, progress, optimizer, scheduler, rng, limit, *, tuning
):
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"checkpoint already exists: {path}")
    state = None
    if limit:
        state = {
            "format": CHECKPOINT_FORMAT,
            "identity": identity,
            "progress": progress,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler else None,
            "rng": rng,
        }
    save_checkpoint_model(path, model, head, training_state=state, tuning=tuning)
    for stale in checkpoint_directories(path.parent)[: -max(1, limit)]:
        rmtree(stale)
