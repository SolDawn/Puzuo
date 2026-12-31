"""Persist and restore state at completed optimizer steps."""

import random

import torch
import torch.distributed as dist
from ..core.tuning import Lifecycle

from ..artifacts.adapter import save_checkpoint_model
from ..artifacts.head import load_head
from ..formats import CHECKPOINT_FORMAT
from ..runs.checkpoints import publish_selection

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
    states: list[dict | None] | None = [None] * world if rank == 0 else None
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
    from ..runs.checkpoints import verify_files

    verify_files(directory, require_state=True)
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
    Lifecycle(tuning).call("resume", model, directory)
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
    publish_selection(path, progress, limit)
