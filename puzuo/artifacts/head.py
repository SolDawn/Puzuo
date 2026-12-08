"""Save and restore head modules without serializing Python objects."""

import torch
from safetensors.torch import load_file, save_file

from . import HEAD_FILE


def save_head(directory, head):
    state = {
        key: value.detach().cpu().contiguous().clone()
        for key, value in head.state_dict().items()
    }
    save_file(state, directory / HEAD_FILE)


def load_head(directory, head):
    state = load_file(directory / HEAD_FILE)
    if not all(torch.isfinite(value).all() for value in state.values()):
        raise ValueError("decision head contains non-finite weights")
    try:
        head.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise ValueError(
            f"{directory}: decision head does not match its configuration"
        ) from exc
    return head
