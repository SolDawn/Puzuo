"""Persist the initial low-rank factors needed to reconstruct a PiSSA residual."""

from copy import deepcopy
import json
import math
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import monotonic

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from ..core.backbones import missing_lora_targets
from ..recipe.configuration import file_sha256
from . import PISSA_CHECKSUM, PISSA_INITIAL


def checked_initial(checkpoint):
    path = checkpoint.parent.parent / PISSA_INITIAL
    expected = (checkpoint / PISSA_CHECKSUM).read_text().strip()
    if file_sha256(path) != expected:
        raise ValueError(f"{path}: PiSSA initial factor checksum mismatch")
    return path


def layer_config(config, name):
    if not config.rank_pattern and not config.alpha_pattern:
        return config
    import re

    entry = deepcopy(config)
    key = re.escape(name.removeprefix("base_model.model."))
    entry.r = config.rank_pattern.get(key, config.r)
    entry.lora_alpha = config.alpha_pattern.get(key, config.lora_alpha)
    entry.rank_pattern = {}
    entry.alpha_pattern = {}
    return entry


def projections(model, targets, rank, config=None):
    modules = dict(model.named_modules())
    missing = missing_lora_targets(modules, sorted(targets))
    if missing:
        raise ValueError(f"unmatched PiSSA target modules: {', '.join(missing)}")
    layers = {}
    for name, layer in modules.items():
        if not any(name == target or name.endswith("." + target) for target in targets):
            continue
        if not isinstance(layer, torch.nn.Linear):
            raise ValueError(f"PiSSA requires linear projection weights at {name}")
        if (rank if config is None else layer_config(config, name).r) > min(
            layer.weight.shape
        ):
            raise ValueError(
                f"training.lora_rank exceeds the smaller PiSSA projection dimension at {name}"
            )
        # The PEFT adapter checkpoint namespace. Store names independently of the active adapter.
        layers["base_model.model." + name] = layer
    if not layers:
        raise ValueError("PiSSA requires at least one linear projection")
    return layers


def scaling(config):
    return config.lora_alpha / (math.sqrt(config.r) if config.use_rslora else config.r)


@torch.no_grad()
def save_initial(layers, path, config, mode, timings=None):
    from peft import get_peft_model, get_peft_model_state_dict

    # Let PEFT initialize one projection at a time. Its residual writes can only
    # touch this temporary layer; the live base and other DDP ranks stay intact.
    scales = {}
    timings = {} if timings is None else timings
    factors = {}
    for name, layer in layers.items():
        init = deepcopy(layer_config(config, name))
        init.target_modules = {"projection"}
        init.init_lora_weights = mode
        scales[name] = scaling(init)
        start = monotonic()
        temporary = torch.nn.ModuleDict({"projection": deepcopy(layer)})
        if layer.weight.is_cuda:
            torch.cuda.synchronize(layer.weight.device)
        timings["copy_projection"] = (
            timings.get("copy_projection", 0.0) + monotonic() - start
        )
        start = monotonic()
        wrapped = get_peft_model(temporary, init)
        if layer.weight.is_cuda:
            torch.cuda.synchronize(layer.weight.device)
        timings["peft_initialization"] = (
            timings.get("peft_initialization", 0.0) + monotonic() - start
        )
        start = monotonic()
        state = get_peft_model_state_dict(wrapped, save_embedding_layers=False)
        for side in ("A", "B"):
            factors[name + "." + side] = (
                state[f"base_model.model.projection.lora_{side}.weight"]
                .detach()
                .float()
                .cpu()
            )
        del wrapped, temporary, state
        timings["extract_factors"] = (
            timings.get("extract_factors", 0.0) + monotonic() - start
        )
    start = monotonic()
    save_file(
        factors,
        path,
        metadata={"scales": json.dumps(scales, sort_keys=True)},
    )
    timings["write_factors"] = monotonic() - start


def subtract_initial(weight, a, b, scale):
    # Eager FP32 multiply then add in rank order gives CPU export and GPU
    # training the same rounding, independently of BLAS, TF32 and tile size.
    a = a.to(weight.device)
    scaled_b = b.to(weight.device) * scale
    tile_rows = max(1, (4 * 1024 * 1024) // weight.shape[1])
    for start in range(0, weight.shape[0], tile_rows):
        block = weight[start : start + tile_rows]
        left = scaled_b[start : start + tile_rows]
        product = torch.empty_like(block, dtype=torch.float32)
        delta = torch.zeros_like(product)
        for k in range(a.shape[0]):
            torch.mul(left[:, k : k + 1], a[k], out=product)
            delta.add_(product)
        torch.sub(block, delta, out=product)
        block.copy_(product)


@torch.no_grad()
def apply_initial(layers, path, config, *, initialize_adapter=False):
    state = {}
    with safe_open(path, framework="pt", device="cpu") as entry:
        scales = json.loads(entry.metadata()["scales"])
        if layers.keys() != scales.keys():
            raise ValueError(
                "PiSSA initial factors do not match the selected projections"
            )
        for name, layer in layers.items():
            a, b = entry.get_tensor(name + ".A"), entry.get_tensor(name + ".B")
            settings = layer_config(config, name)
            scale = scaling(settings)
            if (
                scale != scales[name]
                or a.shape != (settings.r, layer.in_features)
                or b.shape != (layer.out_features, settings.r)
            ):
                raise ValueError(f"incompatible PiSSA rank or scaling at {name}")
            subtract_initial(layer.weight, a, b, scale)
            if initialize_adapter:
                state[name + ".lora_A.weight"] = a
                state[name + ".lora_B.weight"] = b
    return state


def initialize_pissa(model, config, mode, root, resume, distributed):
    from peft import (
        get_peft_model,
        get_peft_model_state_dict,
        set_peft_model_state_dict,
    )

    layers = projections(model, config.target_modules, config.r, config)
    dest = root / PISSA_INITIAL

    timings = {}

    def publish():
        with TemporaryDirectory(dir=root, prefix=".pissa-") as tmp:
            pending = Path(tmp) / PISSA_INITIAL
            if resume is None:
                devices = (
                    [distributed.device] if distributed.device.type == "cuda" else []
                )
                with torch.random.fork_rng(devices=devices):
                    save_initial(layers, pending, config, mode, timings)
            else:
                start = monotonic()
                copyfile(checked_initial(resume), pending)
                timings["restore_factors"] = monotonic() - start
            pending.replace(dest)

    distributed.on_primary(publish)
    start = monotonic()
    state = apply_initial(layers, dest, config, initialize_adapter=True)
    if distributed.device.type == "cuda":
        torch.cuda.synchronize(distributed.device)
    timings["rebuild_residual"] = monotonic() - start
    start = monotonic()
    wrapped = get_peft_model(model, config)
    if (
        state.keys()
        != get_peft_model_state_dict(wrapped, save_embedding_layers=False).keys()
    ):
        raise ValueError("PEFT adapter keys differ from the saved PiSSA projections")
    set_peft_model_state_dict(wrapped, state)
    if distributed.device.type == "cuda":
        torch.cuda.synchronize(distributed.device)
    timings["install_adapter"] = monotonic() - start
    start = monotonic()
    wrapped.puzuo_pissa_sha256 = file_sha256(dest)
    timings["checksum"] = monotonic() - start
    wrapped.puzuo_pissa_timings = timings
    return wrapped
