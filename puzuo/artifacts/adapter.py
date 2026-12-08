"""Persist the backbone updates and head selected by a training recipe."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_model, save_model

from ..runs.checkpoints import complete_shards
from ..recipe.assembly import resolve_model_backbone
from ..core.backbones import load_backbone, lora_config, serving_backend
from ..core.heads import build_head, head_config
from ..data.prepared import check_base
from . import PISSA_CHECKSUM
from .head import load_head, save_head


def load_checkpoint_model(
    directory,
    definition,
    device,
    base,
    *,
    attention_backend=None,
    cpu_shard_restore=False,
):
    from peft import PeftModel

    prepared = definition["prepared_header"]
    check_base(base, prepared)
    spec = definition["decision"]
    config, profile = resolve_model_backbone(base, spec)
    tuning = definition["training"]["backbone_tuning"]
    backend = serving_backend(profile, prepared["attention"], device, attention_backend)
    if cpu_shard_restore:
        # Full shards supply every trained parameter. Construct the CPU decoder
        # from its config, avoiding a second copy of the original base weights.
        from accelerate import init_empty_weights
        from transformers import AutoModel

        with init_empty_weights(include_buffers=False):
            backbone = AutoModel.from_config(
                config,
                dtype=torch.float32,
                attn_implementation=backend,
                trust_remote_code=False,
            )
    else:
        backbone = load_backbone(
            base,
            device,
            config,
            attn_implementation=backend,
            attention=prepared["attention"],
            full_precision=tuning == "full",
        )
    head = build_head(
        head_config(spec),
        backbone.config.hidden_size,
        len(prepared["label_ids"]),
        device,
    )
    if tuning == "full" and (directory / "shards").is_dir():
        # Read only model tensors into a normal decoder. Works even on rank
        # zero of a still-live trainer during export_on_finish.
        import torch.distributed.checkpoint as dcp

        if not complete_shards(directory / "shards"):
            raise ValueError(f"{directory}: incomplete distributed checkpoint")
        modules = torch.nn.ModuleDict({"backbone": backbone, "head": head.module})
        state = modules.state_dict()
        if cpu_shard_restore:
            # Allocate each parameter destination once. Non-persistent buffers
            # such as rotary frequencies were initialized normally on CPU.
            state = {
                key: torch.empty_like(value, device="cpu") if value.is_meta else value
                for key, value in state.items()
            }
        weights = {"model": state}
        dcp.load(weights, checkpoint_id=directory / "shards", no_dist=True)
        modules.load_state_dict(weights["model"], assign=cpu_shard_restore)
        if not all(
            torch.isfinite(value).all() for value in head.module.state_dict().values()
        ):
            raise ValueError("decision head contains non-finite weights")
        head.module.eval()
        return backbone.eval(), head, profile
    if tuning == "lora":
        training = definition["training"]
        if training.get("lora_init", "default").startswith("pissa"):
            from .pissa import apply_initial, checked_initial, projections

            config = lora_config(training, profile["lora_target_modules"])
            layers = projections(backbone, config.target_modules, config.r)
            apply_initial(layers, checked_initial(directory), config)
        backbone = PeftModel.from_pretrained(backbone, directory)
    elif tuning == "full":
        load_model(backbone.float(), directory / "backbone.safetensors")
    model = backbone.eval()
    load_head(directory, head.module).eval()
    return model, head, profile


def checkpoint_id(directory, definition):
    return f"{definition['run_id']}:{directory.name}"


def save_checkpoint_model(output, model, head, *, tuning, training_state=None):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".training-") as temp:
        artifact = Path(temp) / "run"
        artifact.mkdir()
        if tuning == "lora":
            model.save_pretrained(artifact)
            if digest := getattr(model, "puzuo_pissa_sha256", None):
                (artifact / PISSA_CHECKSUM).write_text(digest + "\n")
            (artifact / "README.md").unlink(missing_ok=True)
        elif tuning == "full":
            save_model(model, artifact / "backbone.safetensors")
        save_head(artifact, head)
        if training_state is not None:
            torch.save(training_state, artifact / "training_state.pt")
        artifact.rename(output)
