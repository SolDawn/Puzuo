"""Persist the backbone updates and head selected by a training recipe."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from ..core.tuning import Lifecycle

from ..runs.checkpoints import complete_shards
from ..recipe.assembly import resolve_model_backbone
from ..core.backbones import load_backbone, serving_backend
from ..core.heads import build_head, head_config
from ..data.prepared import check_base
from .head import load_head, save_head


def load_checkpoint_model(
    directory,
    definition,
    device,
    base,
    *,
    attention_backend=None,
    cpu_shard_restore=False,
    for_export=False,
):

    from ..core.ensemble import attach

    def with_auxiliaries(model):
        return attach(model, spec, device, expected=definition.get("auxiliary_weights"))

    prepared = definition["prepared_header"]
    check_base(base, prepared)
    spec = definition["decision"]
    config, profile = resolve_model_backbone(base, spec)
    tuner = Lifecycle(definition["training"]["backbone_tuning"])
    backend = serving_backend(profile, prepared["attention"], device, attention_backend)
    sharded = (directory / "shards").is_dir()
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
            full_precision=sharded or getattr(tuner, "full_precision", False),
            **tuner.loading(device, training=False),
        )
    head = build_head(
        head_config(spec),
        backbone.config.hidden_size,
        len(prepared["label_ids"]),
        device,
    )
    if getattr(tuner, "supports_fsdp", False) and sharded:
        if tuner.mode == "lora":
            backbone = tuner.call(
                "sharded_model", backbone, definition["training"], profile
            )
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
        return with_auxiliaries(backbone.eval()), head, profile
    hook = (
        "restore_for_export"
        if for_export and hasattr(tuner, "restore_for_export")
        else "restore"
    )
    backbone = tuner.call(hook, backbone, directory, definition["training"], profile)
    model = backbone.eval()
    load_head(directory, head.module).eval()
    return with_auxiliaries(model), head, profile


def checkpoint_id(directory, definition):
    return f"{definition['run_id']}:{directory.name}"


def save_checkpoint_model(
    output, model, head, *, tuning, training_state=None, zero_dir=None
):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".training-") as temp:
        artifact = Path(temp) / "run"
        artifact.mkdir()
        Lifecycle(tuning).call("save", model, artifact)
        save_head(artifact, head)
        if training_state is not None:
            torch.save(training_state, artifact / "training_state.pt")
        if zero_dir is not None:
            zero_dir.rename(artifact / "zero")
        from ..runs.checkpoints import seal

        seal(artifact)
        artifact.rename(output)
