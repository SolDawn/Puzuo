"""Validate frozen auxiliary encoders and carry their weights through standalone export."""

from pathlib import Path

from .media import streams, attach_media, save_media
from .backbones import resolve_backbone, load_backbone
from ..recipe.configuration import file_sha256


def resolve_encoders(graph, base, attention):
    if not graph.get("backbones"):
        return
    from transformers import AutoTokenizer

    vocab = AutoTokenizer.from_pretrained(
        base, local_files_only=True, trust_remote_code=False
    ).get_vocab()
    paths = graph["backbones"]
    if len(set(paths)) != len(paths):
        raise ValueError("features.backbones must select distinct local directories")
    entries = []
    for path in paths:
        config, profile = resolve_backbone(path, attention)
        from .backbones import backbone_adapter

        if getattr(backbone_adapter(profile["model_type"]), "embedding_only", False):
            raise ValueError(
                "features.backbones requires contextual encoders, got an embedding table"
            )
        other = AutoTokenizer.from_pretrained(
            path, local_files_only=True, trust_remote_code=False
        )
        if other.get_vocab() != vocab:
            raise ValueError(
                f"features.backbones {path} has different token IDs. Use checkpoints with matching vocabularies."
            )
        entries.append(
            {
                "path": path,
                "hidden_size": config.hidden_size,
                "model_type": profile["model_type"],
                "config_sha256": file_sha256(Path(path) / "config.json"),
            }
        )
    graph["backbones"] = entries


def encoders(spec):
    return spec["components"]["head"].get("graph", {}).get("backbones", [])


def identities(spec):
    from ..runs.snapshot import training_base_definition

    entries = [*encoders(spec), *[{"path": s["checkpoint"]} for s in streams(spec)]]
    return [training_base_definition(Path(item["path"]))["weights"] for item in entries]


def attach(model, spec, device, *, directory=None, expected=None):
    entries = encoders(spec)
    media = streams(spec)
    if (not entries and not media) or model is None:
        return model
    if directory is None and identities(spec) != expected:
        raise ValueError("auxiliary backbone weights differ from the saved definition")
    if media:
        attach_media(model, media, device, directory)
    auxiliaries = []
    for i, entry in enumerate(entries):
        path = (
            directory / "backbones" / str(i)
            if directory is not None
            else Path(entry["path"])
        )
        if (
            directory is None
            and file_sha256(path / "config.json") != entry["config_sha256"]
        ):
            raise ValueError(f"auxiliary backbone configuration changed at {path}")
        cfg, profile = resolve_backbone(path, spec["attention"])
        if (
            profile["model_type"] != entry["model_type"]
            or cfg.hidden_size != entry["hidden_size"]
        ):
            raise ValueError(f"auxiliary backbone shape or family differs at {path}")
        aux = load_backbone(path, device, cfg, attention=spec["attention"])
        auxiliaries.append(aux.eval().requires_grad_(False))
    # Frozen encoders are deliberately outside DDP/FSDP and optimizer parameter trees.
    model.puzuo_auxiliaries = tuple(auxiliaries)
    return model


def save_auxiliaries(model, directory, max_shard_size):
    save_media(model, directory)
    for index, aux in enumerate(getattr(model, "puzuo_auxiliaries", ())):
        aux.config.puzuo_backbone_dtype = str(
            next(aux.parameters()).dtype
        ).removeprefix("torch.")
        aux.save_pretrained(
            directory / "backbones" / str(index), max_shard_size=max_shard_size
        )
