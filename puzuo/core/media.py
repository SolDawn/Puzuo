"""Compile, transport and execute non-text input streams independently of token IDs."""

from pathlib import Path

from .catalog import implementation
from ..recipe.network import invalid


def streams(spec):
    graph = spec["components"]["head"].get("graph", {})
    return [s for s in graph.get("network", {}).get("inputs", ()) if "media" in s]


def resolve_media(plan, base, config, attention, experiment):
    for index, stream in enumerate(plan["inputs"]):
        if "media" not in stream:
            continue
        field = f"network.inputs.{index}"
        codec = stream["media"]
        factory = implementation("encoders", codec["name"])
        path = Path(stream.get("checkpoint", base))
        stream["checkpoint"] = str(path)
        try:
            profile = factory.profile(path, codec["options"], stream["transform"])
        except (OSError, KeyError, ValueError, TypeError) as exc:
            invalid(field + ".encoder", str(exc))
        if stream.get("context") and (
            config.model_type != factory.native_backbone
            or profile["width"] != config.hidden_size
            or attention != "causal"
            or not callable(getattr(factory, "integrate", None))
        ):
            invalid(
                field + ".context",
                f"native prompt requires causal {factory.native_backbone} with its own visual encoder",
            )
        if any(group == "distillers" for group, _ in experiment.component_code):
            invalid(
                "distillation",
                "media graphs require a teacher with identical media preprocessing. Remove distillation",
            )
        if any(
            type(profile.get(key)) is not int or profile[key] < 1
            for key in ("tokens", "width")
        ):
            invalid(
                field + ".encoder", "profile() must declare positive tokens and width"
            )
        stream["profile"] = profile


def split_media(entries, state):
    media = {}
    fields = set()
    for entry in entries:
        if "media" not in entry:
            continue
        source = entry["source"]
        key = source.split(".", 1)[1]
        if not isinstance(state, dict) or key not in state:
            raise ValueError(f"network input {entry['id']} requires {source}")
        transform = entry["transform"]
        try:
            implementation("transforms", transform["name"]).validate_input(
                state[key], transform["options"]
            )
        except ValueError as exc:
            raise ValueError(f"{source} ({entry['id']}): {exc}") from exc
        media[entry["id"]] = state[key]
        fields.add(key)
    return (
        {k: v for k, v in state.items() if k not in fields} if fields else state
    ), media


def attach_media(model, entries, device, directory):
    import torch

    layers = {}
    for index, entry in enumerate(entries):
        codec = entry["media"]
        factory = implementation("encoders", codec["name"])
        path = (
            directory / "media" / str(index)
            if directory is not None
            else Path(entry["checkpoint"])
        )
        layer = factory.load(
            path, entry["profile"], torch.device(device), directory is not None
        )
        layers[entry["id"]] = (factory, layer.eval().requires_grad_(False))
    # Plain container, outside optimizer, FSDP and the text checkpoint.
    model.puzuo_media = layers


def save_media(model, directory):
    for index, (factory, layer) in enumerate(
        getattr(model, "puzuo_media", {}).values()
    ):
        path = directory / "media" / str(index)
        path.mkdir(parents=True)
        factory.save(layer, path)


def encode_media(model, entry, media, ids, mask):
    name = entry["id"]
    if not media or any(name not in row for row in media):
        raise ValueError(f"missing media for network input {name}")
    factory, layer = model.puzuo_media[name]
    transform = entry["transform"]
    values = implementation("transforms", transform["name"]).batch(
        [row[name] for row in media], transform["options"]
    )
    profile = entry["profile"]
    stream = factory.encode(layer, values, profile).validate(
        len(media), profile["width"]
    )
    if (
        stream.tokens.size(1) != profile["tokens"]
        or stream.modality != entry["modality"]
    ):
        raise ValueError(
            f"{name} encoder output does not match its token count or modality"
        )
    if entry.get("context"):
        stream = factory.integrate(model, stream, ids, mask, profile).validate(
            len(media), profile["width"]
        )
    return stream
