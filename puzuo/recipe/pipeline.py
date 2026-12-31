"""Compile concise recipe settings into checked plugin selections."""

from copy import deepcopy
from pathlib import Path
from typing import Any
import json

from .configuration import definition, DATA_SPLITS
from ..core import catalog
from ..core.kinds import BY_GROUP, SLOTS


def overrides(items, *, flat=False):
    """Parse --set once, including when forwarding settings to trial runs."""
    result: dict[str, Any] = {}
    settings: dict[str, Any] = {}
    parents: set[str] = set()
    for item in items or ():
        key, sep, value = item.partition("=")
        parts = key.split(".")
        if not sep or not all(parts):
            raise ValueError(f"expected --set key=value, got {item!r}")
        if key in parents:
            raise ValueError(
                f"inconsistent override {key}: would discard a nested --set value"
            )
        parents.update(".".join(parts[:i]) for i in range(1, len(parts)))
        current = result
        for part in parts[:-1]:
            current = current.setdefault(part, {})
            if not isinstance(current, dict):
                raise ValueError(f"inconsistent override {key}")
        parsed = definition("--set", content=("value: " + value).encode())["value"]
        current[parts[-1]] = parsed
        settings[key] = parsed
    return settings if flat else result


def canonical_loss(raw):
    if "losses" not in raw:
        return raw
    if "loss" in raw:
        raise ValueError("use only one of loss and losses")
    result = dict(raw)
    result["loss"] = result.pop("losses")
    return result


def resolve_feature_paths(raw, path):
    net = raw.get("network")
    if isinstance(net, dict) and isinstance(net.get("inputs"), list):
        for entry in net["inputs"]:
            if (
                isinstance(entry, dict)
                and isinstance(entry.get("checkpoint"), str)
                and entry["checkpoint"].strip()
            ):
                entry["checkpoint"] = str(
                    (path.parent / Path(entry["checkpoint"]).expanduser()).resolve()
                )
    features = raw.get("features")
    if isinstance(features, dict) and "backbones" in features:
        paths = features["backbones"]
        if (
            not isinstance(paths, list)
            or not paths
            or not all(isinstance(p, str) and p.strip() for p in paths)
        ):
            raise ValueError(
                "features.backbones requires a nonempty list of local checkpoints"
            )
        features["backbones"] = [
            str((path.parent / Path(p).expanduser()).resolve()) for p in paths
        ]
    if "distillation" in raw:
        from .model_directory import reference

        name, options = reference(raw["distillation"], "distillation")
        if isinstance(options.get("teachers"), list):
            for item in options["teachers"]:
                if isinstance(item, dict) and isinstance(item.get("path"), str):
                    item["path"] = str(
                        (path.parent / Path(item["path"]).expanduser()).resolve()
                    )
        raw["distillation"] = {"name": name, **options}


def read_recipe(path, content=None, *, ancestors=(), changes=None):
    from .model_directory import merge_recipe

    path = Path(path).resolve()
    if path in ancestors or len(ancestors) >= 32:
        raise ValueError(f"cyclic or too deep recipe inheritance at {path}")
    raw = canonical_loss(definition(path, content=content))
    if changes:
        # Pipeline selection consumes nested mappings. Callers reuse their
        # original edits for diagnostics, retries and subsequent resolutions.
        raw = merge_recipe(raw, canonical_loss(deepcopy(changes)))
    resolve_feature_paths(raw, path)
    if ancestors:
        for group, key in [
            ("backbone", "path"),
            *(("data", s) for s in DATA_SPLITS),
            (None, "output"),
        ]:
            section = raw if not group else raw.get(group, {})
            if (
                group == "data"
                and isinstance(section, dict)
                and isinstance(section.get(key), list)
            ):
                from ..data.sources import map_paths

                section[key] = map_paths(
                    section[key],
                    lambda p: (
                        str((path.parent / Path(p).expanduser()).resolve())
                        if isinstance(p, str)
                        else p
                    ),
                )
            if (
                group == "data"
                and isinstance(section, dict)
                and isinstance(section.get(key), dict)
                and isinstance(section[key].get("path"), str)
            ):
                section[key]["path"] = str(
                    (path.parent / Path(section[key]["path"]).expanduser()).resolve()
                )
            if (
                isinstance(section, dict)
                and isinstance(section.get(key), str)
                and section[key]
            ):
                section[key] = str(
                    (path.parent / Path(section[key]).expanduser()).resolve()
                )
    if "extends" in raw:
        base = raw.pop("extends")
        if not isinstance(base, str):
            raise ValueError("extends must be a relative or absolute YAML file path")
        parent = read_recipe(path.parent / base, ancestors=(*ancestors, path))
        raw = merge_recipe(parent, raw)
    return raw


def select_adapter(selection, backbone, root):
    if not isinstance(backbone, dict):
        raise ValueError("backbone must be a mapping")
    name = backbone.pop("adapter", None)
    path = backbone.get("path")
    if not name and isinstance(path, str):
        config = (root / Path(path).expanduser() / "config.json").resolve()
        if config.is_file():
            info = json.loads(config.read_bytes())
            if isinstance(info, dict):
                name = selection.registry.adapter(info.get("model_type"))
    if name:
        selection.python(name, "backbones", "backbone.adapter")


def many(selection, group, items, field):
    if not isinstance(items, list):
        raise ValueError(f"{field} expects a list")
    for index, item in enumerate(items):
        selection.python(item, group, f"{field}.{index}", order=index)


def bind(training, key, value, source):
    if key in training and training[key] != value:
        raise ValueError(
            f"{source} conflicts with training.{key} ({training[key]!r} vs {value!r}). "
            "Set the value in one place."
        )
    training[key] = value


def tuner_settings(raw, training, selection):
    default = (
        "frozen"
        if training.get("trainable") == "head"
        else training.get("backbone_tuning", BY_GROUP["tuners"].default)
    )
    explicit = "tuner" in raw
    chosen = selection.python(raw.pop("tuner", default), "tuners", "tuner")
    name = chosen["type"]
    code = selection.code["tuners", name]
    tuner = catalog.instantiate(code)
    if tuner.mode == "frozen":
        bind(training, "trainable", "head", f"tuner {name}")
    else:
        if explicit and training.get("trainable") == "head":
            raise ValueError(
                f"tuner {name} trains the backbone but training.trainable is head. Select frozen or remove training.trainable."
            )
        bind(
            training,
            "backbone_tuning",
            tuner.mode if tuner.mode in {"full", "lora"} else name,
            f"tuner {name}",
        )
    if fields := getattr(tuner, "training_fields", None):
        for key, value in fields(code.options or {}).items():
            bind(training, key, value, f"tuner {name}")


def optimization_part(selection, value, group):
    from .model_directory import reference
    from ..core.registry import recipe_parameters, parameters

    field = BY_GROUP[group].field
    name, options = reference(value, field)
    shared = {k: options.pop(k) for k in recipe_parameters(group) if k in options}
    selection.python({"name": name, **options}, group, field)
    component = catalog.instantiate(selection.code[group, name])
    scheduled = getattr(component, "uses_schedule", True)
    return (
        name,
        parameters(recipe_parameters(group, scheduled), shared, field),
        scheduled,
    )


def optimization(raw, training, selection):
    _, opts, _ = optimization_part(
        selection, raw.pop("optimizer", BY_GROUP["optimizers"].default), "optimizers"
    )
    if "lr" in opts:
        lr = opts.pop("lr")
        for key in ("lora_lr", "head_lr", "backbone_lr"):
            bind(training, key, lr, "optimizer.lr")
    if "layer_decay" in opts:
        bind(training, "layer_decay", opts.pop("layer_decay"), "optimizer.layer_decay")
    if "weight_decay" in opts:
        bind(
            training, "weight_decay", opts.pop("weight_decay"), "optimizer.weight_decay"
        )
    default = (
        "cosine"
        if "cosine_warmup_ratio" in training
        else BY_GROUP["schedulers"].default
    )
    name, opts, scheduled = optimization_part(
        selection, raw.pop("scheduler", default), "schedulers"
    )
    if scheduled:
        scheduler = catalog.instantiate(selection.code["schedulers", name])
        if getattr(scheduler, "uses_validation", False):
            if not raw.get("data", {}).get("validation"):
                raise ValueError(f"scheduler {name} requires data.validation")
            if opts.get("warmup_ratio", training.get("cosine_warmup_ratio")):
                raise ValueError(f"scheduler {name} does not support warmup")
            if training.get("eval_steps") is None:
                training["eval_steps"] = 0
        if "steps" in opts:
            bind(
                training, "cosine_schedule_steps", opts.pop("steps"), "scheduler.steps"
            )
        bind(
            training,
            "cosine_warmup_ratio",
            opts.pop("warmup_ratio", training.get("cosine_warmup_ratio", 0.0)),
            "scheduler.warmup_ratio",
        )
        bind(training, "schedule_name", name, "scheduler")
    elif any(
        k in training
        for k in ("cosine_schedule_steps", "cosine_warmup_ratio", "schedule_name")
    ):
        raise ValueError(
            "constant scheduler does not accept schedule steps or warmup. Remove those settings or select a schedule."
        )


AUXILIARY = {
    "ordered": ("ordinal", "ordinal_loss_weight"),
    "paired": ("consistency", "choice_consistency_weight"),
}


def loss_settings(raw, training, selection):
    from dataclasses import replace
    from .model_directory import reference
    from ..core.registry import parameters, recipe_parameters

    value = raw.pop("loss", BY_GROUP["losses"].default)
    terms = value if isinstance(value, list) else [value]
    totals: dict[str, float] = {}
    for index, term in enumerate(terms):
        field = f"loss.{index}" if isinstance(value, list) else "loss"
        name, opts = reference(term, field)
        shared = parameters(
            recipe_parameters("losses"), {"weight": opts.pop("weight", 1.0)}, field
        )
        selection.python({"name": name, **opts}, "losses", field, order=index)
        code = selection.code["losses", name]
        scope = getattr(catalog.instantiate(code), "scope", "question")
        if (
            scope not in ("question", "embedding", "retrieval")
            and scope not in AUXILIARY
        ):
            raise ValueError(f"{field}: unknown loss scope {scope!r}")
        totals[scope] = totals.get(scope, 0.0) + shared["weight"]
        selection.code["losses", name] = replace(
            code, options={**(code.options or {}), **shared}
        )
    if "question" not in totals:
        raise ValueError(
            "loss requires at least one per-question objective, e.g. [nll, ordinal]"
        )
    for scope, (name, key) in AUXILIARY.items():
        if scope in totals:
            bind(training, key, totals[scope], f"loss ({scope})")
        elif training.get(key):
            selection.python(
                name, "losses", "training." + key, order=len(selection.code)
            )
            code = selection.code["losses", name]
            selection.code["losses", name] = replace(
                code, options={**(code.options or {}), "weight": training[key]}
            )


def attention_settings(raw, training, selection):
    chosen = selection.python(
        raw.pop("backend", BY_GROUP["backends"].default), "backends", "backend"
    )
    code = selection.code["backends", chosen["type"]]
    implementation = catalog.instantiate(code).select(code.options or {})
    if implementation is not None:
        bind(training, "attention_backend", implementation, "backend")
    if (
        "packing" in raw
        or training.get("shared_prefix_training")
        or "optimize_for" in training
    ):
        explicit = "packing" in raw
        chosen = selection.python(
            raw.pop("packing", "shared-prefix"), "packers", "packing"
        )
        code = selection.code["packers", chosen["type"]]
        if explicit:
            bind(
                training,
                "shared_prefix_training",
                getattr(catalog.instantiate(code), "enabled", True),
                "packing",
            )
        if "max_tokens" in (code.options or {}):
            bind(
                training,
                "shared_prefix_max_tokens",
                code.options["max_tokens"],
                "packing.max_tokens",
            )


def pipeline(raw, selection, root):
    if "tasks" in raw:
        if "types" in raw:
            raise ValueError("use only one of tasks and types")
        raw["types"] = raw.pop("tasks")
    select_adapter(selection, raw.get("backbone", {}), root)
    data = raw.get("data", {})
    training = raw.setdefault("training", {})
    if not isinstance(data, dict) or not isinstance(training, dict):
        raise ValueError("data and training must be mappings")
    from ..recipe.distributed import distributed_settings

    distributed = selection.distributed = distributed_settings(raw)
    raw.pop("distributed", None)
    if "cpu_offload" in distributed:
        bind(
            training,
            "cpu_offload",
            distributed["cpu_offload"],
            "distributed.cpu_offload",
        )
    if distributed.get("zero_stage") == 3:
        if training.setdefault("gradient_checkpointing", False):
            raise ValueError(
                "ZeRO-3 requires training.gradient_checkpointing: false for partitioned parameter hooks"
            )
    if "zero_stage" in distributed:
        bind(
            training, "zero_stage", distributed["zero_stage"], "distributed.zero_stage"
        )
    if "strategy" in distributed:
        bind(training, "parallelism", distributed["strategy"], "distributed.strategy")
    from ..data.sources import select_sources

    selection.readers = select_sources(data, selection, root)
    tuner_settings(raw, training, selection)
    optimization(raw, training, selection)
    loss_settings(raw, training, selection)
    from .controls import plan_settings

    plan_settings(training)
    attention_settings(raw, training, selection)
    export = export_settings(raw, training)
    sections = {"": raw, "data": data, "export": export}
    for slot in SLOTS:
        if not slot.extension or slot.group in {
            "sources",
            "fusions",
            "blocks",
            "encoders",
            "transforms",
            "projectors",
            "decoders",
            "backends",
            "packers",
            "tuners",
            "optimizers",
            "schedulers",
            "losses",
        }:
            continue
        prefix, _, field = slot.field.rpartition(".")
        value = sections[prefix].pop(field, [] if slot.multiple else slot.default)
        if slot.multiple:
            many(selection, slot.group, value, slot.field)
        elif value is not None or slot.default is not None:
            selection.python(value, slot.group, slot.field)
    for key in (
        "on_finish",
        "include_component_code",
        "verify",
        "bundle",
        "average",
        "precision",
        "dynamic_axes",
        "sequence_length",
        "exclude",
    ):
        if key in export:
            training["export_" + key] = export[key]


def export_settings(raw, training):
    export = raw.pop("export", {})
    if not isinstance(export, dict) or export.keys() - {
        "format",
        "quantization",
        "runtime",
        "cache",
        "on_finish",
        "verify",
        "average",
        "bundle",
        "precision",
        "dynamic_axes",
        "sequence_length",
        "exclude",
        "include_component_code",
    }:
        raise ValueError("invalid export settings")
    from .model_directory import reference

    if "export_target" in training:
        export.setdefault("format", training["export_target"])
    target, _ = reference(export.get("format", "merged"), "export.format")
    if target != "merged" or "export_target" in training:
        bind(training, "export_target", target, "export.format")
    if training.get("export_target") in ("adapter", "hf") and (
        "quantization" in export or "precision" in export
    ):
        raise ValueError("hf and adapter formats require the original precision")
    if "precision" in export and training.get("export_target") != "onnx":
        if "quantization" in export:
            raise ValueError("choose export.precision or export.quantization")
        precision = export.pop("precision")
        if precision != "fp32":
            export["quantization"] = precision
    if training.get("export_target") == "onnx" and "quantization" in export:
        if "precision" in export or not isinstance(export["quantization"], str):
            raise ValueError("ONNX expects one export.precision name")
        export["precision"] = export.pop("quantization")
    return export
