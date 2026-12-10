"""Load one experiment recipe and resolve its local inputs."""

from dataclasses import dataclass, field
import hashlib
import math
import re
from pathlib import Path

from ..core.settings import ATTENTION_MODES

DATA_DEFAULTS = {
    "seed": None,
    "shuffle_choice": False,
    "choice_pair_fraction": 0.0,
    "evaluation_pair_fraction": 0.0,
    "choice_strategy": "listwise",
    "max_prompt_tokens": 8192,
}
DATA_SPLITS = ("train", "validation", "calibration", "test")
FLOAT32_SMALLEST_POSITIVE = float.fromhex("0x1p-149")
FLOAT32_MAX = float.fromhex("0x1.fffffep+127")
TRAINING_DEFAULTS = {
    "seed": 42,
    "epochs": 2,
    "max_steps": None,
    "batch_size": 1,
    "gradient_accumulation": 8,
    "lora_rank": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.0,
    "lora_lr": 5e-5,
    "head_lr": 1e-4,
    "trainable": "all",
    "backbone_tuning": "lora",
    "backbone_lr": 1e-5,
    "gradient_checkpointing": True,
    "attention_backend": "sdpa",
    "ordinal_loss_weight": 0.0,
    "choice_consistency_weight": 0.0,
    "shared_prefix_training": False,
    "shared_prefix_max_tokens": 4096,
    "keep_all_examples": False,
    "bf16_autocast": False,
    "fused_adamw": False,
    "weight_decay": 0.01,
    "max_grad_norm": 1.0,
    "logging_steps": 1,
    "save_total_limit": 1,
    "save_steps": 500,
    "export_on_finish": False,
    "eval_steps": None,
    "eval_batch_size": 1,
}
LORA_OPTIONS = {"lora_variant", "lora_init", "lora_scaling", "lora_plus_lr_ratio"}
OPTIONAL_TRAINING = LORA_OPTIONS | {
    "task_weights",
    "parallelism",
    "optimize_for",
    "max_batch_tokens",
    "cosine_warmup_ratio",
    "cosine_schedule_steps",
    "export_include_component_code",
}


def lora_options(training):
    return {key: training[key] for key in sorted(LORA_OPTIONS & training.keys())}


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class Experiment:
    data: dict
    training: dict
    data_files: dict
    output_dir: Path
    components: dict
    component_code: dict = field(default_factory=dict)
    data_components: dict = field(default_factory=dict)

    deployment: dict = field(default_factory=dict)
    snapshot_prepared: bool = False

    def base_path(self):
        path = self.components["backbone"]["path"]
        if path is None:
            raise ValueError("set backbone.path to your local checkpoint directory")
        return path


def local_path(value, directory, field):
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty local path or null")
    return (directory / Path(value).expanduser()).resolve()


def section(raw, name, defaults, optional=()):
    values = raw.get(name, {})
    if not isinstance(values, dict):
        raise ValueError(f"{name} must be a mapping")
    extras = values.keys() - defaults.keys() - set(optional)
    if extras:
        raise ValueError(f"unknown {name} options: {', '.join(sorted(extras))}")
    return {**defaults, **values}


def component(raw, name, defaults):
    value = raw.get(name, {})
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping")
    if unknown := value.keys() - defaults.keys():
        raise ValueError(
            f"unknown {name} options: {', '.join(sorted(map(str, unknown)))}"
        )
    return {**defaults, **value}


def definition(path, *, content=None):
    import yaml

    text = (path.read_bytes() if content is None else content).decode("utf-8")

    class UniqueKeyLoader(yaml.SafeLoader):
        def __init__(self, stream):
            super().__init__(stream)
            self.checked_mappings = set()

        def flatten_mapping(self, node):
            # Check explicit keys before YAML expands merges. Explicit overrides of merged defaults are valid.
            if node not in self.checked_mappings:
                self.checked_mappings.add(node)
                keys = set()
                for key_node, _ in node.value:
                    if key_node.tag in {
                        "tag:yaml.org,2002:merge",
                        "tag:yaml.org,2002:value",
                    }:
                        key = key_node.value
                    else:
                        key = self.construct_object(key_node)
                    try:
                        if key in keys:
                            raise ValueError(
                                f"{path}:{key_node.start_mark.line + 1}: duplicate key {key!r}"
                            )
                        keys.add(key)
                    except TypeError as exc:
                        raise ValueError(
                            f"{path}:{key_node.start_mark.line + 1}: invalid mapping key"
                        ) from exc
            super().flatten_mapping(node)

    try:
        value = yaml.load(text, Loader=UniqueKeyLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: invalid component configuration") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a component mapping")
    return value


def model_config(raw, directory):
    if not isinstance(raw, dict):
        raise ValueError("model must be a mapping")
    joint = raw.get("question_layout") == "joint"
    backbone = component(raw, "backbone", {"path": None, "attention": None})
    backbone["path"] = local_path(backbone["path"], directory, "backbone.path")
    if "attention" not in raw.get("backbone", {}):
        return {**raw, "backbone": backbone}
    if backbone["attention"] not in ATTENTION_MODES:
        raise ValueError("invalid backbone.attention")
    if joint and backbone["attention"] not in ("causal", "bidirectional"):
        raise ValueError("joint layout requires causal or bidirectional")
    if not joint and backbone["attention"] == "bidirectional":
        raise ValueError("bidirectional requires joint layout")
    return {**raw, "backbone": backbone}


def resolve_training_mode(training, explicit):
    """Normalize the training target and validate all adapter/parallelism options together."""
    if training["trainable"] not in ("all", "backbone", "head"):
        raise ValueError("training.trainable must be all, backbone, or head")
    if training["trainable"] == "head":
        if "backbone_tuning" in explicit:
            raise ValueError(
                "omit training.backbone_tuning when training.trainable is head"
            )
        training["backbone_tuning"] = None
    elif training["backbone_tuning"] not in ("lora", "full"):
        raise ValueError("training.backbone_tuning must be lora or full")
    if training["backbone_tuning"] != "lora" and (
        unused := sorted(explicit.keys() & LORA_OPTIONS)
    ):
        raise ValueError(f"training.{unused[0]} requires backbone_tuning: lora")
    strategy = training.get("parallelism", "auto")
    if strategy not in ("auto", "ddp", "fsdp") or (
        strategy == "fsdp" and training["backbone_tuning"] != "full"
    ):
        raise ValueError(
            "training.parallelism accepts auto, ddp or fsdp; fsdp requires backbone_tuning: full"
        )
    variant = training.get("lora_variant", "standard")
    init = training.get("lora_init", "default")
    if variant not in ("standard", "dora"):
        raise ValueError("training.lora_variant must be standard or dora")
    if not isinstance(init, str) or not re.fullmatch(
        r"default|pissa(?:_niter_[1-9][0-9]*)?", init
    ):
        raise ValueError(
            "training.lora_init must be default, pissa or pissa_niter_N (positive N)"
        )
    if training.get("lora_scaling", "standard") not in ("standard", "rslora"):
        raise ValueError("training.lora_scaling must be standard or rslora")
    if "lora_plus_lr_ratio" in training:
        ratio = training["lora_plus_lr_ratio"]
        if type(ratio) not in (float, int) or not math.isfinite(ratio) or ratio <= 0:
            raise ValueError(
                "training.lora_plus_lr_ratio must be a finite positive number"
            )
    if variant == "dora" and (init != "default" or "lora_plus_lr_ratio" in training):
        raise ValueError(
            "training.lora_variant: dora requires default initialization and does not support lora_plus_lr_ratio"
        )


def validate_task_weights(training, types):
    if "task_weights" in training:
        weights = training["task_weights"]
        if not isinstance(weights, dict) or weights.keys() - set(types):
            raise ValueError(
                "training.task_weights must map enabled question types to positive weights"
            )
        if any(
            type(weight) not in (int, float)
            or not FLOAT32_SMALLEST_POSITIVE <= weight <= FLOAT32_MAX
            for weight in weights.values()
        ):
            raise ValueError(
                "training.task_weights values must be finite positive numbers representable in float32"
            )


def recipe_data(raw, directory):
    data = section(raw, "data", DATA_DEFAULTS, (*DATA_SPLITS, "snapshot_prepared"))
    snapshot_prepared = data.pop("snapshot_prepared", False)
    if type(snapshot_prepared) is not bool:
        raise ValueError("data.snapshot_prepared must be boolean")
    data_files = {
        split: local_path(data.pop(split, None), directory, f"data.{split}")
        for split in DATA_SPLITS
    }
    if data["choice_strategy"] not in ("listwise", "pointwise", "both"):
        raise ValueError("data.choice_strategy must be listwise, pointwise, or both")
    for key in ("choice_pair_fraction", "evaluation_pair_fraction"):
        fraction = data[key]
        if (
            type(fraction) not in (int, float)
            or not math.isfinite(fraction)
            or not 0 <= fraction <= 1
        ):
            raise ValueError(f"data.{key} must be between 0 and 1")
    if type(data["shuffle_choice"]) is not bool:
        raise ValueError("data.shuffle_choice must be boolean")
    if data["seed"] is not None and type(data["seed"]) is not int:
        raise ValueError("data.seed must be an integer or null")
    if type(data["max_prompt_tokens"]) is not int or data["max_prompt_tokens"] < 1:
        raise ValueError("data.max_prompt_tokens must be a positive integer")
    return data, data_files, snapshot_prepared


def experiment_settings(raw, directory, components, *, default_output):
    data, data_files, snapshot_prepared = recipe_data(raw, directory)
    output_dir = local_path(raw.get("output", str(default_output)), directory, "output")
    training = section(raw, "training", TRAINING_DEFAULTS, OPTIONAL_TRAINING)
    if type(training.get("export_include_component_code", False)) is not bool:
        raise ValueError("training.export_include_component_code must be boolean")
    explicit = raw.get("training", {})
    validate_task_weights(training, components["types"])
    resolve_training_mode(training, explicit)
    if "optimize_for" in training:
        if training["optimize_for"] not in ("memory", "balanced", "speed"):
            raise ValueError("training.optimize_for must be memory, balanced, or speed")
        training["automatic_options"] = sorted(
            {
                "bf16_autocast",
                "shared_prefix_training",
                "gradient_checkpointing",
                "attention_backend",
                "batch_size",
                "gradient_accumulation",
            }
            - explicit.keys()
        )
    if (
        not isinstance(training["attention_backend"], str)
        or not training["attention_backend"].strip()
    ):
        raise ValueError("training.attention_backend must be a nonempty backend name")
    strategy = "pointwise" if data["choice_strategy"] == "pointwise" else "listwise"
    deployment = section(raw, "deployment", {"choice_strategy": strategy})
    if deployment["choice_strategy"] not in ("listwise", "pointwise"):
        raise ValueError("deployment.choice_strategy must be listwise or pointwise")
    if components.get("question_layout") == "joint":
        if (
            data["choice_strategy"] != "listwise"
            or deployment["choice_strategy"] != "listwise"
        ):
            raise ValueError(
                "joint layout scores the original questions and requires listwise choice"
            )
        if (
            training["shared_prefix_training"]
            or data["choice_pair_fraction"]
            or data["evaluation_pair_fraction"]
        ):
            raise ValueError(
                "joint layout uses whole requests and does not support shared_prefix_training or choice pairs"
            )
    return Experiment(
        data,
        training,
        data_files,
        output_dir,
        components,
        deployment=deployment,
        snapshot_prepared=snapshot_prepared,
    )
