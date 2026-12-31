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
    "preprocess_workers": 0,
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
    "best_model",
    "schedule_name",
    "layer_decay",
    "workers",
    "oom_retries",
    "early_stopping",
    "task_weights",
    "parallelism",
    "cpu_offload",
    "zero_stage",
    "strategy",
    "objective",
    "memory_utilization",
    "plan_trials",
    "plan_steps",
    "parameter_groups",
    "multi_task",
    "diagnostics",
    "ema_decay",
    "swa_start",
    "compile",
    "prefetch_factor",
    "bucket_window",
    "export_verify",
    "export_average",
    "export_bundle",
    "export_target",
    "export_dynamic_axes",
    "export_sequence_length",
    "export_precision",
    "export_exclude",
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
            from ..core.contracts import Conflict, DiagnosticError

            raise DiagnosticError(
                Conflict(
                    "backbone.missing",
                    "backbone",
                    "set backbone.path to your local checkpoint directory",
                    fields=("backbone.path",),
                )
            )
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

    from .formatting import resolve_exponents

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

    resolve_exponents(UniqueKeyLoader)
    try:
        value = yaml.load(text, Loader=UniqueKeyLoader)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        where = f"{path}:{mark.line + 1}:{mark.column + 1}" if mark else str(path)
        problem = getattr(exc, "problem", None) or "invalid YAML"
        raise ValueError(
            f"{where}: invalid component configuration: {problem}"
        ) from exc
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a component mapping")
    return value


def layout_attention_modes(layout):
    return (
        ("causal", "bidirectional")
        if layout == "joint"
        else ("causal", "prefix", "blocks")
    )


def model_config(raw, directory):
    from ..core.contracts import Conflict, DiagnosticError

    if not isinstance(raw, dict):
        raise ValueError("model must be a mapping")
    joint = raw.get("question_layout") == "joint"
    backbone = component(raw, "backbone", {"path": None, "attention": None})
    backbone["path"] = local_path(backbone["path"], directory, "backbone.path")
    if "attention" not in raw.get("backbone", {}):
        return {**raw, "backbone": backbone}
    if backbone["attention"] not in ATTENTION_MODES:
        raise ValueError("invalid backbone.attention")
    modes = layout_attention_modes(raw.get("question_layout"))
    if backbone["attention"] not in modes:
        raise DiagnosticError(
            Conflict.rule(
                "backbone.layout",
                "backbone",
                "joint layout requires causal or bidirectional"
                if joint
                else "bidirectional requires joint layout",
                fields=("question_layout", "backbone.attention"),
            )
        )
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
    from ..core.tuning import Lifecycle

    tuner = Lifecycle(training["backbone_tuning"])
    if training["backbone_tuning"] != "lora" and (
        unused := sorted(explicit.keys() & LORA_OPTIONS)
    ):
        raise ValueError(f"training.{unused[0]} requires backbone_tuning: lora")
    validate_parallelism(training, tuner)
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
    from .controls import check_adapter_export

    check_adapter_export(training, tuner)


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
    workers = data["preprocess_workers"]
    if type(workers) is not int or not 0 <= workers <= 64:
        raise ValueError("data.preprocess_workers must be an integer from 0 to 64")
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
    from .controls import controls, OBJECTIVES

    controls(training)
    from .controls import verification

    checks = verification(training.get("export_verify", False))
    if checks["enabled"] and not data_files.get(checks["split"]):
        raise ValueError(f"export.verify requires data.{checks['split']}")
    if training.get("export_precision") in ("awq", "gptq") and not data_files.get(
        "calibration"
    ):
        raise ValueError("GPTQ/AWQ require data.calibration")
    explicit = raw.get("training", {})
    from ..runs.selection import configure_selection

    for option, maximum in (("oom_retries", 8), ("workers", 64)):
        value = training.get(option, 0)
        if type(value) is not int or not 0 <= value <= maximum:
            raise ValueError(
                f"training.{option} must be an integer from 0 to {maximum}"
            )
    configure_selection(training, components["types"])
    validate_task_weights(training, components["types"])
    resolve_training_mode(training, explicit)
    if "optimize_for" in training:
        if training["optimize_for"] not in OBJECTIVES:
            raise ValueError(
                "training.optimize_for must be memory, balanced, speed, stable or quality"
            )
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
        validate_joint_options(data, deployment, training)
    return Experiment(
        data,
        training,
        data_files,
        output_dir,
        components,
        deployment=deployment,
        snapshot_prepared=snapshot_prepared,
    )


def validate_joint_options(data, deployment, training):
    from ..core.contracts import Conflict, DiagnosticError

    from ..core.catalog import plugin

    sampler, _ = plugin("samplers", "random")
    if getattr(sampler, "stream", None):
        raise ValueError(
            "streaming requires independent questions. Switch question_layout to independent or select another sampler."
        )
    incompatible = []
    reasons = []
    for name, settings in (("data", data), ("deployment", deployment)):
        if settings["choice_strategy"] != "listwise":
            incompatible.append(f"{name}.choice_strategy")
    if incompatible:
        reasons.append(
            "joint layout scores the original questions and requires listwise choice"
        )
    if (
        training["shared_prefix_training"]
        or data["choice_pair_fraction"]
        or data["evaluation_pair_fraction"]
    ):
        reasons.append(
            "joint layout uses whole requests and does not support shared_prefix_training or choice pairs"
        )
        if training["shared_prefix_training"]:
            incompatible.append("training.shared_prefix_training")
        for key in ("choice_pair_fraction", "evaluation_pair_fraction"):
            if data[key]:
                incompatible.append(f"data.{key}")
    if incompatible:
        raise DiagnosticError(
            Conflict.rule(
                "layout.joint",
                "template",
                ". ".join(reasons),
                fields=("question_layout", *incompatible),
            )
        )


def validate_parallelism(training, tuner):
    strategy = training.get("parallelism", "auto")
    if strategy not in ("auto", "ddp", "fsdp", "deepspeed") or (
        strategy == "fsdp" and not getattr(tuner, "supports_fsdp", False)
    ):
        raise ValueError(
            "training.parallelism accepts auto, ddp, fsdp or deepspeed; fsdp requires a compatible full or LoRA tuner"
        )
    from ..core.catalog import plugin

    validate_zero(training, tuner, strategy)
    sampler, _ = plugin("samplers", "random")
    if getattr(sampler, "stream", None) and (
        training["trainable"] == "head" or training.get("workers")
    ):
        raise ValueError(
            "data.sampler streaming requires a trainable backbone and training.workers: 0"
        )
    if training.get("shared_prefix_training") and (
        getattr(sampler, "stream", None) or getattr(sampler, "ordered_batches", False)
    ):
        raise ValueError("this sampler is incompatible with shared-prefix batching")
    optimizer, _ = plugin("optimizers", "adamw")
    if strategy == "fsdp" and not getattr(optimizer, "supports_fsdp", True):
        raise ValueError("selected optimizer does not support FSDP. Use DDP or AdamW.")
    if "layer_decay" in training:
        decay = training["layer_decay"]
        if (
            training["trainable"] == "head"
            or type(decay) not in (float, int)
            or not 0 < decay <= 1
        ):
            raise ValueError(
                "optimizer.layer_decay requires a trainable backbone and a rate in (0, 1]"
            )
    offload = training.get("cpu_offload", False)
    if type(offload) is not bool or (offload and strategy != "fsdp"):
        raise ValueError(
            "cpu_offload must be boolean and requires distributed.strategy: fsdp"
        )
    if offload and training.get("fused_adamw"):
        raise ValueError("cpu_offload requires fused_adamw: false")


def validate_zero(training, tuner, strategy):
    if strategy != "deepspeed":
        if "zero_stage" in training:
            raise ValueError("distributed.zero_stage needs strategy: deepspeed")
        return
    from ..core.registry import dependency_versions

    dependency_versions(["deepspeed>=0.18"])
    stage = training.get("zero_stage", 2)
    if type(stage) is not int or stage not in (1, 2, 3):
        raise ValueError("distributed.zero_stage must be 1, 2 or 3")
    if hasattr(tuner, "after_step"):
        raise ValueError(
            "adaptive rank allocation needs unpartitioned gradients. Use DDP."
        )
