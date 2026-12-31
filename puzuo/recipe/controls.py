"""Validation shared by recipe loading, the CLI and automatic export."""

import math
import re

from ..core.contracts import Conflict, DiagnosticError

OBJECTIVES = ("balanced", "memory", "speed", "stable", "quality")


def number(key, value, lower=0, upper=None):
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or value < lower
        or (upper is not None and value > upper)
    ):
        raise ValueError(f"{key} outside allowed range [{lower}, {upper or 'inf'}]")


def plan_settings(training):
    if "strategy" not in training:
        if any(
            key in training
            for key in ("objective", "memory_utilization", "plan_trials", "plan_steps")
        ):
            raise ValueError(
                "training.objective, memory_utilization and planning trials require training.strategy: auto"
            )
        return
    if training["strategy"] != "auto":
        raise ValueError(
            "training.strategy must be auto. Set distributed.strategy for device parallelism."
        )
    target = training.get("objective", training.get("optimize_for", "balanced"))
    if training.setdefault("optimize_for", target) != target:
        raise ValueError("training.objective conflicts with optimize_for")
    number(
        "training.memory_utilization",
        training.setdefault("memory_utilization", 0.9),
        0.01,
        1,
    )
    training.setdefault("oom_retries", 2)


def verification(value):
    if type(value) is bool:
        value = {"enabled": value}
    defaults = {
        "enabled": True,
        "split": "validation",
        "min_agreement": 0.99,
        "max_f1_drop": 0.01,
        "max_probability_drift": 0.05,
    }
    if not isinstance(value, dict) or value.keys() - (
        defaults.keys() | {"max_prediction_drift"}
    ):
        raise ValueError("export.verify expects a boolean or verification thresholds")
    settings = {**defaults, **value}
    if type(settings["enabled"]) is not bool or settings["split"] not in (
        "validation",
        "test",
    ):
        raise ValueError(
            "export.verify needs enabled boolean and split validation or test"
        )
    for key in ("min_agreement", "max_f1_drop", "max_probability_drift"):
        number("export.verify." + key, settings[key], 0, 1)
    if "max_prediction_drift" in settings:
        number("export.verify.max_prediction_drift", settings["max_prediction_drift"])
    return settings


def validate_groups(groups):
    if not isinstance(groups, dict):
        raise ValueError("training.parameter_groups must map module names to settings")
    for name, params in groups.items():
        path = f"training.parameter_groups.{name}"
        if not isinstance(name, str) or not re.fullmatch(r"[\w.]+(?:-\d+)?", name):
            raise ValueError(f"invalid parameter selector {name}")
        if (
            not isinstance(params, dict)
            or not params
            or params.keys()
            - {"trainable", "learning_rate", "weight_decay", "start_step", "end_step"}
        ):
            raise ValueError(
                f"{path} expects trainable, learning_rate, weight_decay, start_step or end_step"
            )
        if type(params.get("trainable", True)) is not bool:
            raise ValueError(f"{path}.trainable must be boolean")
        for key in ("learning_rate", "weight_decay"):
            if key in params:
                number(path + "." + key, params[key])
        for key in ("start_step", "end_step"):
            if key in params and (type(params[key]) is not int or params[key] < 1):
                raise ValueError(f"{path}.{key} must be a positive step number")
        if params.get("end_step", float("inf")) < params.get("start_step", 1):
            raise ValueError(f"{path}.end_step precedes start_step")


def controls(config):
    for key in ("compile", "diagnostics", "export_bundle"):
        if type(config.get(key, False)) is not bool:
            raise ValueError(f"training.{key} must be boolean")
    for key in (
        "bucket_window",
        "prefetch_factor",
        "swa_start",
        "plan_trials",
        "plan_steps",
    ):
        if key in config and (type(config[key]) is not int or config[key] < 1):
            raise ValueError(f"training.{key} must be a positive integer")
    if config.get("plan_trials", 1) > 6:
        raise ValueError("training.plan_trials must be <= 6")
    if config.get("multi_task", "static") not in (
        "static",
        "pcgrad",
        "gradnorm",
        "uncertainty",
    ):
        raise ValueError(
            "training.multi_task must be static, pcgrad, gradnorm or uncertainty"
        )
    if "ema_decay" in config:
        number("training.ema_decay", config["ema_decay"], 0, 1)
        if config["ema_decay"] == 1:
            raise ValueError("training.ema_decay must be < 1")
    if config.get("prefetch_factor") and not config.get("workers"):
        raise ValueError("training.prefetch_factor requires workers > 0")
    validate_groups(config.get("parameter_groups", {}))
    export_controls(config)


def export_controls(config):
    checks = verification(config.get("export_verify", False))
    target = config.get("export_target", "merged")
    if target != "onnx" and any(
        "export_" + k in config for k in ("dynamic_axes", "precision", "exclude")
    ):
        raise ValueError(
            "dynamic_axes, precision overrides and exclude require export.format: onnx"
        )
    if type(config.get("export_dynamic_axes", True)) is not bool:
        raise ValueError("export.dynamic_axes must be boolean")
    if "export_sequence_length" in config:
        size = config["export_sequence_length"]
        if (
            target != "onnx"
            or config.get("export_dynamic_axes", True)
            or type(size) is not int
            or size < 1
        ):
            raise ValueError(
                "export.sequence_length needs a positive integer and ONNX dynamic_axes: false"
            )
    check_precision(config)
    if target == "adapter" and (checks["enabled"] or config.get("export_average")):
        raise ValueError(
            "adapter export requires unaveraged weights without verification"
        )
    if "export_average" in config:
        check_average(config)


def check_precision(config):
    precision = config.get("export_precision", "fp32")
    if precision not in ("fp32", "fp16", "int8", "int4", "gptq", "awq"):
        raise ValueError(
            "ONNX export.precision must be fp32, fp16, int8, int4, gptq or awq"
        )
    exclude = config.get("export_exclude", [])
    if not isinstance(exclude, list) or any(
        not isinstance(v, str) or not v for v in exclude
    ):
        raise ValueError("export.exclude must be a list of ONNX node name patterns")
    if exclude and precision not in ("fp16", "int8", "int4", "gptq", "awq"):
        raise ValueError("export.exclude requires fp16, int8, int4, awq or gptq")


def check_average(config):
    kind = config["export_average"]
    average_kind(kind)
    setting = {"ema": "ema_decay", "swa": "swa_start"}.get(kind)
    if setting and setting not in config:
        raise DiagnosticError(
            Conflict(
                "export.average_state",
                "export",
                f"export.average: {kind} needs training.{setting} to accumulate weights during training.",
                fields=("export.average", f"training.{setting}"),
            )
        )
    count = 1 if setting else int(kind.partition(":")[2])
    limit = config["save_total_limit"]
    # A protected best checkpoint can coexist with the latest at limit 1.
    if (
        type(limit) is int
        and limit < count
        and not (limit == 1 and count == 2 and "best_model" in config)
    ):
        raise DiagnosticError(
            Conflict.rule(
                "export.retention",
                "export",
                f"export.average: {kind} requires training.save_total_limit >= {count}. The current limit is {limit}.",
                fields=("export.average", "training.save_total_limit"),
            )
        )


def check_adapter_export(config, tuner):
    if config.get("export_target") != "adapter":
        return
    if tuner.mode != "lora":
        reason = f"the selected tuner saves {tuner.mode} checkpoints"
    elif config.get("lora_init", "").startswith("pissa"):
        reason = "PiSSA depends on the initial projection"
    else:
        return
    raise DiagnosticError(
        Conflict.rule(
            "export.adapter",
            "export",
            f"export.format: adapter needs a standalone PEFT adapter, but {reason}. Use export.format: merged.",
            fields=("export.format", "tuner", "training.lora_init"),
        )
    )


def average_kind(value):
    if not isinstance(value, str) or not re.fullmatch(
        r"ema|swa|last:(?:[2-9]|[1-9][0-9]+)", value
    ):
        raise ValueError("export.average must be ema, swa or last:N where N >= 2")
