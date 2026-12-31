"""Resolve module suffixes against a concrete backbone before PEFT injection."""

import math
import re

from .backbones import lora_config, missing_lora_targets


def layer_index(name):
    found = re.search(r"(?:^|\.)(?:layers|layer|h|blocks|block)\.(\d+)(?:\.|$)", name)
    return int(found[1]) if found else None


def layer_selection(selector, depth):
    if selector is None:
        return None
    if isinstance(selector, dict) and selector.keys() == {"last"}:
        n = selector["last"]
        if type(n) is int and 0 < n <= depth:
            return set(range(depth - n, depth))
    if isinstance(selector, dict) and selector.keys() == {"indices"}:
        selector = selector["indices"]
    if (
        isinstance(selector, list)
        and selector
        and all(type(index) is int and 0 <= index < depth for index in selector)
        and len(set(selector)) == len(selector)
    ):
        return set(selector)
    raise ValueError(f"tuner.layers expects last: N or unique indices in [0, {depth})")


def matches(name, target):
    return name == target or name.endswith("." + target)


def names(options, key, default=()):
    values = options.get(key, default)
    if key in options and (
        not values
        or not all(
            isinstance(v, str) and re.fullmatch(r"\w+(?:\.\w+)*", v) for v in values
        )
        or len(set(values)) != len(values)
    ):
        raise ValueError(f"tuner.{key} must contain distinct module names")
    return values


def validate_patterns(options):
    for key in ("rank_pattern", "alpha_pattern", "lr_pattern"):
        for name, value in options.get(key, {}).items():
            if (
                not isinstance(name, str)
                or not re.fullmatch(r"\w+(?:\.\w+)*", name)
                or type(value) not in (int, float)
                or not math.isfinite(value)
                or value <= 0
                or (key != "lr_pattern" and type(value) is not int)
            ):
                raise ValueError(
                    f"tuner.{key} expects module names mapped to positive {'rates' if key == 'lr_pattern' else 'integers'}"
                )
    if "layers" in options and "layers_to_transform" in options:
        raise ValueError("use only one of tuner.layers and tuner.layers_to_transform")
    for field in ("target_modules", "exclude_modules", "modules_to_save"):
        names(options, field)


def select_targets(model, profile, options):
    targets = names(options, "target_modules", profile["lora_target_modules"])
    excluded = names(options, "exclude_modules")
    modules = [name for name, _ in model.named_modules() if name]
    selected = layer_selection(
        options.get("layers", options.get("layers_to_transform")),
        model.config.num_hidden_layers,
    )
    chosen = [
        name
        for name in modules
        if (selected is None or layer_index(name) in selected)
        and any(matches(name, target) for target in targets)
    ]
    if missing := missing_lora_targets(chosen, targets):
        raise ValueError(f"missing LoRA target modules: {', '.join(missing)}")
    if missing := missing_lora_targets(chosen, excluded):
        raise ValueError(
            f"tuner.exclude_modules did not match the selection: {missing}"
        )
    chosen = [
        name for name in chosen if not any(matches(name, item) for item in excluded)
    ]
    if not chosen:
        raise ValueError("tuner selected no LoRA targets after exclusions")
    if selected is not None and (absent := selected - {layer_index(n) for n in chosen}):
        raise ValueError(
            f"tuner.layers matched no projections in layers {sorted(absent)}"
        )
    saved = names(options, "modules_to_save")
    if missing := missing_lora_targets(modules, saved):
        raise ValueError(f"unknown tuner.modules_to_save: {missing}")
    for module in modules:
        if any(matches(module, item) for item in saved) and any(
            name == module
            or name.startswith(module + ".")
            or module.startswith(name + ".")
            for name in chosen
        ):
            raise ValueError(f"tuner.modules_to_save overlaps an adapter at {module}")
    for key in ("rank_pattern", "alpha_pattern", "lr_pattern"):
        if missing := missing_lora_targets(
            [*chosen, *(saved if key == "lr_pattern" else [])], options.get(key, {})
        ):
            raise ValueError(f"tuner.{key} did not match selected modules: {missing}")
    return chosen


def projection_value(pattern, name, default):
    candidates = (k for k in pattern if matches(name, k))
    return pattern.get(max(candidates, key=len, default=None), default)


def adapter_config(model, training, profile, options):
    targets = select_targets(model, profile, options)
    if training.get("lora_init", "").startswith("pissa") and options.get(
        "modules_to_save"
    ):
        raise ValueError(
            "PiSSA initialization cannot include modules_to_save. Use init: default or remove modules_to_save."
        )
    config = lora_config(training, targets)
    for key in ("rank_pattern", "alpha_pattern"):
        pattern = options.get(key, {})
        # PEFT treats keys as regexes. Expand literal suffixes once, most specific first.
        expanded = {
            re.escape(name): value
            for name in targets
            if (value := projection_value(pattern, name, None)) is not None
        }
        setattr(config, key, expanded)
    config.modules_to_save = options.get("modules_to_save")
    return config


def adapter_groups(model, config, options):
    groups = {}
    rates = options.get("lr_pattern", {})
    ratio = config.get("lora_plus_lr_ratio")
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        module, _, tail = name.partition(".modules_to_save.")
        if tail:
            label = "modules_to_save"
        else:
            module, _, tail = name.partition(".lora_")
            label = "lora_" + tail.split(".")[0] if ratio else "lora"
        rate = projection_value(rates, module, config["lora_lr"])
        if label == "lora_B":
            rate *= ratio
        group = groups.setdefault(
            (label, rate), {"name": label, "lr": rate, "params": []}
        )
        group["params"].append(parameter)
    result = list(groups.values())
    for idx, group in enumerate(result):
        if sum(label == group["name"] for label, _ in groups) > 1:
            group["name"] += f"_{idx}"
    return result
