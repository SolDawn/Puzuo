"""Hardware selection in recipes and explicit training launches."""

import re


def gpu_indices(value):
    if value == "auto":
        return value
    if isinstance(value, str) and re.fullmatch(r"[0-9]+(?:,[0-9]+)*", value):
        value = [int(i) for i in value.split(",")]
    if (
        not isinstance(value, list)
        or not value
        or any(type(i) is not int or i < 0 for i in value)
        or len(set(value)) != len(value)
    ):
        raise ValueError(
            "choose auto or distinct visible GPU indices, for example --gpus 0,2"
        )
    return value


def distributed_settings(raw):
    settings = raw.get("distributed", {})
    if not isinstance(settings, dict) or settings.keys() - {
        "strategy",
        "devices",
        "cpu_offload",
        "zero_stage",
    }:
        raise ValueError(
            "distributed expects strategy, devices, zero_stage and cpu_offload"
        )
    if "devices" in settings:
        gpu_indices(settings["devices"])
    return settings
