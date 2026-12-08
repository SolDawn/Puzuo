"""Load opt-in extensions from installed Python packages."""

from collections import defaultdict
from functools import lru_cache
from importlib.metadata import entry_points
from importlib.util import find_spec
from pathlib import Path

from ..recipe.configuration import file_sha256

from ..formats import INTERFACE_VERSIONS as INTERFACE_VERSIONS

COMPONENT_GROUPS = {
    "backbone": "backbones",
    "head": "heads",
    "readout": "readouts",
    "task": "tasks",
    "template": "templates",
}


def check_interface_version(version, group, component):
    expected = INTERFACE_VERSIONS[group]
    if type(version) is not int or version != expected:
        raise ValueError(
            f"{component} uses interface version {version!r}; expected {expected}"
        )


def validate_component_versions(components):
    if not isinstance(components, dict):
        raise ValueError("components must be a mapping")
    if unknown := components.keys() - COMPONENT_GROUPS.keys():
        raise ValueError(f"unknown components: {', '.join(sorted(map(str, unknown)))}")
    for name, config in components.items():
        if not isinstance(config, dict):
            raise ValueError(f"{name} component must be a mapping")
        check_interface_version(
            config.get("interface_version"), COMPONENT_GROUPS[name], name
        )


def installed_components(group):
    grouped = defaultdict(list)
    for entry in entry_points(group=f"puzuo.{group}"):
        grouped[entry.name].append(entry)
    return dict(sorted(grouped.items()))


@lru_cache(maxsize=None)
def load_extension(group, name):
    matches = list(entry_points(group=f"puzuo.{group}", name=name))
    if len(matches) > 1:
        raise ValueError(
            f"multiple installed Puzuo {group} extensions are named {name!r}"
        )
    if not matches:
        return None
    try:
        extension = matches[0].load()()
    except Exception as exc:
        raise ValueError(f"cannot load installed {group}/{name}: {exc}") from exc
    check_interface_version(
        getattr(extension, "interface_version", None), group, f"{group}: {name}"
    )
    return extension


def entry_identity(entry):
    metadata = entry.dist.metadata if entry.dist else {}
    module = find_spec(entry.module)
    source = Path(module.origin) if module and module.origin else None
    return {
        "entry_point": entry.value,
        "package": metadata.get("Name"),
        "version": metadata.get("Version"),
        "sha256": file_sha256(source) if source and source.is_file() else None,
    }


def verify_dependencies(dependencies):
    for key, expected in dependencies.items():
        group, name = key.split("/", 1)
        matches = list(entry_points(group=f"puzuo.{group}", name=name))
        if len(matches) != 1 or entry_identity(matches[0]) != expected:
            raise ValueError(
                f"{key}: install the recorded extension {expected['package']}=={expected['version']} "
                f"with entry point {expected['entry_point']}"
            )
