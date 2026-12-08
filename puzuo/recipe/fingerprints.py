"""Identify code, packages and extensions used to prepare data and reproduce training."""

import ast
import hashlib
from importlib.metadata import PackageNotFoundError, entry_points, version
from pathlib import Path

from ..core.catalog import component_manifest
from ..core.extensions import entry_identity
from .assembly import encode_spec
from .configuration import file_sha256

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
TRAINING_MODULES = (
    "artifacts/pissa.py",
    "artifacts/adapter.py",
    "artifacts/head.py",
    "core/attention.py",
    "core/backbones.py",
    "core/extensions.py",
    "core/catalog.py",
    "core/flash_blocks.py",
    "core/heads.py",
    "core/qwen35.py",
    "core/readouts.py",
    "core/scoring.py",
    "core/tasks.py",
    "data/prepared.py",
    "evaluate.py",
)


def versions(names):
    result = {}
    for name in names:
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            continue
    return result


def source_digest(paths, *, semantic=False):
    contents = {}
    for name in paths:
        source = PACKAGE_ROOT / name
        if semantic:
            syntax = ast.dump(
                ast.parse(source.read_text(encoding="utf-8")), include_attributes=False
            )
            contents[name] = hashlib.sha256(syntax.encode()).hexdigest()
        else:
            contents[name] = file_sha256(source)
    return hashlib.sha256(encode_spec(contents)).hexdigest()


def package_digest():
    return source_digest(
        sorted(
            path.relative_to(PACKAGE_ROOT).as_posix()
            for path in PACKAGE_ROOT.rglob("*.py")
        )
    )


def training_runtime():
    modules = sorted(
        (
            *TRAINING_MODULES,
            *(
                path.relative_to(PACKAGE_ROOT).as_posix()
                for path in (PACKAGE_ROOT / "training").glob("*.py")
            ),
        )
    )
    return {
        "packages": versions(
            ("accelerate", "peft", "safetensors", "torch", "transformers", "flash-attn")
        ),
        "source_sha256": source_digest(modules, semantic=True),
    }


def extensions(plan, *, preparation=False, source_paths=False):
    selected = {"readouts": {plan.template.readout}}
    if not preparation:
        components = plan.spec["components"]
        selected["heads"] = {components["head"]["type"]}
    code = {
        key: item for key, item in plan.component_code.items() if key[0] in selected
    }
    result = component_manifest(code)
    if source_paths:
        for (group, name), item in code.items():
            result[f"{group}/{name}"]["path"] = str(item.entry)
    for group, names in selected.items():
        for entry in entry_points(group=f"puzuo.{group}"):
            if entry.name in names and (group, entry.name) not in code:
                result[f"{group}/{entry.name}"] = entry_identity(entry)
    return result
