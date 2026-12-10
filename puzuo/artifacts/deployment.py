"""Read and write the portable Puzuo deployment format."""

import json
from pathlib import Path
import re
from uuid import uuid4

from ..core.catalog import (
    BUNDLED_COMPONENTS,
    active_component_dir,
    json_component,
    registered_code,
    snapshot_components,
)
from ..core.extensions import verify_dependencies
from ..core.heads import head_config
from ..data.prepared import tokenizer_fingerprints
from ..formats import (
    DEPLOYMENT_FORMAT_ID,
    INTERFACE_VERSIONS,
    NATIVE_TEMPLATE_FORMAT,
)
from ..recipe.configuration import file_sha256
from . import HEAD_FILE
from .templates import export_prompt

CONFIG_FILE = "decision_config.json"
PROMPT_FILE = "prompt.jinja"
INTEGRITY_FILE = "integrity.json"
INTEGRITY_FILES = (CONFIG_FILE, PROMPT_FILE, HEAD_FILE, "config.json")
MODEL_WEIGHTS_FILE = "model.safetensors"
MODEL_WEIGHTS_INDEX = "model.safetensors.index.json"
CODE_TRUST_ERROR = (
    "export contains component Python code; pass --trust-export-code (CLI) or "
    "trust_export_code=True (API) only for an export you trust"
)


def write_json(path, document):
    path.write_text(
        json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def deployment_config(spec, name, prompt, *, candidate_only):
    settings = head_config(spec)
    head = {
        "type": settings["type"],
        "file": HEAD_FILE,
        "rows": list(prompt.row_of),
        "output_layout": "per_candidate" if candidate_only else "label_rows",
    }
    if options := {
        key: value
        for key, value in settings.items()
        if key not in {"type", "initialization", "interface_version"}
    }:
        head["options"] = options
    readout = {"type": prompt.readout}
    choice_strategy = spec["deployment"]["choice_strategy"]
    settings, source = export_prompt(spec["body"], prompt, choice_strategy)
    config = {
        "format_id": DEPLOYMENT_FORMAT_ID,
        "name": name,
        "backbone": {"model_type": prompt.model_type, "attention": prompt.attention},
        "prompt": {"file": PROMPT_FILE, **settings},
        "tasks": {kind: row_selection(prompt, kind) for kind in prompt.labels},
        "readout": readout,
        "head": head,
        "choice_strategy": choice_strategy,
        "temperature": spec["temperature"],
    }
    if choice_strategy == "pointwise" and "noul" not in prompt.labels:
        config["pointwise_rows"] = row_selection(prompt, "noul")
    if quantization := spec["deployment"].get("quantization"):
        config["backbone"]["quantization"] = quantization
    return config, source


def row_selection(prompt, kind):
    indices = [prompt.row_of[label] for label in prompt.view_labels[kind]]
    start = indices[0]
    if indices == list(range(start, start + len(indices))):
        return {"start": start, "count": len(indices)}
    return {"indices": indices}


def selected_codes(selection, rows):
    if not isinstance(selection, dict):
        raise ValueError("task rows must specify a range or ordered indices")
    if selection.keys() == {"start", "count"}:
        start, count = selection["start"], selection["count"]
        if (
            type(start) is not int
            or type(count) is not int
            or not (0 <= start < len(rows) and 0 < count <= len(rows) - start)
        ):
            raise ValueError("task row range is outside head.rows")
        return rows[start : start + count]
    if selection.keys() == {"indices"}:
        indices = selection["indices"]
        if (
            isinstance(indices, list)
            and indices
            and all(type(index) is int and 0 <= index < len(rows) for index in indices)
            and len(set(indices)) == len(indices)
        ):
            return [rows[index] for index in indices]
    raise ValueError("task rows must contain distinct valid head row indices")


def deployment_tasks(config, rows):
    tasks = config["tasks"]
    if not isinstance(tasks, dict) or not tasks or not isinstance(rows, list):
        raise ValueError("expected explicit tasks and head.rows")
    labels = {
        kind: selected_codes(selection, rows) for kind, selection in tasks.items()
    }
    if "pointwise_rows" in config:
        if (
            config["choice_strategy"] != "pointwise"
            or "noul" in labels
            or "choice" not in labels
        ):
            raise ValueError("unexpected pointwise_rows")
        labels["noul"] = selected_codes(config["pointwise_rows"], rows)
    elif config["choice_strategy"] == "pointwise" and "noul" not in labels:
        raise ValueError("pointwise choice requires explicit binary answer rows")
    return {"types": list(tasks), "labels": labels}


def write_integrity(directory):
    integrity = {
        "export_id": uuid4().hex,
        "tokenizer_sha256": tokenizer_fingerprints(directory),
        "files_sha256": {
            name: file_sha256(checked_file(directory, name))
            for name in (*INTEGRITY_FILES, *backbone_weight_files(directory))
        },
    }
    write_json(directory / INTEGRITY_FILE, integrity)


def checked_file(directory, name):
    path = directory / name
    if not path.is_file() or not path.resolve().is_relative_to(directory.resolve()):
        raise ValueError(f"{path}: expected a file inside the export")
    return path


def backbone_weight_files(directory):
    index = directory / MODEL_WEIGHTS_INDEX
    if not index.exists() and not index.is_symlink():
        return (MODEL_WEIGHTS_FILE,)
    model = directory / MODEL_WEIGHTS_FILE
    if model.exists() or model.is_symlink():
        raise ValueError("export contains both standalone and indexed backbone weights")
    weight_map = json_component(checked_file(directory, MODEL_WEIGHTS_INDEX)).get(
        "weight_map"
    )
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"{MODEL_WEIGHTS_INDEX}: expected a nonempty weight_map")
    if any(
        not isinstance(name, str)
        or name == HEAD_FILE
        or not name.endswith(".safetensors")
        or Path(name).name != name
        or "\\" in name
        or "\x00" in name
        for name in weight_map.values()
    ):
        raise ValueError(
            f"{MODEL_WEIGHTS_INDEX}: expected local safetensors shard names"
        )
    return (MODEL_WEIGHTS_INDEX, *sorted(set(weight_map.values())))


def check_integrity(directory):
    path = checked_file(directory, INTEGRITY_FILE)
    integrity = json_component(path)
    if set(integrity) != {"export_id", "tokenizer_sha256", "files_sha256"}:
        raise ValueError(f"{path}: invalid deployment integrity manifest")
    files = integrity["files_sha256"]
    expected_files = {*INTEGRITY_FILES, *backbone_weight_files(directory)}
    if not isinstance(files, dict) or set(files) != expected_files:
        raise ValueError(f"{path}: missing deployment file fingerprints")
    for name, expected in files.items():
        if file_sha256(checked_file(directory, name)) != expected:
            raise ValueError(f"{name}: SHA-256 differs from the deployment manifest")
    fingerprints = integrity["tokenizer_sha256"]
    if not isinstance(fingerprints, dict) or not fingerprints:
        raise ValueError(f"{path}: missing tokenizer fingerprints")
    for name in fingerprints:
        checked_file(directory, name)
    if integrity["tokenizer_sha256"] != tokenizer_fingerprints(directory):
        raise ValueError("tokenizer files differ from the deployment manifest")


def require_fields(value, fields, context, *, optional=()):
    if (
        not isinstance(value, dict)
        or not fields <= value.keys()
        or value.keys() - fields - set(optional)
    ):
        raise ValueError(f"{context}: unexpected or missing fields")
    return value


def component_options(component, name):
    options = component.get("options", {})
    if not isinstance(component["type"], str) or not isinstance(options, dict):
        raise ValueError(f"{name}: expected a component type and options mapping")
    if {"type", "name", "path", "interface_version"} & options.keys() or (
        name == "head" and "initialization" in options
    ):
        raise ValueError(f"{name}: options contain reserved configuration fields")
    return options


def expand_config(directory, config):
    """Translate the deployment contract into the renderer's in-memory inputs."""
    format_id = config.get("format_id")
    if format_id != DEPLOYMENT_FORMAT_ID:
        raise ValueError(f"unsupported deployment format_id: {format_id!r}")
    require_fields(
        config,
        {
            "format_id",
            "name",
            "backbone",
            "prompt",
            "tasks",
            "head",
            "readout",
            "choice_strategy",
            "temperature",
        },
        CONFIG_FILE,
        optional=("extensions", "python_components", "pointwise_rows"),
    )
    backbone = require_fields(
        config["backbone"],
        {"model_type", "attention"},
        "backbone",
        optional=("quantization",),
    )
    prompt = require_fields(
        config["prompt"],
        {"file", "layout", "max_tokens"},
        "prompt",
        optional=(
            "chat_system",
            "binary_text",
            "score_anchor",
            "material_separator",
        ),
    )
    head = require_fields(
        config["head"],
        {"type", "file", "rows", "output_layout"},
        "head",
        optional=("options", "implementation_sha256"),
    )
    readout = require_fields(
        config["readout"], {"type"}, "readout", optional=("options",)
    )
    if head["file"] != HEAD_FILE:
        raise ValueError("expected a separate decision head")
    if head["output_layout"] not in ("label_rows", "per_candidate"):
        raise ValueError("invalid head output_layout")
    if "implementation_sha256" in head and (
        not isinstance(head["implementation_sha256"], str)
        or not re.fullmatch(r"[0-9a-f]{64}", head["implementation_sha256"])
    ):
        raise ValueError("head.implementation_sha256 must be a lowercase SHA-256")
    head_options = component_options(head, "head")
    readout_options = component_options(readout, "readout")
    if prompt["file"] != PROMPT_FILE or prompt["layout"] not in (
        "independent",
        "joint",
    ):
        raise ValueError("invalid deployment prompt file or layout")
    if config["choice_strategy"] not in ("listwise", "pointwise"):
        raise ValueError("invalid deployment choice strategy")
    for field in ("score_anchor", "material_separator"):
        if prompt.get(field) is not None and not isinstance(prompt[field], str):
            raise ValueError(f"prompt.{field} must contain resolved text")
    tasks = deployment_tasks(config, head["rows"])
    check_integrity(directory)
    body = checked_file(directory, PROMPT_FILE).read_text(encoding="utf-8")
    return {
        "name": config["name"],
        "format_id": NATIVE_TEMPLATE_FORMAT,
        **tasks,
        "body": body,
        "prompt": {
            "markers": {
                key: prompt[key]
                for key in ("score_anchor", "material_separator")
                if key in prompt
            },
            "context": {
                "syntax": "jinja",
                **{
                    key: prompt[key]
                    for key in ("chat_system", "binary_text")
                    if key in prompt
                },
            },
        },
        "question_layout": prompt["layout"],
        "max_prompt_tokens": prompt["max_tokens"],
        "attention": backbone["attention"],
        "readout": readout["type"],
        "readout_options": readout_options,
        "components": {
            "backbone": {
                "profile": {"model_type": backbone["model_type"]},
                "interface_version": INTERFACE_VERSIONS["backbones"],
            },
            "head": {
                **head_options,
                "type": head["type"],
                "interface_version": INTERFACE_VERSIONS["heads"],
            },
        },
        "head_rows": head["rows"],
        "head_output_layout": head["output_layout"],
        "deployment": {
            "choice_strategy": config["choice_strategy"],
            "fixed_choice_strategy": True,
            "quantization": backbone.get("quantization"),
        },
        "temperature": config["temperature"],
    }


def runtime_components(directory, head, manifest, dependencies, *, trust_export_code):
    name = head["type"]
    key = ("heads", name)
    reference = f"heads/{name}"
    fingerprint = head.get("implementation_sha256")
    if not isinstance(manifest, dict) or not isinstance(dependencies, dict):
        raise ValueError("expected component declarations")
    if (
        set(manifest) & set(dependencies)
        or (set(manifest) | set(dependencies)) - {reference}
        or (dependencies and fingerprint is not None)
    ):
        raise ValueError("unexpected component declarations in export")
    if dependencies:
        verify_dependencies(dependencies)
        return {}
    if manifest:
        if not trust_export_code:
            raise ValueError(CODE_TRUST_ERROR)
        components = directory / "components"
        if not components.resolve().is_relative_to(directory.resolve()):
            raise ValueError("the Python component directory must be inside the export")
        code = snapshot_components(components, manifest)[key]
    else:
        # Existing exports without an implementation digest used the installed component set.
        components = active_component_dir() if fingerprint else BUNDLED_COMPONENTS
        if components.resolve().is_relative_to(directory.resolve()):
            raise ValueError(
                "load the head from a project directory outside the export"
            )
        code = registered_code(components, *key)
        if code is None:
            raise ValueError(f"{reference}: no implementation in {components}")
    if fingerprint is not None and code.fingerprint() != fingerprint:
        raise ValueError(
            f"{reference}: implementation differs from the exported fingerprint"
        )
    return {key: code}


def load_deployment(directory, *, trust_export_code):
    if type(trust_export_code) is not bool:
        raise ValueError("trust_export_code must be boolean")
    config = json_component(checked_file(directory, CONFIG_FILE))
    manifest = config.get("python_components", {})
    dependencies = config.get("extensions", {})
    if manifest and not trust_export_code:
        raise ValueError(CODE_TRUST_ERROR)
    spec = expand_config(directory, config)
    code = runtime_components(
        directory,
        config["head"],
        manifest,
        dependencies,
        trust_export_code=trust_export_code,
    )
    return spec, code


def provenance_path(output: Path) -> Path:
    return output.parent / "provenance" / f"{output.name}.json"


def export_provenance(output):
    path = provenance_path(output)
    if not path.is_file():
        return {}
    try:
        metadata = json_component(path)
        if metadata.get("deployment_sha256") == file_sha256(output / INTEGRITY_FILE):
            return metadata
    except (OSError, ValueError):
        pass
    return {}
