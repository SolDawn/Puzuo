"""Render failed recipe checks without changing the recipe."""

from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

import yaml

from .terminal import fields, heading, location, quantity, styled
from ..core.settings import DEFAULT_READOUT
from ..recipe.model_directory import MODEL_FILE


def recipe_values(path, content=None):
    """Locate keys after YAML merge expansion, including explicit overrides."""
    if path.suffix.lower() not in {".yaml", ".yml"}:
        return {}, {}
    try:
        loader = yaml.SafeLoader(
            path.read_text(encoding="utf-8") if content is None else content
        )
        try:
            root = loader.get_single_node()
            if not isinstance(root, yaml.MappingNode):
                return {}, {}
            values = loader.construct_document(root)
            lines = {}

            def visit(node, prefix="", depth=0):
                for key, child in node.value:
                    if isinstance(key, yaml.ScalarNode):
                        name = prefix + key.value
                        lines[name] = key.start_mark.line + 1
                        if depth < 2 and isinstance(child, yaml.MappingNode):
                            visit(child, name + ".", depth + 1)
                        if name in ("network.nodes", "network.inputs") and isinstance(
                            child, yaml.SequenceNode
                        ):
                            for index, item in enumerate(child.value):
                                lines[f"{name}.{index}"] = item.start_mark.line + 1
                                if isinstance(item, yaml.MappingNode):
                                    visit(item, f"{name}.{index}.", depth + 1)
                        if name == "projector" and isinstance(child, yaml.SequenceNode):
                            for index, item in enumerate(child.value):
                                if isinstance(item, yaml.MappingNode):
                                    visit(item, f"projector.{index}.", depth + 1)
                                    nested = f"projector.{index}.options.input_size"
                                    if nested in lines:
                                        lines[f"projector.{index}.input_size"] = lines[
                                            nested
                                        ]

            visit(root)
            return values, lines
        finally:
            loader.dispose()
    except (OSError, ValueError, yaml.YAMLError):
        # An invalid or missing manifest must not mask its original diagnostic.
        return {}, {}


def lookup(values, path):
    for key in path.split("."):
        if isinstance(values, list) and key.isdecimal() and int(key) < len(values):
            values = values[int(key)]
        elif (
            key == "input_size"
            and isinstance(values, dict)
            and isinstance(values.get("options"), dict)
        ):
            values = values["options"].get(key)
        elif isinstance(values, dict) and key in values:
            values = values[key]
        else:
            return None
    return values


def field_value(key, values, lines, resolved, overrides):
    if key in overrides:
        return "--" + key.split(".")[-1].replace("_", "-"), overrides[key]
    if key in lines:
        return f"line {lines[key]}", lookup(values, key)
    if key == "types" and "tasks" in resolved:
        return "default", list(resolved["tasks"])
    if key == "question_layout":
        return "default", "independent"
    path = {
        "backbone.attention": "attention",
        "template": "components.template.type",
    }.get(key, key)
    value = lookup(resolved, path)
    if value is None:
        layout = values.get("question_layout", "independent")
        value = {
            "template": layout,
            "readout": "question-anchor" if layout == "joint" else DEFAULT_READOUT,
            "head": "linear",
            "labels": "standard",
            "deployment.choice_strategy": "pointwise"
            if lookup(values, "data.choice_strategy") == "pointwise"
            else "listwise",
        }.get(key)
    return ("default", value) if value is not None else ("not set", None)


def display_value(value):
    if isinstance(value, dict) and "name" in value:
        value = value["name"]
    elif isinstance(value, dict) and "type" in value:
        value = value["type"]
    if isinstance(value, str) and value and value.isprintable():
        return value
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except (ValueError, TypeError):
        return repr(value)


def print_conflict(index, conflict, values, lines, resolved, overrides):
    code = conflict["code"]
    print()
    print(styled(f"{index}  [{code}]", "1;31"), conflict["message"])
    paths = conflict.get("fields", ())
    if (
        not paths
        and code.startswith("training.")
        and (code in lines or code in overrides)
    ):
        paths = (code,)
    for key in paths:
        origin, value = field_value(key, values, lines, resolved, overrides)
        setting = key if origin == "not set" else f"{key}: {display_value(value)}"
        print(fields(origin, setting))
    if conflict["missing"]:
        print(fields("Needs", ", ".join(conflict["missing"])))

    if code == "component.missing":
        kind = conflict["component"]
        group = {"head": "heads", "template": "templates", "labels": "labels"}.get(kind)
        if group:
            print(fields("Catalog", f"puzuo components list --kind {group}"))


def print_diagnostics(report, config, *, command="Check", overrides=None, content=None):
    path = Path(config).expanduser()
    if path.is_dir():
        path /= MODEL_FILE
    values, lines = recipe_values(path, content)
    conflicts = report["conflicts"]
    with redirect_stdout(sys.stderr):
        print(heading(command, styled(quantity(len(conflicts), "conflict"), "1;31")))
        print(fields("Recipe", location(path)))
        for index, conflict in enumerate(conflicts, 1):
            print_conflict(
                index, conflict, values, lines, report["resolved"], overrides or {}
            )
