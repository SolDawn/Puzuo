"""Validate component files and declared capabilities without a model checkpoint."""

from pathlib import Path

from jinja2 import TemplateError

from ..recipe.compatibility import (
    describe_backbone,
    head_capabilities,
    readout_capabilities,
    task_capabilities,
)
from ..recipe.model_directory import Selection
from . import catalog
from .backbones import BUILTINS
from .contracts import Component
from .heads import check_head_factory
from .kinds import BY_GROUP
from .readouts import READOUTS
from .tasks import CORE_TASKS, read_task_labels
from .templates import (
    check_template_anchors,
    has_candidate_positions,
    parse_prompt,
    prompt_environment,
    recipe_prompt,
)


CHECK_ERRORS = (
    OSError,
    ValueError,
    KeyError,
    TypeError,
    ImportError,
    RuntimeError,
    TemplateError,
)


def component_capabilities(component_dir, group, name, path):
    if group == "heads":
        selection = Selection(component_dir, {}, {}, {})
        selection.python(name, group, group)
        with catalog.using_components(selection.code):
            component = catalog.implementation(group, name)
            check_head_factory(component, name)
            return Component.describe(
                "head",
                name,
                provides=head_capabilities(component),
                implementations=(component,),
            )
    if group == "templates":
        return template_declaration(name, path)[0]
    from .registry import validate_contract

    component = catalog.instantiate(catalog.python_code(group, path, name=name))
    validate_contract(group, name, component)
    return Component.describe(BY_GROUP[group].kind, name, implementations=(component,))


def template_declaration(name, path):
    body = path.read_text(encoding="utf-8")
    layout = path.parent.name
    prompt = recipe_prompt(body, layout, {})
    settings = prompt["markers"]
    env = prompt_environment()
    source = parse_prompt(env, body)
    env.from_string(source)
    available = {
        "template.token_ids",
        "template.token_offsets",
        "template.token_labels",
    }
    joint = layout == "joint"
    uses_anchor = check_template_anchors(source, joint=joint)
    if joint:
        available.add("template.question_positions")
    if has_candidate_positions(source):
        available.add("template.candidate_positions")
    if settings.get("material_separator"):
        available.add("template.material_boundary")
    return Component.describe("template", name, provides=available), uses_anchor


def check_components(component_dir):
    issues, checked = [], []
    rows = list(catalog.list_components(component_dir, sorted(catalog.SUFFIXES)))
    for row in rows:
        group, name, path = row["group"], row["name"], row["path"]
        try:
            if "error" in row:
                raise ValueError(row["error"])
            if group == "labels":
                read_task_labels(Path(path))
            else:
                checked.append(
                    (
                        path,
                        name,
                        component_capabilities(component_dir, group, name, Path(path)),
                    )
                )
        except CHECK_ERRORS as exc:
            message = str(exc).removeprefix(f"{path}: ")
            issues.append(
                {"path": path, "message": f"{name}: {message}" if name else message}
            )
    available = set().union(*(component.provides for _, _, component in checked))
    for readout in READOUTS.values():
        available.update(readout_capabilities(readout()))
    for kind, task in CORE_TASKS.items():
        available.update(task_capabilities({kind: task}))
    for model_type, adapter in BUILTINS.items():
        backbone = describe_backbone(
            model_type,
            adapter,
            adapter.attention_modes,
            bool(adapter.packed_attention_modes),
        )
        available.update(backbone.provides)
    for path, name, component in checked:
        missing = sorted(component.requires - available)
        if missing:
            issues.append(
                {
                    "path": str(path),
                    "message": f"{name}: components have no provider for: {', '.join(missing)}",
                }
            )
    return {
        "directory": str(component_dir),
        "ok": not issues,
        "groups": sorted(catalog.SUFFIXES),
        "checked": len(rows),
        "issues": issues,
    }
