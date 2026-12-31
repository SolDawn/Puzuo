"""Browse component declarations without importing project code or loading weights."""

import ast
from pathlib import Path
from types import SimpleNamespace

from ..recipe.compatibility import (
    describe_backbone,
    readout_capabilities,
    readout_requirements,
    scoring_capabilities,
    task_capabilities,
)
from . import catalog
from .backbones import BUILTINS
from .component_check import CHECK_ERRORS, template_declaration
from .contracts import Component
from .extensions import check_interface_version
from .readouts import READOUTS, reads_candidates
from .tasks import CORE_TASKS, option_count_is_valid, read_task_labels


GROUPS = ("readouts", "heads", "templates", "types", "labels", "backbones")

PURPOSE = {
    "question-max": "Pool the maximum of each feature across valid tokens.",
    "attention-pooling": "Use the final token to attend over all valid tokens.",
    "question-mean": "Average all unmasked token states into one vector per question.",
    "question-last": "Read the final scoring token of each independent prompt.",
    "question-anchor": "Read one anchor per question in a shared prompt.",
    "candidate-last": "Read the last token of each candidate separately.",
    "noul": "Decide between false and true using two explicit criteria.",
    "choice": "Choose among named options, allowing multiple acceptable targets.",
    "score": "Predict an ordered level and its expected value.",
}


def core_details(group, name, implementation):
    if group == "backbones":
        modes = list(implementation.attention_modes)
        packed = list(implementation.packed_attention_modes)
        component = describe_backbone(name, implementation, modes, bool(packed))
        kind = "Text encoder" if implementation.is_encoder else "Causal text decoder"
        return {
            "description": "Frozen token embeddings for network inputs with encoder: embedding."
            if getattr(implementation, "embedding_only", False)
            else f"{kind} with {', '.join(modes)} attention.",
            "attention_modes": modes,
            "packed_attention_modes": packed,
            "provides": sorted(component.provides),
            "requires": sorted(component.requires),
        }
    if group == "types":
        return {
            "description": PURPOSE.get(name, implementation.__doc__ or name),
            "provides": sorted(task_capabilities({name: implementation})),
            "requires": ["head.option_scores"],
        }
    readout = implementation()
    provides = readout_capabilities(readout)
    joint = "readout.question_anchors" in provides
    needs = readout_requirements(reads_candidates(readout), joint)
    if reads_candidates(readout):
        needs.append("backbone.attention.causal")
    return {
        "description": PURPOSE.get(name, implementation.__doc__ or name),
        "question_layout": "joint" if joint else "independent",
        "provides": sorted(provides),
        "requires": needs,
    }


def head_declaration(body, factory):
    """Follow simple local inheritance only. Dynamic factories need a runtime check."""
    classes = {node.name: node for node in body if isinstance(node, ast.ClassDef)}
    chain = []
    while True:
        node = classes.get(factory.id) if isinstance(factory, ast.Name) else None
        if not node or node in chain or node.decorator_list or len(node.bases) > 1:
            raise ValueError(
                "Dynamic head definition. Run puzuo components check to inspect it."
            )
        chain.append(node)
        if not node.bases:
            break
        factory = node.bases[0]
    return [item for cls in reversed(chain) for item in cls.body], ast.get_docstring(
        chain[0]
    )


def head_details(path, name):
    body, exports = catalog.read_component_declarations(path)
    members, description = head_declaration(body, exports[name])

    def literal(key, default):
        expr = catalog.assignment(members, key)
        if expr is None:
            return default
        try:
            return ast.literal_eval(expr)
        except (ValueError, TypeError):
            raise ValueError(
                f"Dynamic {key}. Run puzuo components check to inspect it."
            ) from None

    version = literal("interface_version", None)
    check_interface_version(version, "heads", name)
    methods = {node.name for node in members if isinstance(node, ast.FunctionDef)}
    if not {"build", "validate"} <= methods:
        raise ValueError("Cannot resolve build and validate from the head declaration")
    only = literal("candidate_only", False)
    candidate = "score_candidates" in methods
    if type(only) is not bool or (only and not candidate):
        raise ValueError(
            "candidate_only must be boolean and requires score_candidates when true"
        )
    metadata = SimpleNamespace(
        provides=literal("provides", ()), requires=literal("requires", ())
    )
    head = Component.describe(
        "head",
        name,
        provides=scoring_capabilities(candidate, only),
        implementations=(metadata,),
    )
    if not description and len(exports) == 1:
        description = ast.get_docstring(ast.Module(body=body, type_ignores=[]))
    needs = set(head.requires)
    if only:
        needs.add("readout.candidate_features")
    elif not candidate:
        needs.add("readout.question_features")
    return {
        "description": (
            description
            or f"Score {'candidates' if only else 'questions'} using {name}."
        ).splitlines()[0],
        "interface_version": version,
        "provides": sorted(head.provides),
        "requires": sorted(needs),
    }


def file_details(row):
    name, group, path = row["name"], row["group"], Path(row["path"])
    if group == "heads":
        return head_details(path, name)
    if group == "labels":
        labels = read_task_labels(path)
        counts = {kind: len(codes) for kind, codes in labels.items()}
        for kind, count in counts.items():
            if kind in CORE_TASKS and not option_count_is_valid(
                CORE_TASKS[kind], count
            ):
                raise ValueError(f"{kind}: invalid answer-code count {count}")
        return {
            "description": "Answer codes for "
            + ", ".join(f"{k} ({v})" for k, v in counts.items())
            + ".",
            "counts": counts,
            "provides": [],
            "requires": [],
        }
    template, uses_anchor = template_declaration(name, path)
    return {
        "description": "Render multiple questions in one prompt with per-question anchors."
        if row["question_layout"] == "joint"
        else "Render each question in its own prompt.",
        "uses_anchor": uses_anchor,
        "provides": sorted(template.provides - {"template.token_labels"}),
        "requires": ["task.options", "task.answer_rows"],
    }


ALL_GROUPS = (*GROUPS, *sorted(set(catalog.SUFFIXES) - set(GROUPS)))


def available_components(component_dir, kind=None):
    from .registry import (
        check_version,
        Registry,
        dependency_versions,
        recipe_parameters,
    )

    registry = Registry(component_dir)
    defaults = {"types": CORE_TASKS, "backbones": BUILTINS, "readouts": READOUTS}
    groups = [kind] if kind else [g for g in ALL_GROUPS if g != "tasks"]
    for group in groups:
        for row in registry.rows("tasks" if group == "types" else group):
            name = row["name"]
            row["group"] = group
            row["status"] = "unavailable"
            if "error" not in row:
                try:
                    if group == "types" and (
                        name not in CORE_TASKS or row["source"] != "bundled"
                    ):
                        flags = {
                            key: row.get(key, False)
                            for key in (
                                "pointwise",
                                "consistency",
                                "ordered",
                                "candidate_scoring",
                                "binary",
                            )
                        }
                        row["provides"] = sorted(
                            set(row["provides"])
                            | task_capabilities({name: SimpleNamespace(**flags)})
                        )
                        row["requires"] = sorted(
                            set(row["requires"]) | {"head.option_scores"}
                        )
                        row.setdefault("description", PURPOSE.get(name, name))
                    elif group in defaults and name in defaults[group]:
                        row.update(core_details(group, name, defaults[group][name]))
                    elif group in ("labels", "templates", "heads"):
                        row.update(file_details(row))
                    elif group == "backbones":
                        row.setdefault("attention_modes", ["causal"])
                        row["provides"] = sorted(
                            set(row["provides"])
                            | {
                                "backbone.hidden_states",
                                "backbone.output_embeddings",
                                *(
                                    "backbone.attention." + m
                                    for m in row["attention_modes"]
                                ),
                            }
                        )
                        row.setdefault("packed_attention_modes", [])
                    elif group == "readouts":
                        row.setdefault("question_layout", "independent")
                        if not row["provides"]:
                            row["provides"] = ["readout.question_features"]
                    if group == "heads":
                        choices = ["random"]
                        if row.get("supports_token_initialization"):
                            choices.append("token")
                        row["parameters"] = {
                            "initialization": {
                                "type": "string",
                                "enum": choices,
                                "default": "random",
                            },
                            **row["parameters"],
                        }
                    row["parameters"] = {
                        **recipe_parameters(group, row.get("uses_schedule", True)),
                        **row["parameters"],
                    }
                    check_version(row.get("requires_puzuo"), name)
                    dependency_versions(row.get("dependencies", []))
                    row["status"] = (
                        "conditional"
                        if row["requires"]
                        else "supported"
                        if row["source"] == "bundled"
                        else "unverified"
                    )
                except CHECK_ERRORS as exc:
                    row["unresolved"] = str(exc)
            yield row
