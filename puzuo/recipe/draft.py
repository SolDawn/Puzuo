"""Constrain recipe discovery using the actual checkpoint and labeled splits."""

from dataclasses import dataclass
from itertools import combinations
import os
import json
from pathlib import Path

from ..core.backbones import local_tokenizer, resolve_backbone_profile, BUILTINS
from ..core.catalog import active_component_dir
from ..core.discovery import available_components
from ..core.settings import QUESTION_LAYOUTS
from ..core.tasks import CORE_TASKS, DEFAULT_TASKS, CategoricalTask
from ..core.templates import (
    prompt_defaults,
    model_setting,
    resolved_score_anchor,
    scoring_token,
)
from ..data.records import (
    record_context,
    validate_record,
)
from .compatibility import backbone_error
from .discovery import discover
from .formatting import recipe_yaml


@dataclass(frozen=True)
class Checkpoint:
    family: str
    modes: list[str]
    limits: dict[str, str]


def tokenizer_limits(tokenizer, family, declarations=None):
    """Check the prompt defaults that the generated recipe will use."""
    limits = {}
    if not tokenizer.is_fast:
        limits["candidate-last"] = "requires a fast tokenizer with token offsets"
    try:
        tokenizer.get_chat_template()
    except ValueError:
        for layout in QUESTION_LAYOUTS:
            if (
                model_setting(
                    prompt_defaults(layout, declarations=declarations)[1], family
                )
                is not None
            ):
                limits[layout] = "requires a tokenizer chat template"
    anchor = resolved_score_anchor(
        prompt_defaults("independent", declarations=declarations)[0],
        family,
        required=True,
    )
    for readout in ("question-last", "question-anchor"):
        try:
            scoring_token(tokenizer, anchor, joint=readout == "question-anchor")
        except ValueError:
            limits[readout] = f"requires a single scoring token for {anchor!r}"
    return limits


def checkpoint_modes(base, directory):
    # Avoid importing project code until the user approves a checked preview.
    from ..core.registry import Registry, metadata

    family = json.loads((base / "config.json").read_bytes()).get("model_type")
    registry = Registry(directory)
    name = registry.adapter(family)
    if name and name not in BUILTINS:
        _, file = registry.resolve("backbones", name)
        return name, list(metadata(file, name).get("attention_modes", ["causal"]))
    config, profile, adapter = resolve_backbone_profile(base)
    validation = {
        mode: backbone_error(adapter, config, mode, False)
        for mode in profile["attention_modes"]
    }
    modes = [mode for mode, error in validation.items() if not error]
    if not modes:
        raise ValueError(
            next(iter(validation.values()), "No supported attention modes.")
        )
    return profile["model_type"], modes


def checkpoint_options(base, directory=None):
    if not (base / "config.json").is_file():
        raise ValueError(f"{base}: select a local checkpoint containing config.json.")
    from ..runs.snapshot import weight_stats

    if not any(
        name.endswith((".safetensors", ".bin")) and stat[0]
        for name, stat in weight_stats(base).items()
    ):
        raise ValueError(f"{base}: missing local model weights (.safetensors or .bin).")

    family, modes = checkpoint_modes(base, directory)
    tokenizer = local_tokenizer(base)
    from ..core.registry import Registry, metadata

    registry = Registry(directory)
    name = registry.adapter(
        json.loads((base / "config.json").read_bytes()).get("model_type")
    )
    declarations = {}
    if name:
        _, file = registry.resolve("backbones", name)
        details = metadata(file, name)
        if "prompt_defaults" in details:
            declarations[family] = details["prompt_defaults"]
    limits = tokenizer_limits(tokenizer, family, declarations)
    if all(layout in limits for layout in QUESTION_LAYOUTS):
        raise ValueError(f"{family}: choose a tokenizer with a chat template.")
    return Checkpoint(family, modes, limits)


class DraftTask(CategoricalTask):
    """Count slots for project tasks. Preview checks the real options contract."""

    def options(self, criteria, spec):
        if not isinstance(criteria, (dict, list)):
            raise ValueError("expected option descriptions or a mapping for the wizard")
        return [str(i) for i in range(len(criteria))], list(
            criteria.values()
        ) if isinstance(criteria, dict) else criteria


def data_requirements(path, directory=None):
    """Keep only the largest option count per type, even for large JSONL files."""
    if not path.is_file():
        raise ValueError(f"{path}: select an existing labeled JSONL file.")
    tasks = dict(CORE_TASKS)
    for row in available_components(directory or active_component_dir(), "types"):
        if (
            row.get("name")
            and row["source"] in ("project", "bundled")
            and row["status"] != "unavailable"
        ):
            tasks.setdefault(row["name"], DraftTask())
    limits = dict.fromkeys(tasks)
    counts: dict[str, int] = {}
    from ..data.sources import read_records

    for number, record in read_records(path):
        with record_context(path, number):
            validate_record(record, tasks=tasks, limits=limits)
            for question in record["questions"].values():
                kind = question["type"]
                counts[kind] = max(counts.get(kind, 0), len(question["criteria"]))
    if not counts:
        raise ValueError(f"{path}: no labeled questions.")
    return counts


def draft_components(target, checkpoint, datasets):
    required = {
        kind: max(counts.get(kind, 0) for counts in datasets)
        for kind in dict.fromkeys(k for counts in datasets for k in counts)
    }
    rows = []
    directory = active_component_dir(target.parent)
    for row in available_components(directory):
        if row.get("source") not in ("project", "bundled"):
            continue
        if "error" in row or "unresolved" in row:
            rows.append(row)
            continue
        group = row["group"]
        if group == "backbones":
            if row["name"] != checkpoint.family:
                continue
            row["attention_modes"] = checkpoint.modes
        if group == "labels":
            short = [
                f"{kind} needs {size} codes, found {row['counts'].get(kind, 0)}"
                for kind, size in required.items()
                if row["counts"].get(kind, 0) < size
            ]
            if short:
                row["unresolved"] = ". ".join(short)
        if group in ("readouts", "templates"):
            reason = checkpoint.limits.get(row["question_layout"])
            if group == "readouts":
                reason = checkpoint.limits.get(row["name"], reason)
            if reason:
                row["unresolved"] = reason
        rows.append(row)
    if not any(
        row["group"] == "labels" and "unresolved" not in row and "error" not in row
        for row in rows
    ):
        needs = ", ".join(f"{kind} ({n})" for kind, n in required.items())
        raise ValueError(f"{directory}/labels: no answer codes cover {needs}.")
    return rows, required


def type_choices(rows, family, required, *, blocked=None):
    """Only offer complete type sets covering every question in all splits."""
    choices = []
    conflicts = []
    optional = [kind for kind in DEFAULT_TASKS if kind not in required]
    for size in range(len(optional) + 1):
        for extra in combinations(optional, size):
            types = [
                kind
                for kind in dict.fromkeys((*CORE_TASKS, *required))
                if kind in required or kind in extra
            ]
            report = discover(rows, {"backbones": family, "types": types})
            if report["ok"]:
                choices.append(types)
            else:
                if blocked is not None:
                    blocked[",".join(types)] = " ".join(report["conflicts"])
                if not extra:
                    conflicts = report["conflicts"]
    if not choices:
        raise ValueError(" ".join(conflicts) + " Run puzuo components check.")
    return choices


def recipe_content(target, example, base, files):
    def relative(path):
        return Path(os.path.relpath(path, target.parent)).as_posix()

    recipe = {
        "name": target.parent.name,
        **example,
        "backbone": {"path": relative(base), **example["backbone"]},
        "data": {key: relative(path) for key, path in files.items()},
        "training": {"epochs": 1},
    }
    return recipe_yaml(recipe).encode("utf-8")
