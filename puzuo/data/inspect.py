"""Inspect label balance and exact overlap in raw decision JSONL splits."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import hashlib
from heapq import nsmallest
from itertools import combinations
import json
from math import ceil
from pathlib import Path

from ..core.catalog import using_components
from ..core.tasks import (
    encode_target,
    question_options,
    resolve_task,
    resolve_task_layout,
)
from ..recipe.configuration import DATA_SPLITS
from ..recipe.model_directory import load_model
from ..runs.reports import check_destinations, staged_reports
from .records import load_record_json, validate_record


def canonical(value):
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode()).digest()


def inspect_tasks(experiment):
    if experiment is None:
        return {}, None, None
    spec = {key: experiment.components[key] for key in ("types", "labels")}
    _, tasks, limits = resolve_task_layout(spec)
    return spec, tasks, limits


def length_summary(histogram):
    values = sorted(histogram)
    total = sum(histogram.values())
    quantiles = []
    for fraction in (0.5, 0.95):
        cumulative = 0
        for value in values:
            cumulative += histogram[value]
            if cumulative >= ceil(total * fraction):
                quantiles.append(value)
                break
    return {
        "min": values[0],
        "p50": quantiles[0],
        "p95": quantiles[1],
        "max": values[-1],
    }


@dataclass
class Issues:
    count: int = 0
    examples: list = field(default_factory=list)

    def add(self, first, repeated):
        self.count += 1
        if len(self.examples) < 5:
            self.examples.append({"first": first, "repeated": repeated})

    def report(self):
        return {"count": self.count, "examples": self.examples}


def inspect_split(path, spec, tasks, limits):
    materials, questions_seen, records_seen = {}, {}, {}
    labels, positions, widths = (defaultdict(Counter) for _ in range(3))
    kinds, stages, lengths = Counter(), Counter(), Counter()
    duplicates, repeats, conflicts = Issues(), Issues(), Issues()
    records = 0
    with path.open(encoding="utf-8") as stream:
        for line, text in enumerate(stream, 1):
            if not text.strip():
                continue
            try:
                raw = load_record_json(text)
                validate_record(raw, tasks=tasks, spec=spec, limits=limits)
                records += 1
                state = raw["state"]
                material = (
                    " ".join(state.split()).casefold()
                    if isinstance(state, str)
                    else state
                )
                material_key = fingerprint(material)
                if material not in (None, "", [], {}):
                    materials.setdefault(material_key, line)
                lengths[
                    len(state) if isinstance(state, str) else len(canonical(state))
                ] += 1
                if (stage := raw.get("stage")) is not None:
                    stages[stage] += 1
                first = records_seen.setdefault(fingerprint(raw), line)
                if first != line:
                    duplicates.add(first, line)
                for question_id, question in raw["questions"].items():
                    kind = question["type"]
                    task = resolve_task(kind) if tasks is None else tasks[kind]
                    keys, _ = question_options(
                        task, kind, question.get("criteria"), spec
                    )
                    target = encode_target(task, keys, raw["targets"][question_id])
                    indices = target if isinstance(target, list) else [target]
                    accepted = tuple(sorted(keys[index] for index in indices))
                    kinds[kind] += 1
                    widths[kind][len(keys)] += 1
                    labels[kind].update(accepted)
                    positions[kind].update(index + 1 for index in indices)
                    point = {"line": line, "question_id": question_id}
                    key = fingerprint([material_key.hex(), question])
                    previous, previous_labels = questions_seen.setdefault(
                        key, (point, accepted)
                    )
                    if previous != point:
                        repeats.add(previous, point)
                        if previous_labels != accepted:
                            conflicts.add(previous, point)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line}: {exc}") from exc
    if not records:
        raise ValueError(f"{path}: expected at least one labeled record")
    summary = {
        "path": str(path.resolve()),
        "records": records,
        "questions": sum(kinds.values()),
        "unique_materials": len(materials),
        "material_chars": length_summary(lengths),
        "stages": stages,
        "by_task": {
            kind: {
                "count": count,
                "accepted_labels": labels[kind],
                "accepted_positions": positions[kind],
                "option_counts": widths[kind],
            }
            for kind, count in sorted(kinds.items())
        },
        "duplicate_records": duplicates.report(),
        "repeated_questions": repeats.report(),
        "conflicting_targets": conflicts.report(),
    }
    return summary, materials, {key: entry[0] for key, entry in questions_seen.items()}


def shared_summary(before, after):
    common = before.keys() & after.keys()
    sample = nsmallest(5, common)
    return {
        "count": len(common),
        "examples": [{"left": before[key], "right": after[key]} for key in sample],
    }


def inspect_data(paths, *, experiment=None):
    with using_components(
        experiment.component_code if experiment is not None else None
    ):
        return inspect_selected(paths, experiment)


def inspect_selected(paths, experiment):
    spec, tasks, limits = inspect_tasks(experiment)
    splits = {
        name: inspect_split(path, spec, tasks, limits)
        for name, path in paths.items()
        if path is not None
    }
    if not splits:
        raise ValueError(
            "provide at least one split with --train, --validation, --calibration, --test or a model recipe"
        )
    overlap = {}
    for left, right in combinations(splits, 2):
        _, left_materials, left_questions = splits[left]
        _, right_materials, right_questions = splits[right]
        overlap[f"{left}/{right}"] = {
            "materials": shared_summary(left_materials, right_materials),
            "questions": shared_summary(left_questions, right_questions),
        }
    return {
        "splits": {name: result[0] for name, result in splits.items()},
        "overlap": overlap,
    }


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument(
        "model",
        type=Path,
        nargs="?",
        help="recipe providing split paths and question types",
    )
    parser.add_argument(
        "--output", type=Path, help="save the JSON report to a new file"
    )
    for split in DATA_SPLITS:
        parser.add_argument(f"--{split}", type=Path, help=f"raw {split} JSONL file")
    args = parser.parse_args(argv)
    try:
        if args.output:
            check_destinations([args.output])
        model = load_model(args.model, require_train=False) if args.model else None
        experiment = model.experiment if model else None
        defaults = experiment.data_files if experiment else {}
        paths = {
            split: getattr(args, split) or defaults.get(split) for split in DATA_SPLITS
        }
        report = inspect_data(paths, experiment=experiment)
        if model:
            report.update(
                model=str(model.sources["model"]), components=str(model.component_dir)
            )
        result = json.dumps(report, indent=2, ensure_ascii=False)
        if args.output:
            with staged_reports([args.output]) as staged:
                staged[args.output].write_text(result + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(result)
