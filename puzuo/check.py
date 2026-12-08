"""Check a model YAML and preview the exact tokens used for scoring."""

import argparse
from collections import Counter
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

from .core.catalog import BUNDLED_COMPONENTS
from .core.contracts import Conflict, DiagnosticError, Plan, format_conflicts
from .core.pointwise import deployment_views
from .data.prepare import parse_row, training_records
from .data.records import load_record_json, question_context, record_context
from .data.splits import check_data_files, split_data_options
from .recipe.assembly import ASSEMBLY_ERRORS, compile_recipe, load_model_inputs
from .recipe.compatibility import validate_training_views
from .recipe.configuration import DATA_SPLITS
from .recipe.fingerprints import extensions
from .recipe.model_directory import merge_recipe


def preview(config, sample=None, *, scope=None, device=None, split=None, line=None):
    def replay(changes=None):
        return check_recipe(
            config,
            sample,
            scope=scope,
            device=device,
            split=split,
            line=line,
            changes=changes,
        )

    report = replay()
    if report["alternatives"]:
        verified, skipped = verified_alternatives(report["alternatives"], replay)
        report["alternatives"] = verified
        if skipped:
            report["coverage"]["alternative_verification"] = {
                "skipped": len(skipped),
                "reasons": dict(Counter(code for codes in skipped for code in codes)),
            }
    return report


def verified_alternatives(suggestions, replay):
    """Only present edits that pass the original check, including its data or sample."""
    checked = {}
    verified: list[dict] = []
    skipped: list[set[str]] = []
    for suggestion in suggestions:
        changes = suggestion["changes"]
        impacts = [suggestion["impact"]]
        tried = {suggestion["conflict"]}
        while True:
            key = json.dumps(changes, sort_keys=True)
            if key not in checked:
                checked[key] = replay(changes)
            result = checked[key]
            if result["ok"]:
                if not any(item["changes"] == changes for item in verified):
                    verified.append(
                        {**suggestion, "changes": changes, "impact": " ".join(impacts)}
                    )
                break
            followup = next(
                (
                    item
                    for item in result["alternatives"]
                    if item["conflict"] not in tried
                    and merge_recipe(changes, item["changes"])
                    == merge_recipe(item["changes"], changes)
                ),
                None,
            )
            if followup is None:
                skipped.append({item["code"] for item in result["conflicts"]})
                break
            tried.add(followup["conflict"])
            impacts.append(followup["impact"])
            changes = merge_recipe(changes, followup["changes"])

    def edit_count(fragment):
        return sum(
            edit_count(value) if isinstance(value, dict) else 1
            for value in fragment.values()
        )

    return sorted(verified, key=lambda item: edit_count(item["changes"])), skipped


def preview_split(experiment, assembly, split, line, coverage):
    path = experiment.data_files.get(split)
    if path is None:
        raise ValueError(f"data.{split} is not configured")
    options = split_data_options(
        assembly.data, assembly.spec["deployment"], training=split == "train"
    )
    prompts = {}

    def capture(key, prompt, *, chunk=None):
        prompts[key] = describe_prompt(assembly.template, prompt, chunk=chunk)

    for _, rows in training_records(
        path, assembly.template, options, line_number=line, on_prompt=capture
    ):
        coverage["splits"][split] = {"records": 1, "views": len(rows)}
        yield prompts
        return
    raise ValueError(f"{path}:{line}: expected a JSONL record at this line")


def scan_configured_splits(experiment, assembly, scope, coverage):
    for split, path in experiment.data_files.items():
        if path is None:
            continue
        options = split_data_options(
            assembly.data, assembly.spec["deployment"], training=split == "train"
        )
        count = coverage["splits"][split] = {"records": 0, "views": 0}
        has_pairs = has_ordered = False
        for _, rows, prompts in scan_split(
            path, assembly.template, options, preview=split == "train"
        ):
            count["records"] += 1
            count["views"] += len(rows)
            if prompts:
                yield prompts
            has_pairs |= any("choice_pair" in row for row in rows)
            has_ordered |= any(
                assembly.template.view_tasks[row["type"]].ordered for row in rows
            )
        if not count["views"]:
            raise ValueError(f"{path}: no labeled questions")
        if split == "train" and scope == "train":
            validate_training_views(experiment.training, has_pairs, has_ordered)


def check_recipe(config, sample, *, scope, device, split, line, changes):
    scope = scope or ("sample" if sample is not None or split else "train")
    coverage = {
        "scope": scope,
        "model_shapes": False,
        "splits": {},
        "sample": str(sample) if sample else None,
    }

    if split:
        coverage["line"] = line
    try:
        model, base = load_model_inputs(
            config, require_train=scope in ("data", "train"), changes=changes
        )
        experiment = model.experiment
        if scope in ("data", "train"):
            check_data_files(experiment)
    except DiagnosticError as exc:
        return {**Plan(conflicts=(exc.conflict,)).report(), "coverage": coverage}
    except ASSEMBLY_ERRORS as exc:
        return {
            **Plan(
                conflicts=(Conflict("recipe.invalid", "recipe", str(exc)),)
            ).report(),
            "coverage": coverage,
        }
    plan = compile_recipe(
        experiment,
        base,
        inspect_model=scope == "train",
        device=device,
        training_checks=scope != "sample",
    )
    coverage["model_shapes"] = scope == "train" and plan.ok
    previews = []
    paths = dict(model.sources)
    plugins = {}
    if plan.ok:
        assembly = plan.assembly
        try:
            plugins = extensions(assembly, source_paths=True)
            if split is not None:
                previews.extend(
                    preview_split(experiment, assembly, split, line, coverage)
                )
            elif scope == "sample":
                previews.extend(sample_previews(assembly, sample))
            elif scope in ("data", "train"):
                previews.extend(
                    scan_configured_splits(experiment, assembly, scope, coverage)
                )
        except DiagnosticError as exc:
            plan = plan.with_conflicts(exc.conflict)
        except ASSEMBLY_ERRORS as exc:
            plan = plan.with_conflicts(Conflict("sample.invalid", "data", str(exc)))
    return {
        **plan.report(),
        "model": str(model.sources["model"]),
        "name": model.name,
        "coverage": coverage,
        "component_sources": component_sources(model, paths, plugins, base, plan),
        "components": str(model.component_dir),
        "output": str(experiment.output_dir),
        "sources": {kind: str(path) for kind, path in paths.items()},
        "data_files": {
            split: str(path)
            for split, path in experiment.data_files.items()
            if path is not None
        },
        "extensions": plugins,
        "previews": previews[0] if previews else {},
        "samples": previews,
    }


def component_sources(model, paths, plugins, base, plan):
    def location(path):
        origin = (
            "bundled"
            if path.is_relative_to(BUNDLED_COMPONENTS)
            else "checkpoint"
            if path.is_relative_to(base)
            else "project"
        )
        return {"origin": origin, "path": str(path)}

    result = {
        key: location(Path(item["path"]))
        if "path" in item
        else {"origin": "installed", **item}
        for key, item in plugins.items()
    }
    fields = {"templates": "template", "labels": "labels"}
    data = plan.resolved.get("data_components", model.experiment.data_components)
    for key in data:
        field = fields[key.split("/", 1)[0]]
        if field in paths:
            result[key] = location(paths[field])
    fields.update({"heads": "head", "readouts": "readout"})
    for name, item in result.items():
        field = fields[name.split("/", 1)[0]]
        item["selection"] = "explicit" if field in model.explicit_fields else "default"
    return result


def scan_split(path, template, options, *, preview):
    prompts = {}
    seen = 0

    def capture(key, prompt, *, chunk=None):
        if preview and seen < 3:
            prompts[key] = describe_prompt(template, prompt, chunk=chunk)

    for number, rows in training_records(path, template, options, on_prompt=capture):
        yield number, rows, prompts.copy()
        prompts.clear()
        seen += 1


def sample_previews(assembly, sample):
    template, options = assembly.template, assembly.spec["deployment"]
    previews = {}

    def save_prompt(key, prompt, *, chunk=None):
        previews[key] = describe_prompt(template, prompt, chunk=chunk)

    with record_context(sample, None):
        request = load_record_json(sample.read_text(encoding="utf-8"))
        if not isinstance(request, dict):
            raise ValueError(
                "sample must be a JSON object containing state and questions"
            )
        if "targets" in request:
            list(
                parse_row(
                    request,
                    template,
                    None,
                    choice_strategy=options["choice_strategy"],
                    line_number=1,
                    on_prompt=save_prompt,
                )
            )
        else:
            native, _ = deployment_views(request, options["choice_strategy"], template)
            if template.joint:
                for chunk, prompts in enumerate(
                    template.render_request(request.get("state"), native["questions"])
                ):
                    for key, prompt in prompts.items():
                        save_prompt(key, prompt, chunk=chunk)
            else:
                for key, question in native["questions"].items():
                    with question_context(key):
                        save_prompt(
                            key, template.render(request.get("state"), key, question)
                        )
    yield previews


def describe_prompt(template, prompt, *, chunk=None):
    result = {
        "prompt": prompt.text,
        "tokens": len(prompt.input_ids),
        "rows": prompt.rows,
        "options": dict(zip(prompt.keys, prompt.descriptions)),
    }
    if chunk is not None:
        result["chunk"] = chunk
        result["option_labels"] = dict(
            zip(prompt.keys, template.labels_for(prompt.kind, len(prompt.keys)))
        )
    if prompt.prefix_length:
        result["material_end"] = prompt.prefix_length
    if prompt.candidate_positions is not None:
        result["candidate_positions"] = dict(
            zip(prompt.keys, prompt.candidate_positions)
        )
    elif (
        prompt.question_position is not None
        or getattr(template.readout_impl, "question_pooling", None) == "last"
    ):
        position = (
            prompt.question_position
            if prompt.question_position is not None
            else len(prompt.input_ids) - 1
        )
        token = prompt.input_ids[position]
        value = template.tokenizer.decode([token], clean_up_tokenization_spaces=False)
        result["anchor"] = {"position": position, "token_id": token, "text": value}
    elif getattr(template.readout_impl, "question_pooling", None) == "mean":
        result["mean_range"] = [0, len(prompt.input_ids)]
    return result


def print_joint_sample(sample_index, previews):
    previous_chunk = None
    for question, item in previews.items():
        chunk = item["chunk"]
        if chunk != previous_chunk:
            print(
                f"\nSample {sample_index}, chunk {chunk + 1} ({item['tokens']} tokens)"
            )
            print(item["prompt"])
            previous_chunk = chunk
        anchor = item["anchor"]
        print(
            f"\nQuestion {question} (anchor at token {anchor['position']}, {anchor['text']!r}, id {anchor['token_id']})"
        )
        for key, label in item["option_labels"].items():
            value = item["options"][key]
            description = json.dumps(
                key if value is None else value, ensure_ascii=False
            )
            print(f"  {label} → {key} → {description}")


def print_preview(report):
    if "model" not in report:
        return
    resolved = report["resolved"]
    print(f"{report['name']}  {report['model']}")
    print(f"{'output':<18} {report['output']}")
    print(f"{'components':<18} {report['components']}")
    if resolved.get("profile"):
        profile = resolved["profile"]
        print(f"backbone  {resolved['base']}  ({profile['model_type']})")
        print(f"layout    {resolved['question_layout']}")
        print(f"attention {resolved['attention']}")
        print(f"tasks     {', '.join(resolved['tasks'])}")
    print(f"coverage           {json.dumps(report['coverage'], ensure_ascii=False)}")
    for name, item in report["component_sources"].items():
        print(f"{name:<28} {item['origin']} ({item['selection']})")
    for kind, path in report["data_files"].items():
        print(f"data.{kind:<13} {path}")
    for sample_index, previews in enumerate(report["samples"], 1):
        if resolved["question_layout"] == "joint":
            print_joint_sample(sample_index, previews)
            continue
        for question, item in previews.items():
            print(
                f"\nSample {sample_index}, question {question} ({item['tokens']} tokens)"
            )
            print(item["prompt"])
            for field in (
                "material_end",
                "anchor",
                "candidate_positions",
                "mean_range",
                "options",
            ):
                if field in item:
                    print(f"{field:<20} {json.dumps(item[field], ensure_ascii=False)}")


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument(
        "model", type=Path, help="recipe YAML or directory containing model.yaml"
    )
    parser.add_argument(
        "--sample", type=Path, help="one JSON request with state and questions"
    )
    parser.add_argument(
        "--split",
        choices=DATA_SPLITS,
        help="preview one record from a configured split with --line",
    )
    parser.add_argument("--line", type=int, help="1-based physical JSONL line number")
    parser.add_argument(
        "--scope",
        choices=("recipe", "data", "train"),
        help="validation scope (default: train; omit when previewing one sample)",
    )
    parser.add_argument(
        "--device", help="check the training attention backend for this device"
    )
    parser.add_argument(
        "--json", action="store_true", help="print a machine-readable report"
    )
    args = parser.parse_args(argv)
    if (args.split is None) != (args.line is None) or (
        args.line is not None and args.line < 1
    ):
        parser.error("use --split NAME with --line N (N >= 1)")
    if args.sample and args.split:
        parser.error("choose one of --sample FILE or --split NAME --line N")
    sample_requested = bool(args.sample or args.split)
    if args.scope and sample_requested:
        parser.error("choose a validation scope or a single sample")
    with redirect_stdout(sys.stderr):
        report = preview(
            args.model,
            args.sample,
            scope=args.scope,
            device=args.device,
            split=args.split,
            line=args.line,
        )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print_preview(report)
    if not report["ok"]:
        parser.exit(2, f"{parser.prog}: error: {format_conflicts(report)}\n")
