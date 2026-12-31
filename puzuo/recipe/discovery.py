"""Find complete component combinations from declarations, without a checkpoint."""

from itertools import product
from ..core.kinds import EXTRA_FIELDS as EXTRA_FIELDS, MULTIPLE as MULTIPLE

from ..core.contracts import Conflict
from ..core.kinds import BY_GROUP
from ..core.discovery import GROUPS
from ..core.settings import ATTENTION_MODES
from .configuration import layout_attention_modes


ASSEMBLY_STEPS = ("types", "templates", "readouts", "heads", "attention", "labels")
DISCOVERY_GROUPS = (*GROUPS, "attention")


def static_tasks(pool, names):
    exclusive = (
        set()
        if len(names) == 1
        else {"task.choice_only", "task.score_only", "task.matching_only"}
    )
    return {"task.options", "task.answer_rows"}.union(
        *(
            set(row.get("provides", ())) - exclusive
            for row in pool["types"]
            if row["name"] in names
        )
    )


def head_limits(row, provides):
    if "head.question_scores" not in provides:
        yield "Use candidate-last with a candidate-scoring task, causal attention and a fast tokenizer."
    elif "head.candidate_scores" not in provides:
        yield "Requires a single feature vector per question."
    if "task.score_only" in row["requires"]:
        yield "Use only score questions with levels ordered from low to high."


def decoder_limits(row):
    yield "Use only sequence with joint word positions and a shared head. Set decoder.tags to the exact training vocabulary."
    if row.get("structured"):
        yield "Structured sequence training requires global NLL without task-specific losses."


def media_limits(row):
    if row["group"] in ("transforms", "encoders"):
        yield "Use a state field with a matching transform and encoder, independent question layout and a question readout."
        if row.get("checkpoint_family"):
            yield f"Choose a local {row['checkpoint_family']} checkpoint. Native prompt context requires the main checkpoint and causal attention."
        if row.get("size_multiple"):
            yield f"Image size must be a multiple of {row['size_multiple']}."


def restrictions(row, selection):
    if "error" in row or "unresolved" in row:
        return
    group = row["group"]
    provides = row.get("provides", ())
    yield from media_limits(row)
    if group == "readouts":
        if "readout.candidate_features" in provides:
            yield "Use a candidate-scoring task, causal attention and a fast tokenizer with token offsets."
            yield "Render option.end once after each candidate in an independent template."
        if row["name"] == "question-last":
            yield "End the prompt with a single scoring token and no trailing whitespace."
        if "readout.packed" not in provides:
            yield "Shared-prefix training is unavailable."
    if group == "decoders":
        yield from decoder_limits(row)
    if group == "heads":
        yield from head_limits(row, provides)
    if row.get("question_layout") == "joint":
        yield "Joint layout requires question-anchor and listwise choice without paired views."
    elif group == "templates":
        if not row["uses_anchor"]:
            yield "No question.anchor marker for question-last."
        if "template.candidate_positions" not in provides:
            yield "No option.end markers for candidate-last."
    if group == "backbones":
        yield "Select this family via backbone.path. Checkpoint details may further restrict attention."
        if len(selection) == 1:
            modes = ", ".join(row["packed_attention_modes"]) or "none"
            yield f"Shared-prefix modes: {modes}."
    yield from parameter_limits(row)
    if group == "types" and "task.ordered" in provides:
        yield "Use at least two levels. Targets are zero-based level indices."


def parameter_limits(row):
    if row.get("target_kinds"):
        yield "Supported target formats: " + ", ".join(row["target_kinds"]) + "."
    if row.get("scope") == "retrieval":
        yield "Use matching with two independent equal-width query and document towers and a per-question loss."
        if row.get("batch_negatives"):
            yield "Set training.batch_size to at least 2 and include different documents in each local microbatch."
    if row.get("scope") == "embedding":
        yield "Add a per-question loss and use single-label questions with repeated class IDs in each microbatch."
    for key, rule in row.get("parameters", {}).items():
        if rule.get("required") and "default" not in rule:
            yield f"Set {row['name']}.{key} before running this recipe."


def names_for(group, value):
    if group in MULTIPLE and isinstance(value, list):
        return value
    return [value]


def extra_rows(pool, selection):
    for group in EXTRA_FIELDS.keys() & selection.keys():
        for name in names_for(group, selection[group]):
            yield next((row for row in pool[group] if row["name"] == name), None)


def fits(components, available):
    if any(not available.issuperset(c["requires"]) for c in components):
        return False
    keys = {
        ("tasks" if c["group"] == "types" else c["group"]) + "/" + c["name"]
        for c in components
    }
    combined = available | keys
    return all(combined.isdisjoint(c.get("conflicts", ())) for c in components)


def target_mismatches(tasks, objectives):
    for loss in objectives:
        targets = loss.get("target_kinds")
        if loss.get("group") != "losses" or not targets:
            continue
        for task in tasks:
            kind = task.get("output_kind", "categorical")
            if kind not in targets:
                yield Conflict.rule(
                    "loss.targets",
                    "loss",
                    f"{loss['name']} accepts {', '.join(targets)} targets. {task['name']} produces {kind} targets. Check loss and task_losses.{task['name']}.",
                    fields=("loss", "types"),
                )


def compatible_layout(selection, readout, network):
    layout = readout["question_layout"]
    if selection.get("decoders") and layout != "joint":
        return False
    if selection.get("layout", layout) != layout:
        return False
    shared = selection.get("shared_prefix", False)
    if network and (
        shared
        or layout != "independent"
        or "readout.candidate_features" in readout["provides"]
    ):
        return False
    return not shared or "readout.packed" in readout["provides"]


def matching_sets(pool, selection):
    """A match must have a provider for every requirement in the same assembly."""

    def choices(group):
        wanted = selection.get(group)
        allowed = classifier_groups.get(group)
        return [
            row
            for row in pool[group]
            if (not wanted or row["name"] == wanted)
            and (not allowed or row["name"] in allowed)
        ]

    usable_tasks = {row["name"] for row in pool["types"]}
    tasks = (
        [selection["types"]]
        if "types" in selection
        else [[t["name"]] for t in pool["types"]]
    )
    extras = tuple(extra_rows(pool, selection))
    if None in extras:
        return
    from ..artifacts.formats import HEADS, READOUTS, FAMILIES, classifier_limit

    classifier = any(
        row["group"] == "exporters" and row.get("classifier") for row in extras
    )
    classifier_groups = (
        {"readouts": READOUTS, "heads": HEADS, "backbones": FAMILIES}
        if classifier
        else {}
    )
    if classifier and classifier_limit(selection):
        return
    if selection.get("decoders"):
        tasks = [names for names in tasks if names == ["sequence"]]
        if invalid_decoder_loss(extras):
            return
    network = any(
        row.get("scope") == "retrieval" or row["group"] in ("encoders", "transforms")
        for row in extras
    )
    task_sets = [
        (names, static_tasks(pool, names))
        for names in tasks
        if usable_tasks.issuperset(names)
        and not any(
            target_mismatches(
                [row for row in pool["types"] if row["name"] in names], extras
            )
        )
    ]
    for readout in choices("readouts"):
        layout = readout["question_layout"]
        shared = selection.get("shared_prefix", False)
        if not compatible_layout(selection, readout, network):
            continue
        candidate = "readout.candidate_features" in readout["provides"]
        scoring = "head.candidate_scores" if candidate else "head.question_scores"
        heads = [head for head in choices("heads") if scoring in head["provides"]]
        templates = [
            t
            for t in choices("templates")
            if t["question_layout"] == layout
            and (readout["name"] != "question-last" or t["uses_anchor"])
        ]
        modes = (
            ("causal", "bidirectional")
            if network
            else (("causal",) if candidate else layout_attention_modes(layout))
        )
        for backbone in choices("backbones"):
            allowed = backbone[
                "packed_attention_modes" if shared else "attention_modes"
            ]
            attention = [
                m for m in modes if m in allowed and selection.get("attention", m) == m
            ]
            if not attention:
                continue
            for head, template, (types, capabilities) in product(
                heads, templates, task_sets
            ):
                components = (
                    readout,
                    head,
                    template,
                    backbone,
                    *extras,
                    *(row for row in pool["types"] if row["name"] in types),
                )
                available = capabilities.union(
                    *(
                        c["provides"]
                        for c in (readout, head, template, backbone, *extras)
                    )
                )
                if not fits(components, available):
                    continue
                for labels in choices("labels"):
                    if not all(name in labels["counts"] for name in types):
                        continue
                    yield {
                        "readouts": readout["name"],
                        "heads": head["name"],
                        "templates": template["name"],
                        "labels": labels["name"],
                        "types": types,
                        "backbones": backbone["name"],
                        "layout": layout,
                        "attention": attention,
                    }


def collect_matches(pool, selection):
    def preference(match):
        # Favor the example recipe's defaults when multiple assemblies fit.
        return (
            match["backbones"] != "qwen3",
            match["heads"] != "linear",
            match["templates"] != match["layout"],
            match["labels"] != "standard",
        )

    choices: dict[str, set[str]] = {
        key: set() for key in (*GROUPS, "layout", "attention")
    }
    example = None
    for match in matching_sets(pool, selection):
        for key, names in match.items():
            choices[key].update(names if isinstance(names, list) else [names])
        if example is None or preference(match) < preference(example):
            example = match
    return {key: sorted(values) for key, values in choices.items()}, example


def media_example(selected, pool):
    parts = {
        r["group"]: r for r in selected if r["group"] in ("encoders", "transforms")
    }
    if not parts:
        return None
    modality = next(iter(parts.values())).get("modality")
    for group in ("encoders", "transforms"):
        if group not in parts:
            part = next((r for r in pool[group] if r.get("modality") == modality), None)
            if not part:
                return None
            parts[group] = part
    codec = parts["encoders"]
    return {
        "inputs": [
            {"id": "text", "source": "state.caption", "encoder": "main"},
            {
                "id": "picture",
                "source": f"state.{modality}",
                "encoder": codec["name"],
                "transform": parts["transforms"]["name"],
                "checkpoint": "./weights/"
                + (codec.get("checkpoint_family") or codec["name"]),
            },
        ],
        "nodes": [
            {"id": "left", "from": "text", "block": {"name": "project", "width": 64}},
            {
                "id": "right",
                "from": "picture",
                "block": {"name": "project", "width": 64},
            },
            {"id": "q", "from": "left", "block": "pool"},
            {"id": "d", "from": "right", "block": "pool"},
            {"id": "similarity", "from": ["q", "d"], "block": "cosine"},
        ],
        "output": "similarity",
    }


def recipe_example(match, shared, selected=(), pool=None):
    result = {
        "backbone": {"attention": match["attention"][0]},
        "question_layout": match["layout"],
        "types": match["types"],
        "template": match["templates"],
        "labels": match["labels"],
        "readout": match["readouts"],
        "head": match["heads"],
    }
    for row in selected:
        group = row["group"]
        name = row["name"]
        if row.get("source") not in (None, "project", "bundled", "core"):
            source_group = "tasks" if group == "types" else group
            result.setdefault("sources", {})[source_group + "/" + name] = row["source"]
        if group not in EXTRA_FIELDS or group in ("transforms", "encoders"):
            continue
        *parents, field = EXTRA_FIELDS[group].split(".")
        section = result
        for key in parents:
            section = section.setdefault(key, {})
        if group in MULTIPLE:
            section.setdefault(field, []).append(name)
        else:
            section[field] = name
    scopes = [
        row.get("scope", "question") for row in selected if row["group"] == "losses"
    ]
    if "retrieval" in scopes:
        result["network"] = {
            "inputs": [
                {"id": "query", "source": "state.query", "encoder": "main"},
                {"id": "document", "source": "state.document", "encoder": "main"},
            ],
            "nodes": [
                {"id": "q", "from": "query", "block": "pool"},
                {"id": "d", "from": "document", "block": "pool"},
                {"id": "similarity", "from": ["q", "d"], "block": "cosine"},
            ],
            "output": "similarity",
        }
        result["training"] = {"batch_size": 8}
    if pool and (graph := media_example(selected, pool)):
        result["network"] = graph
    if scopes and "question" not in scopes:
        result["loss"].insert(0, "nll")
    if isinstance(result.get("loss"), list) and len(result["loss"]) == 1:
        result["loss"] = result["loss"][0]
    if result.get("decoder"):
        result["decoder"] = {"name": result["decoder"], "tags": ["O", "ENT"]}
        processors = result.setdefault("data", {}).setdefault("processors", [])
        if "token-labels" not in processors:
            processors.append("token-labels")
    if shared:
        result["training"] = {"shared_prefix_training": True}
    return result


REQUIREMENTS = {
    "readout.question_features": "Use one vector per question.",
    "readout.candidate_features": "Use one vector per candidate.",
    "task.matching_only": "Select only the matching task and two independent network towers.",
    "task.score_only": "Select a single ordered scoring task.",
    "task.choice_only": "Select a single task supporting candidate scoring.",
    "task.ordered": "Include an ordered scoring task.",
    "backbone.attention.causal": "Use a backbone with causal attention.",
    "template.candidate_positions": "Mark each candidate with option.end.",
    "template.question_positions": "Use a template with question anchors.",
}


def slot_field(group):
    return "types" if group == "types" else BY_GROUP[group].field


def explain_conflicts(pool, selected, selection):
    # The union can prove that a requirement is missing, never that a set fits.
    available = set()
    for group, rows in pool.items():
        if group in EXTRA_FIELDS:
            for selected_row in selected:
                if selected_row["group"] == group:
                    available.update(selected_row.get("provides", ()))
            continue
        if group == "types" and group in selection:
            available.update(static_tasks(pool, selection[group]))
            continue
        for row in rows:
            if selection.get(group, row["name"]) == row["name"]:
                available.update(row["provides"])
        if not rows:
            yield Conflict(
                "component.missing",
                group,
                f"No usable {group} in this component directory.",
                fields=(slot_field(group),),
            )
    if any(row["group"] == "exporters" and row.get("classifier") for row in selected):
        from ..artifacts.formats import classifier_limit

        if reason := classifier_limit(selection):
            yield Conflict(
                "export.classifier",
                "export",
                reason,
                fields=("export.format", "backbone.path", "head", "readout"),
            )
    yield from component_conflicts(selected, selection, available)
    if selection.get("shared_prefix") and "readout.packed" not in available:
        yield Conflict(
            "readout.packed",
            "readout",
            "The selected readout does not support shared-prefix training.",
            fields=("readout", "training.shared_prefix_training"),
        )
    yield from target_mismatches(
        [r for r in selected if r["group"] == "types"], selected
    )
    yield from layout_conflicts(selected, selection)


def component_conflicts(selected, selection, available):
    chosen = {
        ("tasks" if r["group"] == "types" else r["group"]) + "/" + r["name"]
        for r in selected
    } | {cap for r in selected for cap in r.get("provides", ())}
    for row in selected:
        field = slot_field(row["group"])
        if row.get("group") == "labels" and "counts" in row:
            missing_types = [
                k for k in selection.get("types", ()) if k not in row["counts"]
            ]
            if missing_types:
                yield Conflict(
                    "labels.types",
                    "labels",
                    f"{row['name']} has no answer codes for {', '.join(missing_types)}.",
                    fields=("labels", "types"),
                )
        if (
            row.get("group") == "templates"
            and row.get("uses_anchor") is False
            and selection.get("readouts") == "question-last"
        ):
            yield Conflict(
                "template.anchor",
                "template",
                f"{row['name']} has no question.anchor for question-last.",
                fields=("template", "readout"),
            )
        if issue := row.get("error") or row.get("unresolved"):
            yield Conflict(
                "component.invalid", field, f"{row['name']}: {issue}", fields=(field,)
            )
            continue
        clashes = set(row.get("conflicts", [])) & chosen
        if clashes:
            yield Conflict(
                "component.conflict",
                field,
                f"{row['name']} conflicts with {', '.join(sorted(clashes))}.",
                fields=(field,),
            )
        for capability in sorted(set(row["requires"]) - available):
            hint = REQUIREMENTS.get(capability)
            provider = capability.partition(".")[0]
            related = {"task": "types", "backbone": "backbone.path"}.get(
                provider, provider
            )
            code = {
                ("head", "readout.question_features"): "head.candidate_scores",
                ("head", "readout.candidate_features"): "head.candidate_features",
                ("head", "task.score_only"): "head.score_only",
                ("readout", "task.choice_only"): "readout.candidate_task",
                (
                    "readout",
                    "template.candidate_positions",
                ): "readout.candidate_positions",
            }.get((field, capability), f"component.{field}.requirements")
            yield Conflict.rule(
                code,
                field,
                f"{row['name']} needs {capability}." + (f" {hint}" if hint else ""),
                fields=tuple(dict.fromkeys([field, related]))
                if provider in ("readout", "head", "task", "backbone", "template")
                else (field,),
                missing=(capability,),
            )


def invalid_decoder_loss(parts):
    return any(
        row.get("structured") and row["group"] == "decoders" for row in parts
    ) and any(row["group"] == "losses" and row["name"] != "nll" for row in parts)


def layout_conflicts(selected, selection):
    if selection.get("decoders"):
        if selection.get("types", ["sequence"]) != ["sequence"]:
            yield Conflict(
                "decoder.types",
                "decoder",
                "decoder needs types: [sequence]. Remove other tasks or remove decoder.",
                fields=("decoder", "types"),
            )
        if invalid_decoder_loss(selected):
            yield Conflict(
                "decoder.loss",
                "decoder",
                "Structured decoding optimizes sequence likelihood. Use loss: nll.",
                fields=("decoder", "loss"),
            )
    layouts = {r["question_layout"] for r in selected if "question_layout" in r}
    if "layout" in selection:
        layouts.add(selection["layout"])
    if selection.get("decoders") and "independent" in layouts:
        yield Conflict(
            "decoder.layout",
            "decoder",
            "decoder reads word positions. Use question_layout: joint, template: joint and readout: question-anchor.",
            fields=("decoder", "question_layout", "readout"),
        )
    if len(layouts) > 1:
        yield Conflict(
            "template.layout",
            "template",
            "Template and readout must use the same question layout.",
            fields=("template", "question_layout", "readout"),
        )
    if "joint" in layouts and selection.get("shared_prefix"):
        yield Conflict(
            "layout.joint",
            "template",
            "Joint prompts already group questions. Shared-prefix training requires independent prompts.",
            fields=("question_layout", "training.shared_prefix_training"),
        )
    mode = selection.get("attention")
    for layout in layouts:
        if mode and mode not in layout_attention_modes(layout):
            yield Conflict(
                "backbone.layout",
                "backbone",
                f"{layout} layout does not support {mode} attention.",
                fields=("question_layout", "backbone.attention"),
            )
    if mode and mode != "causal" and selection.get("readouts") == "candidate-last":
        yield Conflict(
            "readout.candidate_attention",
            "readout",
            f"candidate-last requires causal attention, but {mode} was selected.",
            fields=("readout", "backbone.attention"),
        )
    if mode and "backbones" in selection:
        backbone = next(row for row in selected if row["group"] == "backbones")
        supported = (
            "packed_attention_modes"
            if selection.get("shared_prefix")
            else "attention_modes"
        )
        if supported in backbone and mode not in backbone[supported]:
            yield Conflict(
                "backbone.attention",
                "backbone",
                f"{backbone['name']} supports {', '.join(backbone[supported])} with these settings.",
                fields=("backbone.path", "backbone.attention"),
            )


def component_pool(rows):
    pool: dict[str, list[dict]] = {group: [] for group in (*GROUPS, *EXTRA_FIELDS)}
    issues = []
    for row in rows:
        if "error" in row or "unresolved" in row:
            issues.append(row)
        elif row["group"] in pool:
            pool[row["group"]].append(row)
    return pool, issues


def selected_rows(rows, pool, selection):
    selected = []
    for group in pool:
        if group not in selection:
            continue
        for name in names_for(group, selection[group]):
            row = next(
                (r for r in rows if r["group"] == group and r["name"] == name), None
            )
            if row is None:
                raise ValueError(
                    f"Unknown {group}/{name}. Run puzuo components list --kind {group}"
                )
            selected.append(row)
    return selected


def discover(rows, selection, *, explain=()):
    pool, issues = component_pool(rows)
    selected = selected_rows(rows, pool, selection)
    compatible, match = collect_matches(pool, selection)
    conflicts = []
    if not match:
        conflicts = list(explain_conflicts(pool, selected, selection))
        if not conflicts:
            conflicts.append(
                Conflict(
                    "recipe.combination",
                    "recipe",
                    "No assembly satisfies all selected limits at once.",
                )
            )
    unavailable = {}
    for group in explain:
        if not match or group in selection:
            continue
        _, blocked = layer_options(rows, selection, group, compatible=compatible[group])
        if blocked:
            unavailable[group] = blocked
    return {
        "ok": match is not None,
        "scope": "static",
        "selection": selection,
        "components": selected,
        "conflicts": [item.message for item in conflicts],
        "diagnostics": [item.as_dict() for item in conflicts],
        "compatible": compatible,
        "unavailable": unavailable,
        "limitations": list(
            dict.fromkeys(
                note for row in selected for note in restrictions(row, selection)
            )
        ),
        "example": recipe_example(match, selection.get("shared_prefix"), selected, pool)
        if match
        else None,
        "example_backbone": match["backbones"] if match else None,
        "issues": issues,
    }


def layer_options(rows, selection, group, *, compatible=None):
    """Check one next step against all possible completions, without applying one."""
    pool, issues = component_pool(rows)
    names = (
        ATTENTION_MODES
        if group == "attention"
        else sorted(
            {
                r["name"]
                for r in (*pool[group], *issues)
                if r["group"] == group and r.get("name")
            }
        )
    )
    available = []
    blocked = {}
    for name in names:
        value = name
        if group in MULTIPLE:
            previous = names_for(group, selection[group]) if group in selection else []
            value = list(dict.fromkeys([*previous, name]))
        trial = {**selection, group: value}
        fits_trial = (
            name in compatible
            if compatible is not None
            else next(matching_sets(pool, trial), None)
        )
        if fits_trial:
            available.append(name)
            continue
        selected = selected_rows(rows, pool, trial)
        reasons = [issue.message for issue in explain_conflicts(pool, selected, trial)]
        if not reasons:
            # Indirect conflicts can arise even when every requirement has a
            # provider. Identify constraints whose removal restores a completion.
            for key in selection:
                if key == group:
                    continue
                relaxed = {k: v for k, v in trial.items() if k != key}
                if next(matching_sets(pool, relaxed), None):
                    reasons.append(
                        f"No complete combination with {key}={selection[key]}."
                    )
        blocked[name] = (
            " ".join(dict.fromkeys(reasons))
            or "No complete combination satisfies the selected constraints."
        )
    return available, blocked
