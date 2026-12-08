"""Describe resolved components and check how their capabilities fit together."""

import math
from typing import Mapping

from ..core.backbones import supports_flash_blocks, unsupported_attention
from ..core.contracts import Component, Conflict, DiagnosticError
from ..core.heads import head_config, scores_candidates
from ..core.readouts import reads_candidates, supports_packed

QUESTION_SCORING = (
    {"readout": "question-mean", "head": "linear"},
    "Pools the full prompt and uses a linear head.",
)
CANDIDATE_TEMPLATE = (
    {"template": "independent"},
    "Uses the built-in template that marks the end of each candidate.",
)


def head_capabilities(head):
    result = {"head.option_scores"}
    if scores_candidates(head):
        result.add("head.candidate_scores")
    if not getattr(head, "candidate_only", False):
        result.add("head.question_scores")
    return result


def readout_capabilities(readout):
    result = {
        "readout.candidate_features"
        if reads_candidates(readout)
        else "readout.question_features"
    }
    if callable(getattr(readout, "read_questions", None)):
        result.add("readout.question_anchors")
    if supports_packed(readout):
        result.add("readout.packed")
    return result


def describe_backbone(model_type, adapter, attention_modes, packed):
    provides = {"backbone.hidden_states", "backbone.output_embeddings"}
    provides.update(f"backbone.attention.{mode}" for mode in attention_modes)
    if packed:
        provides.add("backbone.packed")
    return Component.describe(
        "backbone",
        model_type,
        provides=provides,
        requires=("template.token_ids",),
        implementations=(adapter,),
    )


def task_capabilities(tasks):
    optional = {
        "task.noul": "noul" in tasks,
        "task.choice_only": tasks.keys() == {"choice"},
        "task.score_only": tasks.keys() == {"score"},
        "task.pointwise": any(task.pointwise for task in tasks.values()),
        "task.reorder": any(task.consistency for task in tasks.values()),
        "task.ordered": any(task.ordered for task in tasks.values()),
    }
    return {"task.options", "task.answer_rows"} | {
        key for key, enabled in optional.items() if enabled
    }


def describe_components(
    spec, renderer, profile, adapter, head, *, attention_modes, packed
):
    template = spec.get("components", {}).get("template", {})
    head_settings = head_config(spec)
    answer_init = (
        ("template.token_labels", "backbone.output_embeddings")
        if head_settings.get("initialization") == "token"
        else ()
    )
    candidate = renderer.candidate_scoring
    feature = "readout.candidate_features" if candidate else "readout.question_features"
    head_feature = (
        "readout.candidate_features"
        if getattr(head, "candidate_only", False)
        else feature
        if scores_candidates(head)
        else "readout.question_features"
    )
    provides = {
        "template": ["template.token_ids"],
        "readout": sorted(readout_capabilities(renderer.readout_impl)),
        "head": sorted(head_capabilities(head)),
    }
    optional = {
        "template": {
            "template.material_boundary": renderer.has_material,
            "template.question_positions": renderer.joint,
            "template.token_labels": renderer.token_labels,
            "template.candidate_positions": renderer.has_candidate_anchors,
            "template.token_offsets": renderer.tokenizer.is_fast,
        },
    }
    for kind, capabilities in provides.items():
        capabilities.extend(
            name for name, enabled in optional.get(kind, {}).items() if enabled
        )

    return {
        "backbone": describe_backbone(
            profile["model_type"], adapter, attention_modes, packed
        ),
        "task": Component.describe(
            "task",
            ", ".join(renderer.tasks),
            provides=task_capabilities(renderer.tasks),
            requires=("head.option_scores",),
            implementations=renderer.tasks.values(),
        ),
        "template": Component.describe(
            "template",
            template["type"],
            provides=provides["template"],
            requires=("task.options", "task.answer_rows"),
        ),
        "readout": Component.describe(
            "readout",
            renderer.readout,
            provides=provides["readout"],
            requires=(
                "backbone.hidden_states",
                "template.candidate_positions",
                "template.token_offsets",
                "task.choice_only",
            )
            if candidate
            else ("backbone.hidden_states", "template.question_positions")
            if renderer.joint
            else ("backbone.hidden_states",),
            implementations=(renderer.readout_impl,),
        ),
        "head": Component.describe(
            "head",
            head_settings["type"],
            provides=provides["head"],
            requires=(head_feature, *answer_init),
            implementations=(head,),
        ),
    }


def check_requirements(components, specific_conflicts):
    available = set().union(*(component.provides for component in components.values()))
    reported = {
        (conflict.component, capability)
        for conflict in specific_conflicts
        for capability in conflict.missing
    }
    for kind, component in components.items():
        if missing := sorted(
            capability
            for capability in component.requires - available
            if (kind, capability) not in reported
        ):
            yield Conflict.rule(
                f"component.{kind}.requirements",
                kind,
                f"{component.name} requires capabilities: {', '.join(missing)}",
                missing=missing,
            )


def candidate_template_conflict(message):
    return Conflict.rule(
        "readout.candidate_positions",
        "readout",
        message,
        missing=("template.candidate_positions",),
        alternatives=[CANDIDATE_TEMPLATE, QUESTION_SCORING],
    )


def check_scoring_head(candidate, head):
    if not candidate:
        if getattr(head, "candidate_only", False):
            yield Conflict.rule(
                "head.candidate_features",
                "head",
                "the selected head requires a candidate readout",
                missing=("readout.candidate_features",),
                alternatives=[
                    (
                        {"head": "linear"},
                        "Uses a linear head with the selected question readout.",
                    ),
                    (
                        {
                            "question_layout": "independent",
                            "readout": "candidate-last",
                            "types": ["choice"],
                            **CANDIDATE_TEMPLATE[0],
                            "backbone.attention": "causal",
                            "data.choice_strategy": "listwise",
                            "training.shared_prefix_training": False,
                        },
                        "Uses the selected head to score candidate ends in a choice-only recipe.",
                    ),
                ],
            )
        return
    if not scores_candidates(head):
        yield Conflict.rule(
            "head.candidate_scores",
            "head",
            "the selected head cannot score candidate features",
            missing=("readout.question_features",),
            alternatives=[
                (
                    {"head": "candidate-linear"},
                    "Uses a shared linear weight row to score each candidate.",
                ),
                QUESTION_SCORING,
            ],
        )


def check_scoring_layout(renderer, head):
    if "task.score_only" in getattr(head, "requires", ()) and renderer.tasks.keys() != {
        "score"
    }:
        yield Conflict.rule(
            "head.score_only",
            "head",
            "the selected head requires ordered score questions alone",
            missing=("task.score_only",),
            alternatives=[({"types": ["score"]}, "Uses ordered score questions.")],
        )
    elif validate_rows := getattr(head, "validate_rows", None):
        rows = {
            kind: [renderer.row_of[code] for code in codes]
            for kind, codes in renderer.view_labels.items()
        }
        try:
            validate_rows(rows)
        except ValueError as exc:
            yield Conflict("head.row_layout", "head", str(exc))
    yield from check_scoring_head(renderer.candidate_scoring, head)
    if not renderer.candidate_scoring:
        return
    if renderer.tasks.keys() != {"choice"}:
        yield Conflict.rule(
            "readout.candidate_task",
            "readout",
            "candidate scoring requires the choice task alone",
            missing=("task.choice_only",),
            alternatives=[
                (
                    {"types": ["choice"], "data.choice_strategy": "listwise"},
                    "Keeps only single-choice questions in the recipe.",
                ),
                QUESTION_SCORING,
            ],
        )
    if renderer.attention != "causal":
        yield Conflict.rule(
            "readout.candidate_attention",
            "readout",
            "candidate scoring requires causal attention",
            alternatives=[
                (
                    {"backbone.attention": "causal"},
                    "Uses left-to-right attention and requires preparing data again.",
                ),
                QUESTION_SCORING,
            ],
        )
    if not renderer.tokenizer.is_fast:
        yield Conflict.rule(
            "readout.candidate_tokenizer",
            "readout",
            "candidate scoring requires a fast tokenizer with token offsets",
            missing=("template.token_offsets",),
            alternatives=[QUESTION_SCORING],
        )
    if not renderer.has_candidate_anchors:
        yield candidate_template_conflict(
            "render options_text or mark each candidate with candidate_end(option.key)"
        )


def backbone_error(adapter, config, attention, sharing):
    try:
        adapter.validate(config, attention, sharing)
    except ValueError as exc:
        return str(exc) or f"backbone validation failed for {attention}"
    return None


def check_backbone(experiment, spec, config, profile, adapter, *, training_checks=True):
    conflicts = []
    attention = spec.get("attention", "causal")
    sharing = training_checks and experiment.training["shared_prefix_training"] is True
    validation = {
        mode: backbone_error(adapter, config, mode, False)
        for mode in profile["attention_modes"]
    }
    modes = [mode for mode, error in validation.items() if error is None]
    message = unsupported_attention(profile, attention)
    if message:
        path = "backbone.attention"
        alternatives = [
            (
                {path: mode},
                "Changes token visibility and requires preparing and training for that mode.",
            )
            for mode in modes
        ]
        conflicts.append(
            Conflict.rule(
                "backbone.attention",
                "backbone",
                message,
                missing=(f"backbone.attention.{attention}",),
                alternatives=alternatives,
            )
        )
    checked_mode = (modes or profile["attention_modes"])[0] if message else attention
    packed_error = backbone_error(adapter, config, checked_mode, True)
    if sharing and packed_error:
        conflicts.append(
            Conflict.rule(
                "backbone.packed",
                "backbone",
                packed_error,
                missing=("backbone.packed",),
                alternatives=[
                    (
                        {"training.shared_prefix_training": False},
                        "Trains on independent question sequences.",
                    )
                ],
            )
        )
    if not message and not sharing and validation[attention]:
        conflicts.append(
            Conflict.rule("backbone.invalid", "backbone", validation[attention])
        )
    if not message and sharing and not packed_error and attention not in modes:
        modes.append(attention)
    return modes, packed_error is None, tuple(conflicts)


def can_reorder_options(renderer, strategy):
    return any(
        task.consistency and (strategy != "pointwise" or not task.pointwise)
        for task in renderer.tasks.values()
    )


def resolve_data_options(experiment):
    options = dict(experiment.data)
    if options["seed"] is None:
        options["seed"] = experiment.training["seed"]
    options["group_material"] = experiment.training["shared_prefix_training"]
    return options


def check_choice_policy(task, strategy, section):
    if strategy != "listwise" and "task.pointwise" not in task.provides:
        yield Conflict.rule(
            "task.pointwise",
            "task",
            "pointwise choice needs an enabled task with pointwise support",
            missing=("task.pointwise",),
            alternatives=[
                (
                    {f"{section}.choice_strategy": "listwise"},
                    "Scores questions without candidate expansion.",
                )
            ],
        )


def check_training(components, experiment, renderer, options, profile):
    training = experiment.training
    yield from check_training_parameters(training)
    eval_steps = training["eval_steps"]
    if (
        type(eval_steps) is int
        and eval_steps > 0
        and experiment.data_files.get("validation") is None
    ):
        yield Conflict.rule(
            "training.validation_split",
            "training",
            "training.eval_steps requires data.validation",
            alternatives=[
                (
                    {"data.validation": "validation.jsonl"},
                    "Set this path to your validation JSONL.",
                ),
                (
                    {"training.eval_steps": None},
                    "Disable validation during training, or remove eval_steps.",
                ),
            ],
        )
    pair_fraction = options["choice_pair_fraction"]
    consistency = training["choice_consistency_weight"]
    consistency_enabled = (
        type(consistency) in (int, float) and 0 < consistency < math.inf
    )
    if consistency_enabled and not pair_fraction:
        yield Conflict.rule(
            "training.choice_pairs",
            "training",
            "training.choice_consistency_weight requires a positive data.choice_pair_fraction",
            alternatives=[
                (
                    {"data.choice_pair_fraction": 1.0},
                    "Prepares a reordered view for each eligible question.",
                ),
                (
                    {"training.choice_consistency_weight": 0},
                    "Disables the consistency loss.",
                ),
            ],
        )
    sharing = training["shared_prefix_training"]
    stop_sharing = (
        {"training.shared_prefix_training": False},
        "Trains on independent question sequences.",
    )
    if type(sharing) is not bool:
        yield Conflict.rule(
            "training.shared_prefix",
            "training",
            "training.shared_prefix_training must be boolean",
        )
    elif sharing:
        if "readout.packed" not in components["readout"].provides:
            alternatives: list[tuple[Mapping[str, object], str]] = [stop_sharing]
            last = {"readout": "question-last"}
            if renderer.candidate_scoring:
                last["head"] = "linear"
            alternatives.append(
                (
                    last,
                    "Uses the final token identified by score_anchor in the template.",
                )
            )
            yield Conflict.rule(
                "readout.packed",
                "readout",
                f"{renderer.readout!r} readout does not support shared-prefix training",
                missing=("readout.packed",),
                alternatives=alternatives,
            )
    backend = training["attention_backend"]
    flash_blocks = renderer.attention == "blocks" and supports_flash_blocks(
        profile["model_type"]
    )
    if (
        (sharing or renderer.attention != "causal")
        and backend != "sdpa"
        and not (flash_blocks and backend == "flash_attention_2")
    ):
        backends = "sdpa or flash_attention_2" if flash_blocks else "sdpa"
        yield Conflict.rule(
            "training.attention_backend",
            "training",
            f"this attention and sharing configuration requires attention_backend: {backends}",
            alternatives=[
                (
                    {"training.attention_backend": "sdpa"},
                    "Selects the SDPA training attention backend.",
                )
            ],
        )

    yield from check_training_choice(
        components["task"],
        experiment,
        renderer,
        options,
        pair_fraction or consistency_enabled,
    )


def check_training_choice(task, experiment, renderer, options, with_pairs):
    strategy = options["choice_strategy"]
    yield from check_choice_policy(task, strategy, "data")
    if strategy == "listwise":
        yield from check_choice_policy(
            task, experiment.deployment["choice_strategy"], "deployment"
        )
    if options["evaluation_pair_fraction"] and not can_reorder_options(
        renderer, experiment.deployment["choice_strategy"]
    ):
        yield Conflict(
            "data.evaluation_pair_fraction",
            "data",
            "evaluation pairs require a deployed question with reorder support",
        )
    if not can_reorder_options(renderer, strategy):
        if strategy == "pointwise":
            retain_listwise = []
            if "task.reorder" in task.provides:
                retain_listwise.append(
                    (
                        {"data.choice_strategy": "both"},
                        "Retains the original questions for reordering.",
                    )
                )
            if options["shuffle_choice"]:
                yield Conflict.rule(
                    "data.shuffle_choice",
                    "data",
                    "data.shuffle_choice requires original choice questions to be retained",
                    alternatives=[
                        *retain_listwise,
                        ({"data.shuffle_choice": False}, "Disables option shuffling."),
                    ],
                )
            if with_pairs:
                yield Conflict.rule(
                    "task.pointwise_pairs",
                    "task",
                    "choice consistency requires listwise or both for questions expanded by pointwise",
                    alternatives=[
                        *retain_listwise,
                        (
                            {
                                "data.choice_pair_fraction": 0,
                                "training.choice_consistency_weight": 0,
                            },
                            "Disables paired option views and their consistency loss.",
                        ),
                    ],
                )
        elif with_pairs or options["shuffle_choice"]:
            yield Conflict.rule(
                "task.reorder",
                "task",
                "choice shuffling and consistency need an enabled task with reorder support",
                missing=("task.reorder",),
                alternatives=[
                    (
                        {
                            "data.shuffle_choice": False,
                            "data.choice_pair_fraction": 0,
                            "training.choice_consistency_weight": 0,
                        },
                        "Disables option reordering.",
                    )
                ],
            )
    if (
        experiment.training["ordinal_loss_weight"]
        and "task.ordered" not in task.provides
    ):
        yield Conflict.rule(
            "task.ordered",
            "task",
            "ordinal loss needs an enabled ordered task",
            missing=("task.ordered",),
            alternatives=[
                (
                    {"training.ordinal_loss_weight": 0},
                    "Disables the ordinal training penalty.",
                )
            ],
        )


def check_training_parameters(training):
    nullable = ("max_steps", "save_steps", "eval_steps")
    positive = (
        "epochs",
        "batch_size",
        "gradient_accumulation",
        "lora_rank",
        "shared_prefix_max_tokens",
        "max_batch_tokens",
        "logging_steps",
        "eval_batch_size",
        "lora_alpha",
        "cosine_schedule_steps",
    )
    for key in (*nullable, *positive):
        if key not in training or (key in nullable and training[key] is None):
            continue
        if type(training[key]) is not int or training[key] < 1:
            allowance = " or null" if key in nullable else ""
            yield Conflict(
                f"training.{key}",
                "training",
                f"training.{key} must be a positive integer{allowance}",
            )
    limit = training["save_total_limit"]
    if type(limit) is not int or limit < 0:
        yield Conflict(
            "training.save_total_limit",
            "training",
            "training.save_total_limit must be a nonnegative integer",
        )
    if type(training["seed"]) is not int:
        yield Conflict("training.seed", "training", "training.seed must be an integer")
    for key in (
        "export_on_finish",
        "gradient_checkpointing",
        "bf16_autocast",
        "keep_all_examples",
        "fused_adamw",
    ):
        if type(training[key]) is not bool:
            yield Conflict(
                f"training.{key}", "training", f"training.{key} must be boolean"
            )
    for key in ("lora_dropout", "cosine_warmup_ratio"):
        if key in training:
            value = training[key]
            if type(value) not in (float, int) or not 0 <= value <= 1:
                yield Conflict(
                    f"training.{key}",
                    "training",
                    f"training.{key} must be between 0 and 1",
                )
    for key in (
        "ordinal_loss_weight",
        "choice_consistency_weight",
        "lora_lr",
        "backbone_lr",
        "head_lr",
        "weight_decay",
        "max_grad_norm",
    ):
        value = training[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            yield Conflict(
                f"training.{key}",
                "training",
                f"training.{key} must be a finite nonnegative number",
            )


def validate_training_views(config, has_pairs, has_ordered):
    if config["choice_consistency_weight"] and not has_pairs:
        raise DiagnosticError(
            Conflict.rule(
                "data.choice_pairs",
                "data",
                "data.train produced no reordered choice pairs for the consistency loss",
                alternatives=[
                    (
                        {"data.choice_pair_fraction": 1.0},
                        "Prepares a pair for every eligible multi-option question.",
                    ),
                    (
                        {"training.choice_consistency_weight": 0},
                        "Disables the consistency loss.",
                    ),
                ],
            )
        )
    if config["ordinal_loss_weight"] and not has_ordered:
        raise ValueError(
            "ordinal loss needs ordered questions in the prepared training data"
        )
