"""Describe resolved components and check how their capabilities fit together."""

import math

from ..core.backbones import supports_flash_blocks, unsupported_attention
from ..core.contracts import Component, Conflict, DiagnosticError
from ..core.heads import head_config, scores_candidates
from ..core.readouts import reads_candidates, supports_packed


def head_capabilities(head):
    return scoring_capabilities(
        scores_candidates(head), getattr(head, "candidate_only", False)
    )


def scoring_capabilities(candidate_scores, candidate_only):
    result = {"head.option_scores"}
    if candidate_scores:
        result.add("head.candidate_scores")
    if not candidate_only:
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


def readout_requirements(candidate, joint):
    needs = ["backbone.hidden_states"]
    if candidate:
        needs.extend(
            (
                "template.candidate_positions",
                "template.token_offsets",
                "task.choice_only",
            )
        )
    elif joint:
        needs.append("template.question_positions")
    return needs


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


def single_task(tasks, flag):
    from ..core.tasks import CORE_TASKS

    if len(tasks) != 1:
        return False
    kind, task = next(iter(tasks.items()))
    return getattr(task, flag, getattr(CORE_TASKS.get(kind), flag, False))


def task_capabilities(tasks):
    optional = {
        "task.noul": any(getattr(task, "binary", False) for task in tasks.values()),
        "task.matching_only": set(tasks) == {"matching"},
        "task.choice_only": single_task(tasks, "candidate_scoring"),
        "task.score_only": single_task(tasks, "ordered"),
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
            requires=readout_requirements(candidate, renderer.joint),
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
            keys = {"task": "types", "backbone": "backbone.path"}
            related = [kind, *(cap.split(".", 1)[0] for cap in missing)]
            fields = dict.fromkeys(keys.get(k, k) for k in related if k in components)
            yield Conflict.rule(
                f"component.{kind}.requirements",
                kind,
                f"{component.name} requires capabilities that no selected component provides: {', '.join(missing)}",
                missing=missing,
                fields=fields,
            )


def candidate_template_conflict(message):
    return Conflict.rule(
        "readout.candidate_positions",
        "readout",
        message,
        fields=("readout", "template"),
        missing=("template.candidate_positions",),
    )


def check_scoring_head(candidate, head, *, field="head"):
    if not candidate:
        if getattr(head, "candidate_only", False):
            yield Conflict.rule(
                "head.candidate_features",
                "head",
                "the selected head needs one feature vector per candidate [B, C, H], but the readout returns one per question [B, H]",
                fields=(field, "readout"),
                missing=("readout.candidate_features",),
            )
        return
    if not scores_candidates(head):
        yield Conflict.rule(
            "head.candidate_scores",
            "head",
            "the readout returns one vector per candidate [B, C, H], but the head expects one per question [B, H]",
            fields=(field, "readout"),
            missing=("readout.question_features",),
        )


def check_scoring_layout(renderer, head):
    if "task.score_only" in getattr(head, "requires", ()) and not single_task(
        renderer.tasks, "ordered"
    ):
        yield Conflict.rule(
            "head.score_only",
            "head",
            "the selected head requires ordered score questions alone",
            fields=("head", "types"),
            missing=("task.score_only",),
        )
    elif validate_rows := getattr(head, "validate_rows", None):
        rows = {
            kind: [renderer.row_of[code] for code in codes]
            for kind, codes in renderer.view_labels.items()
        }
        try:
            validate_rows(rows)
        except ValueError as exc:
            yield Conflict(
                "head.row_layout", "head", str(exc), fields=("head", "labels")
            )
    yield from check_scoring_head(renderer.candidate_scoring, head)
    if not renderer.candidate_scoring:
        return
    if not single_task(renderer.tasks, "candidate_scoring"):
        yield Conflict.rule(
            "readout.candidate_task",
            "readout",
            "candidate scoring requires a single task with candidate scoring support",
            fields=("readout", "types"),
            missing=("task.choice_only",),
        )
    if renderer.attention != "causal":
        yield Conflict.rule(
            "readout.candidate_attention",
            "readout",
            "candidate scoring requires causal attention",
            fields=("readout", "backbone.attention"),
        )
    if not renderer.tokenizer.is_fast:
        yield Conflict.rule(
            "readout.candidate_tokenizer",
            "readout",
            "candidate scoring requires a fast tokenizer with token offsets",
            fields=("readout", "backbone.path"),
            missing=("template.token_offsets",),
        )
    if not renderer.has_candidate_anchors:
        yield candidate_template_conflict(
            "render option.end after each candidate's text"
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
        conflicts.append(
            Conflict.rule(
                "backbone.attention",
                "backbone",
                message,
                fields=("backbone.attention", "backbone.path"),
                missing=(f"backbone.attention.{attention}",),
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
                fields=("backbone.attention", "training.shared_prefix_training"),
                missing=("backbone.packed",),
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
            fields=("types", f"{section}.choice_strategy"),
        )


def check_training(components, experiment, renderer, options, profile):
    training = experiment.training
    yield from check_training_parameters(training)
    if "best_model" in training and experiment.data_files.get("validation") is None:
        yield Conflict.rule(
            "training.validation_split",
            "training",
            "training.best_model and early_stopping require data.validation",
            fields=("training.best_model", "data.validation"),
        )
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
            fields=("training.eval_steps", "data.validation"),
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
            fields=("training.choice_consistency_weight", "data.choice_pair_fraction"),
        )
    sharing = training["shared_prefix_training"]
    if type(sharing) is not bool:
        yield Conflict.rule(
            "training.shared_prefix",
            "training",
            "training.shared_prefix_training must be boolean",
            fields=("training.shared_prefix_training",),
        )
    elif sharing:
        if "readout.packed" not in components["readout"].provides:
            yield Conflict.rule(
                "readout.packed",
                "readout",
                f"{renderer.readout!r} readout does not support shared-prefix training",
                fields=("readout", "training.shared_prefix_training"),
                missing=("readout.packed",),
            )
    backend = training["attention_backend"]
    yield from check_attention_path(training, profile, renderer.attention)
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
            fields=(
                "training.attention_backend",
                "backbone.attention",
                "training.shared_prefix_training",
            ),
        )

    yield from check_training_choice(
        components["task"],
        experiment,
        renderer,
        options,
        pair_fraction or consistency_enabled,
    )


def check_attention_path(training, profile, attention):
    from ..core.attention import (
        check_attention_path as validate_path,
        native_visibility,
    )
    from ..core.backbones import backbone_adapter

    try:
        validate_path(
            backbone_adapter(profile["model_type"]),
            attention,
            training["attention_backend"],
        )
        if training["shared_prefix_training"] and not native_visibility():
            raise ValueError(
                "Shared-prefix packing bypasses attention.mask. Disable training.shared_prefix_training or select attention: visibility."
            )
    except ValueError as exc:
        yield Conflict.rule(
            "attention.execution_path",
            "attention",
            str(exc),
            fields=(
                "attention",
                "training.shared_prefix_training",
                "training.attention_backend",
                "backbone.attention",
            ),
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
        yield Conflict.rule(
            "data.evaluation_pair_fraction",
            "data",
            "evaluation pairs require a deployed question with reorder support",
            fields=(
                "data.evaluation_pair_fraction",
                "deployment.choice_strategy",
                "types",
            ),
        )
    if not can_reorder_options(renderer, strategy):
        if strategy == "pointwise":
            if options["shuffle_choice"]:
                yield Conflict.rule(
                    "data.shuffle_choice",
                    "data",
                    "data.shuffle_choice requires original choice questions to be retained",
                    fields=("data.shuffle_choice", "data.choice_strategy"),
                )
            if with_pairs:
                yield Conflict.rule(
                    "task.pointwise_pairs",
                    "task",
                    "choice consistency requires listwise or both for questions expanded by pointwise",
                    fields=(
                        "data.choice_strategy",
                        "data.choice_pair_fraction",
                        "training.choice_consistency_weight",
                    ),
                )
        elif with_pairs or options["shuffle_choice"]:
            yield Conflict.rule(
                "task.reorder",
                "task",
                "choice shuffling and consistency need an enabled task with reorder support",
                fields=(
                    "types",
                    "data.shuffle_choice",
                    "data.choice_pair_fraction",
                    "training.choice_consistency_weight",
                ),
                missing=("task.reorder",),
            )
    if (
        experiment.training["ordinal_loss_weight"]
        and "task.ordered" not in task.provides
    ):
        yield Conflict.rule(
            "task.ordered",
            "task",
            "ordinal loss needs an enabled ordered task",
            fields=("types", "training.ordinal_loss_weight"),
            missing=("task.ordered",),
        )


def check_training_parameters(training):
    def invalid(key, rule):
        field = f"training.{key}"
        return Conflict(field, "training", f"{field} must be {rule}", fields=(field,))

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
            yield invalid(key, f"a positive integer{allowance}")
    limit = training["save_total_limit"]
    if type(limit) is not int or limit < 0:
        yield invalid("save_total_limit", "a nonnegative integer")
    if type(training["seed"]) is not int:
        yield invalid("seed", "an integer")
    for key in (
        "export_on_finish",
        "gradient_checkpointing",
        "bf16_autocast",
        "keep_all_examples",
        "fused_adamw",
    ):
        if type(training[key]) is not bool:
            yield invalid(key, "boolean")
    for key in ("lora_dropout", "cosine_warmup_ratio"):
        if key in training:
            value = training[key]
            if type(value) not in (float, int) or not 0 <= value <= 1:
                yield invalid(key, "between 0 and 1")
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
            yield invalid(key, "a finite nonnegative number")


def validate_training_views(config, has_pairs, has_ordered):
    if config["choice_consistency_weight"] and not has_pairs:
        raise DiagnosticError(
            Conflict.rule(
                "data.choice_pairs",
                "data",
                "data.train produced no reordered choice pairs for the consistency loss",
                fields=(
                    "data.train",
                    "data.choice_pair_fraction",
                    "training.choice_consistency_weight",
                ),
            )
        )
    if config["ordinal_loss_weight"] and not has_ordered:
        raise ValueError(
            "ordinal loss needs ordered questions in the prepared training data"
        )
