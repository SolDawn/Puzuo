"""Expand and aggregate pointwise choice questions."""

import json
import math
from .tasks import BINARY_VIEW, CategoricalTask


def describe(value):
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def expand_pointwise(request, *, max_options=None, tasks=None, spec=None, limits=None):
    """Expand opted-in questions and retain the original keys for aggregation."""
    from .tasks import question_options, resolve_task

    questions = request["questions"]
    expanded, choices = {}, {}
    for qid, question in questions.items():
        kind = question["type"]
        task = resolve_task(kind) if tasks is None else tasks[kind]
        if not task.pointwise:
            expanded[qid] = question
            continue
        limit = max_options if limits is None else limits[kind]
        keys, descriptions = question_options(
            task, kind, question.get("criteria"), spec or {}, limit
        )
        choice_map = choices[qid] = {}
        for index, (key, description) in enumerate(zip(keys, descriptions)):
            wire_key = f"{qid}__candidate_{index}"
            while wire_key in questions or wire_key in expanded:
                wire_key += "_"
            choice_map[key] = wire_key
            expanded[wire_key] = {
                "type": BINARY_VIEW,
                "instructions": question.get("instructions"),
                "_candidate": {
                    "key": key,
                    "description": key if description is None else description,
                },
                "criteria": {"false": "false", "true": "true"},
            }
    return {**request, "questions": expanded}, choices


def training_question_views(request, strategy, **options):
    questions = request["questions"]
    if strategy == "listwise":
        return questions, {}
    expanded, choices = expand_pointwise(request, **options)
    views = {
        qid: question
        for qid, question in questions.items()
        if strategy == "both" or qid not in choices
    }
    for candidates in choices.values():
        for wire_key in candidates.values():
            views[wire_key] = expanded["questions"][wire_key]
    return views, choices


def deployment_views(request, strategy, template):
    from .tasks import validate_choice_strategy, validate_questions

    if not isinstance(request, dict):
        raise ValueError("a request must be a JSON object")
    if request.get("images"):
        raise ValueError("Puzuo reads text only")
    if strategy not in ("listwise", "pointwise"):
        raise ValueError("choice_strategy must be listwise or pointwise")
    validate_questions(
        request.get("questions"),
        limits=template.limits,
        spec=template.spec,
        tasks=template.tasks,
    )
    if any("_candidate" in question for question in request["questions"].values()):
        raise ValueError("_candidate is reserved for generated pointwise views")
    if strategy == "pointwise":
        validate_choice_strategy(strategy, template.tasks)
        if BINARY_VIEW not in template.view_tasks:
            raise ValueError(
                "this single-option head has no binary rows; configure pointwise scoring before training"
            )
        return expand_pointwise(
            request, tasks=template.tasks, spec=template.spec, limits=template.limits
        )
    return request, {}


def candidate_logit(probability):
    if not 0 <= probability <= 1:
        raise ValueError("expected a noul probability between 0 and 1")
    probability = min(1.0 - 1e-6, max(1e-6, probability))
    return math.log(probability) - math.log1p(-probability)


def restore_choices(
    response, question_order, choices, *, tasks=None, spec=None, temperatures=None
):
    from .tasks import resolve_task

    answers = response["answers"]
    restored = {}
    for qid, question in question_order.items():
        if qid not in choices:
            restored[qid] = answers[qid]
            continue
        kind = question["type"]
        task = resolve_task(kind) if tasks is None else tasks[kind]
        keys, descriptions = task.options(question.get("criteria"), spec or {})
        values = [
            candidate_logit(answers[choices[qid][key]][BINARY_VIEW]) for key in keys
        ]
        temp = (temperatures or {}).get(kind, 1.0)
        if (
            tasks is None
            and getattr(task.probabilities, "__func__", None)
            is CategoricalTask.probabilities
        ):
            peak = max(values)
            weights = [math.exp((v - peak) / temp) for v in values]
            total = math.fsum(weights)
            scores = [v / total for v in weights]
        else:
            import torch

            logits = torch.tensor([values]) / temp
            scores = task.probabilities(logits, torch.tensor([len(keys)]))[0].tolist()
        restored[qid] = {**task.decode(keys, descriptions, scores), "type": kind}
    return {**response, "answers": restored}
