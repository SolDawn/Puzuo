"""Decision types, answer routing and extensible scoring behavior."""

import math

from ..formats import MODEL_QUESTION_SCHEMA as MODEL_QUESTION_SCHEMA
from . import catalog


def normalized_probabilities(scores):
    total = math.fsum(scores)
    if not math.isfinite(total) or total <= 0:
        raise ValueError("the model returned an invalid probability distribution")
    return [value / total for value in scores]


class CategoricalTask:
    """One score per option, with one or more acceptable target indices."""

    min_options = 1
    max_options = None
    accepts_multiple_targets = True
    ordered = False
    pointwise = False
    consistency = False
    report_by_options = False
    calibratable = True

    def reorder(self, question, keys):
        criteria = question.get("criteria")
        if not isinstance(criteria, dict) or criteria.keys() != set(keys):
            raise ValueError(
                "implement task.reorder for criteria that do not map option IDs to descriptions"
            )
        return {**question, "criteria": {key: criteria[key] for key in keys}}

    def options(self, criteria, spec):
        if not isinstance(criteria, dict) or not criteria:
            raise ValueError("invalid criteria: expected a nonempty option mapping")
        return list(criteria), list(criteria.values())

    def target(self, keys, value):
        values = (
            value
            if isinstance(value, list) and self.accepts_multiple_targets
            else [value]
        )
        if not values or any(
            not isinstance(key, str) or key not in keys for key in values
        ):
            raise ValueError(
                f"invalid target {value!r}; expected one or more option keys"
            )
        rows = sorted({keys.index(key) for key in values})
        return rows[0] if len(rows) == 1 else rows

    def probabilities(self, logits, counts):
        from ..training.losses import mask_inactive

        return mask_inactive(logits, counts).softmax(dim=-1)

    def loss(self, logits, counts, targets):
        from ..training.losses import decision_nll

        return decision_nll(logits, counts, targets)

    def _nll(self, logits, counts, targets, prob=None):
        from ..training.losses import decision_nll

        if (
            getattr(self.probabilities, "__func__", None)
            is CategoricalTask.probabilities
        ):
            return decision_nll(logits, counts, targets)

        import torch

        if prob is None:
            prob = self.probabilities(logits, counts)
        if prob.shape != logits.shape:
            raise ValueError("task probabilities must match the logits shape")
        inactive = (
            torch.arange(logits.shape[-1], device=logits.device)[None, :]
            >= counts[:, None]
        )
        prob = prob.masked_fill(inactive, 0)
        mass = prob.sum(-1)
        tolerance = max(1e-5, 2 * torch.finfo(prob.dtype).eps)
        if (
            not torch.isfinite(prob).all()
            or (prob < 0).any()
            or not torch.allclose(mass, torch.ones_like(mass), atol=tolerance, rtol=0)
        ):
            raise ValueError(
                "categorical NLL requires normalized probabilities over the active options"
            )
        accepted = prob.masked_fill(~targets, 0).sum(-1)
        return -accepted.clamp(min=torch.finfo(prob.dtype).tiny, max=1).log()

    def calibration_loss(self, logits, counts, targets):
        return self._nll(logits, counts, targets)

    def metrics(self, logits, counts, targets):
        prob = self.probabilities(logits, counts)
        accepted_prob = prob.masked_fill(~targets, 0).sum(dim=-1)
        wrong = prob.masked_fill(targets, 0)
        return {
            "count": len(targets),
            "accuracy": targets.gather(1, prob.argmax(dim=-1, keepdim=True))
            .float()
            .mean()
            .item(),
            "nll": self._nll(logits, counts, targets, prob).mean().item(),
            "brier": ((1 - accepted_prob).square() + wrong.square().sum(dim=-1))
            .mean()
            .item(),
        }

    def decode(self, keys, descriptions, scores):
        scores = normalized_probabilities(scores)
        probabilities = dict(zip(keys, scores))
        winner = max(probabilities, key=probabilities.__getitem__)
        uniform = 1 / len(scores)
        confidence = (
            1.0
            if len(scores) == 1
            else (probabilities[winner] - uniform) / (1 - uniform)
        )
        return {
            "choice": winner,
            "probabilities": probabilities,
            "confidence": confidence,
        }


class NoulTask(CategoricalTask):
    min_options = max_options = 2
    accepts_multiple_targets = False

    def options(self, criteria, spec):
        if (
            not isinstance(criteria, dict)
            or criteria.keys() != {"false", "true"}
            or any(value is None for value in criteria.values())
        ):
            raise ValueError(
                "noul criteria must provide both false and true option descriptions"
            )
        keys = ["false", "true"]
        return keys, [criteria[key] for key in keys]

    def target(self, keys, value):
        if type(value) is not bool:
            raise ValueError(f"invalid noul target {value!r}; expected a boolean")
        return keys.index("true" if value else "false")

    def decode(self, keys, descriptions, scores):
        return {"noul": normalized_probabilities(scores)[keys.index("true")]}


class ChoiceTask(CategoricalTask):
    pointwise = True
    consistency = True
    report_by_options = True


class ScoreTask(CategoricalTask):
    min_options = 2
    accepts_multiple_targets = False
    ordered = True

    def options(self, criteria, spec):
        if not isinstance(criteria, list):
            raise ValueError("invalid criteria: expected a list of levels")
        return [str(index) for index in range(len(criteria))], criteria

    def target(self, keys, value):
        if type(value) is not int or not 0 <= value < len(keys):
            raise ValueError(f"invalid score target {value!r}; expected a level index")
        return value

    def metrics(self, logits, counts, targets):
        import torch

        result = super().metrics(logits, counts, targets)
        prob = self.probabilities(logits, counts)
        expected = prob @ torch.arange(
            prob.shape[-1], dtype=prob.dtype, device=prob.device
        )
        result["expected_level_mae"] = (
            (expected - targets.long().argmax(dim=-1)).abs().mean().item()
        )
        return result

    def decode(self, keys, descriptions, scores):
        scores = normalized_probabilities(scores)
        center = (len(scores) - 1) / 2
        uniform_distance = sum(abs(i - center) for i in range(len(scores))) / len(
            scores
        )
        mode = max(range(len(scores)), key=scores.__getitem__)
        distance = sum(abs(i - mode) * score for i, score in enumerate(scores))
        return {
            "score": sum(i * score for i, score in enumerate(scores)),
            "legend": dict(zip(keys, descriptions)),
            "probabilities": dict(zip(keys, scores)),
            "confidence": max(0.0, 1 - distance / uniform_distance),
        }


CORE_TASKS = {"noul": NoulTask(), "choice": ChoiceTask(), "score": ScoreTask()}


def resolve_task(kind):
    if not isinstance(kind, str) or kind not in CORE_TASKS:
        raise ValueError(
            f"unsupported question type {kind!r}; choose from {', '.join(CORE_TASKS)}"
        )
    return CORE_TASKS[kind]


def resolve_tasks(kinds):
    return {kind: resolve_task(kind) for kind in kinds}


def option_count_is_valid(task, count):
    return (
        type(count) is int
        and count >= task.min_options
        and (task.max_options is None or count <= task.max_options)
    )


def validate_choice_strategy(strategy, tasks):
    if strategy != "listwise" and not any(task.pointwise for task in tasks.values()):
        raise ValueError(
            "pointwise choice needs an enabled task with pointwise support"
        )


def active_labels(types, labels):
    if (
        not isinstance(types, list)
        or not types
        or any(not isinstance(kind, str) or kind not in CORE_TASKS for kind in types)
        or len(set(types)) != len(types)
    ):
        raise ValueError(
            f"types must list one or more distinct question types from {', '.join(CORE_TASKS)}"
        )
    if not isinstance(labels, dict) or labels.keys() - CORE_TASKS.keys():
        raise ValueError("expected explicit answer label lists")
    active = {}
    for kind in types:
        if kind not in labels:
            raise ValueError(
                f"answer-code table is missing {kind!r}, which is enabled by the recipe"
            )
        codes = labels[kind]
        validate_answer_codes(kind, codes)
        if not option_count_is_valid(resolve_task(kind), len(codes)):
            raise ValueError(f"{kind}: invalid answer-code count {len(codes)}")
        active[kind] = codes
    return active


def validate_answer_codes(kind, codes):
    if (
        not isinstance(codes, list)
        or any(not isinstance(code, str) or not code for code in codes)
        or len(set(codes)) != len(codes)
    ):
        raise ValueError(f"{kind}: expected distinct nonempty answer codes")


def read_task_labels(path, *, content=None):
    try:
        document = catalog.json_component(path, content=content)
        if document.keys() - {"name", "labels"}:
            raise ValueError("expected a JSON object with name and labels fields")
        catalog.declared_data_name(document, path)
        labels = document.get("labels")
        if not isinstance(labels, dict) or not labels:
            raise ValueError("labels must map task names to answer code lists")
        for kind, codes in labels.items():
            if kind not in CORE_TASKS or not codes:
                raise ValueError(
                    f"{kind!r}: expected a supported question type with at least one answer code"
                )
            validate_answer_codes(kind, codes)
    except ValueError as exc:
        raise ValueError(f"{path}: invalid answer labels: {exc}") from exc
    return labels


def resolve_task_layout(spec):
    labels = active_labels(spec["types"], spec.get("labels"))
    tasks = resolve_tasks(labels)
    return labels, tasks, {kind: len(codes) for kind, codes in labels.items()}


def question_options(task, kind, criteria, spec, limit=None):
    keys, descriptions = task.options(criteria, spec)
    count = len(keys)
    if (
        not option_count_is_valid(task, count)
        or (limit is not None and count > limit)
        or any(not isinstance(key, str) for key in keys)
        or len(set(keys)) != count
        or len(descriptions) != count
    ):
        raise ValueError(f"{kind}: invalid option keys or count")
    return keys, descriptions


def encode_target(task, keys, value):
    encoded = task.target(keys, value)
    indices = encoded if isinstance(encoded, list) else [encoded]
    if (
        not indices
        or (
            (not task.accepts_multiple_targets or task.ordered)
            and isinstance(encoded, list)
        )
        or any(
            type(index) is not int or not 0 <= index < len(keys) for index in indices
        )
        or len(set(indices)) != len(indices)
    ):
        raise ValueError("task returned invalid target indices")
    return encoded


def validate_questions(questions, *, strict=False, limits=None, spec=None, tasks=None):
    if not isinstance(questions, dict) or not questions:
        raise ValueError("a request must contain at least one named question")
    for key, question in questions.items():
        if not isinstance(key, str) or not isinstance(question, dict):
            raise ValueError("questions must map string IDs to question objects")
        kind = question.get("type")
        if not isinstance(kind, str) or kind not in (
            limits if limits is not None else CORE_TASKS
        ):
            enabled = limits if limits is not None else CORE_TASKS
            raise ValueError(
                f"question {key!r} has an unsupported type {kind!r}; enabled types: {', '.join(enabled)}"
            )
        if strict and (extra := question.keys() - {"type", "instructions", "criteria"}):
            raise ValueError(
                f"question {key!r}: unexpected fields: {', '.join(sorted(extra))}"
            )
        try:
            task = resolve_task(kind) if tasks is None else tasks[kind]
            _, descriptions = question_options(
                task,
                kind,
                question.get("criteria"),
                spec or {},
                None if limits is None else limits[kind],
            )
        except ValueError as exc:
            raise ValueError(f"question {key!r}: {exc}") from exc
        entries = [question.get("instructions"), *descriptions]
        if any(
            entry is not None and not isinstance(entry, (str, dict, list))
            for entry in entries
        ):
            raise ValueError(
                f"question {key!r}: instructions and option descriptions must be text, object, array or null"
            )
