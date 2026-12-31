"""Validate the raw decision JSONL record shared by preparation and inspection."""

from contextlib import contextmanager
from dataclasses import replace
import json

from ..recipe.compatibility import candidate_template_conflict
from ..core.contracts import Conflict, DiagnosticError
from ..core.tasks import validate_questions
from ..core.templates import CandidatePositionError

DATA_ERRORS = (ValueError, TypeError, KeyError, AttributeError)


def unique_json_object(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f"duplicate JSON key {key!r}")
        fields[key] = value
    return fields


def load_record_json(text):
    return json.loads(text, object_pairs_hook=unique_json_object)


@contextmanager
def question_context(question_id):
    try:
        yield
    except CandidatePositionError as exc:
        raise DiagnosticError(
            candidate_template_conflict(f"question {question_id!r}: {exc}")
        ) from exc
    except DiagnosticError as exc:
        raise DiagnosticError(
            replace(
                exc.conflict,
                message=f"question {question_id!r}: {exc.conflict.message}",
            )
        ) from exc
    except DATA_ERRORS as exc:
        raise DiagnosticError(
            Conflict("sample.invalid", "template", f"question {question_id!r}: {exc}")
        ) from exc


@contextmanager
def record_context(source, line):
    location = f"{source}:{line}" if line is not None else str(source)
    try:
        yield
    except DiagnosticError as exc:
        raise DiagnosticError(
            replace(exc.conflict, message=f"{location}: {exc.conflict.message}")
        ) from exc
    except DATA_ERRORS as exc:
        raise DiagnosticError(
            Conflict("sample.invalid", "data", f"{location}: {exc}")
        ) from exc


def jsonl_lines(source):
    with source.open(encoding="utf-8") as stream:
        for line, text in enumerate(stream, 1):
            if text.strip():
                yield line, text


def validate_record(raw, *, tasks=None, spec=None, limits=None):
    required = {"state", "questions", "targets"}
    if not isinstance(raw, dict):
        raise ValueError("each line must be a JSON object")
    if missing := required - raw.keys():
        raise ValueError(f"missing training fields: {', '.join(sorted(missing))}")
    if (
        extra := raw.keys()
        - required
        - {"stage", "weight", "difficulty", "teacher_logits", "teacher_hidden"}
    ):
        raise ValueError(f"unexpected training fields: {', '.join(sorted(extra))}")
    if (stage := raw.get("stage")) is not None and not isinstance(stage, str):
        raise ValueError("stage must be a string or null")
    import math

    for key in ("weight", "difficulty"):
        if key in raw:
            value = raw[key]
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value < 0
                or value > 3.4e38
                or (key == "weight" and value == 0)
            ):
                raise ValueError(
                    f"{key} must be finite and {'positive' if key == 'weight' else 'nonnegative'}"
                )
    questions, targets = raw["questions"], raw["targets"]
    validate_questions(questions, strict=True, limits=limits, spec=spec, tasks=tasks)
    if not isinstance(targets, dict) or targets.keys() != questions.keys():
        raise ValueError("targets must contain exactly the same IDs as questions")
