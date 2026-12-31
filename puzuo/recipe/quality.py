"""Inspect processed examples without saving user text in diagnostic reports."""

from collections import Counter, defaultdict
import hashlib
import json

from ..core.tasks import encode_target, question_options, resolve_task
from ..data.records import question_context, record_context, validate_record
from ..data.sources import processed_records


def fingerprint(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(data.encode()).digest()


def examples(path, reader, template):
    """Use the same task contracts as training, including custom target encoders."""
    tasks = template.tasks if template else None
    spec = template.spec if template else {}
    limits = template.limits if template else None
    for line, record in processed_records(path, reader):
        with record_context(path, line):
            validate_record(record, tasks=tasks, spec=spec, limits=limits)
            for key, question in record["questions"].items():
                with question_context(key):
                    kind = question["type"]
                    task = tasks[kind] if tasks else resolve_task(kind)
                    keys, _ = question_options(
                        task, kind, question.get("criteria"), spec
                    )
                    target = record["targets"][key]
                    encoded = encode_target(task, keys, target)
                    if getattr(task, "output_kind", None) == "scalar":
                        answer = encoded or 0.0
                        labels = []
                    else:
                        # Compare option keys, not indices, across reordered criteria.
                        indices = encoded if isinstance(encoded, list) else [encoded]
                        answer = sorted(keys[i] for i in indices)
                        labels = target if isinstance(target, list) else [target]
                    digest = fingerprint([record["state"], question])
                    yield line, kind, digest, fingerprint(answer), labels


def quality(files, readers, *, template=None):
    seen: dict[str, dict[bytes, tuple[int, bytes]]] = {}
    duplicates = Counter()
    overlap = Counter()
    conflicts = []
    labels: dict[str, Counter] = defaultdict(Counter)
    for split, path in files.items():
        if not path:
            continue
        current: dict[bytes, tuple[int, bytes]] = {}
        for line, kind, digest, answer, values in examples(
            path, readers.get(split), template
        ):
            if split == "train" and values:
                labels[kind].update(map(str, values))
            if digest in current:
                duplicates[split] += 1
                matches = [(split, current[digest])]
            else:
                current[digest] = (line, answer)
                matches = [
                    (name, rows[digest])
                    for name, rows in seen.items()
                    if digest in rows
                ]
                for name, _ in matches:
                    overlap[f"{name}/{split}"] += 1
            for previous, (number, expected) in matches:
                if expected != answer and len(conflicts) < 20:
                    conflicts.append(
                        {
                            "task": kind,
                            "first": [previous, number],
                            "second": [split, line],
                        }
                    )
        seen[split] = current
    advice = []
    if overlap:
        advice.append(
            f"Identical questions across splits: {dict(overlap)}. Split by source before measuring quality."
        )
    if conflicts:
        advice.append(
            f"Conflicting targets on identical inputs. Inspect {conflicts[0]}."
        )
    if duplicates:
        advice.append(
            f"Repeated inputs: {dict(duplicates)}. Check sampling weights and duplicates."
        )
    for kind, counts in labels.items():
        if len(counts) > 1 and max(counts.values()) >= 10 * min(counts.values()):
            advice.append(
                f"{kind}: label frequency ratio >= 10. Review minority recall and consider focal loss for categorical labels."
            )
    return {
        "duplicate_questions": dict(duplicates),
        "cross_split_questions": dict(overlap),
        "conflicts": conflicts,
        "label_counts": {k: dict(v.most_common(256)) for k, v in labels.items()},
        "suggestions": advice,
    }
