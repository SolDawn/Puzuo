"""Validate and tokenize datasets using the configured template and tokenizer."""

import hashlib
from itertools import groupby, islice
import json
import os
import random
from pathlib import Path
from tempfile import NamedTemporaryFile

from ..recipe.configuration import file_sha256
from ..core.heads import head_config
from ..core.pointwise import training_question_views
from ..core.tasks import encode_target, question_options, resolve_task
from .prepared import PREPARED_FORMAT, common_token_prefix, tokenizer_fingerprints
from .sources import source_digest
from .records import (
    load_record_json,
    question_context,
    record_context,
    validate_record,
)


def target_row(kind, keys, value):
    return encode_target(resolve_task(kind), keys, value)


def training_questions(
    request, targets, strategy, *, max_choices=None, tasks=None, spec=None, limits=None
):
    views, choices = training_question_views(
        request,
        strategy,
        max_options=max_choices,
        tasks=tasks,
        spec=spec,
        limits=limits,
    )
    answers = dict(targets)
    origins = {}
    for qid, options in choices.items():
        kind = request["questions"][qid]["type"]
        task = resolve_task(kind) if tasks is None else tasks[kind]
        indices = encode_target(task, list(options), targets[qid])
        accepted = set(indices) if isinstance(indices, list) else {indices}
        for index, (key, wire_key) in enumerate(options.items()):
            answers[wire_key] = index in accepted
            origins[wire_key] = (qid, key)
    for qid, question in views.items():
        yield qid, question, answers[qid], origins.get(qid, (qid, None))


def parse_row(
    raw,
    template,
    rng,
    pair_rng=None,
    pair_fraction=0.0,
    choice_strategy="listwise",
    *,
    line_number,
    on_prompt=None,
):
    tasks = template.tasks
    validate_record(raw, tasks=tasks, spec=template.spec, limits=template.limits)
    questions, targets, stage = raw["questions"], raw["targets"], raw.get("stage")
    state = raw["state"]
    if template.joint:
        if choice_strategy != "listwise" or pair_fraction:
            raise ValueError(
                "joint layout requires listwise choices without pair augmentation"
            )
        if rng is not None:
            questions = dict(questions)
            for qid, question in questions.items():
                task = tasks[question["type"]]
                if task.consistency:
                    keys, _ = question_options(
                        task, question["type"], question["criteria"], template.spec
                    )
                    rng.shuffle(keys)
                    questions[qid] = task.reorder(question, keys)
        for chunk, prompts in enumerate(template.render_request(state, questions)):
            for qid, prompt in prompts.items():
                if on_prompt is not None:
                    on_prompt(qid, prompt, chunk=chunk)
                yield {
                    "type": prompt.kind,
                    "num_options": len(prompt.keys),
                    "option_keys": prompt.keys,
                    "input_ids": prompt.input_ids,
                    "joint_chunk": chunk,
                    "question_position": prompt.question_position,
                    "origin": {
                        "line": line_number,
                        "question_id": qid,
                        "candidate_id": None,
                    },
                    "target": encode_target(
                        tasks[prompt.kind], prompt.keys, targets[qid]
                    ),
                    **({"stage": stage} if stage is not None else {}),
                }
        return
    views = training_questions(
        {"state": state, "questions": questions},
        targets,
        choice_strategy,
        limits=template.limits,
        spec=template.spec,
        tasks=tasks,
    )
    for qid, question, answer, (original, candidate) in views:
        kind = question["type"]
        task = template.view_tasks[kind]
        with question_context(qid):
            if rng is not None and task.consistency:
                keys, _ = question_options(
                    task,
                    kind,
                    question.get("criteria"),
                    template.spec,
                    template.limits[kind],
                )
                shuffled = list(keys)
                rng.shuffle(shuffled)
                question = task.reorder(question, shuffled)
                prompt = render_reordered(
                    template, state, qid, question, kind, shuffled
                )
            else:
                prompt = template.render(state, qid, question)
            target = encode_target(task, prompt.keys, answer)
        if on_prompt is not None:
            on_prompt(qid, prompt)
        prepared = {
            "input_ids": prompt.input_ids,
            **(
                {
                    **({"media": prompt.media} if prompt.media else {}),
                    "stream_lengths": prompt.stream_lengths,
                }
                if prompt.stream_lengths
                else {}
            ),
            "type": prompt.kind,
            "num_options": len(prompt.rows),
            "target": target,
            "origin": {
                "line": line_number,
                "question_id": original,
                "candidate_id": candidate,
            },
            "option_keys": prompt.keys,
            **(
                {"original_type": questions[original]["type"]}
                if candidate is not None
                else {}
            ),
            **({"prefix_length": prompt.prefix_length} if prompt.prefix_length else {}),
            **(
                {"candidate_positions": prompt.candidate_positions}
                if prompt.candidate_positions is not None
                else {}
            ),
            **({"stage": stage} if stage is not None else {}),
        }
        if (
            task.consistency
            and len(prompt.keys) > 1
            and pair_rng is not None
            and pair_rng.random() < pair_fraction
        ):
            reordered = list(prompt.keys)
            pair_rng.shuffle(reordered)
            if reordered == prompt.keys:
                reordered = reordered[1:] + reordered[:1]
            with question_context(qid):
                paired = task.reorder(question, reordered)
                pair = render_reordered(template, state, qid, paired, kind, reordered)
            positions = {key: index for index, key in enumerate(pair.keys)}
            prepared["choice_pair"] = {
                "input_ids": pair.input_ids,
                **(
                    {
                        **({"media": pair.media} if pair.media else {}),
                        "stream_lengths": pair.stream_lengths,
                    }
                    if pair.stream_lengths
                    else {}
                ),
                "original_to_paired": [positions[key] for key in prompt.keys],
                **({"prefix_length": pair.prefix_length} if pair.prefix_length else {}),
                **(
                    {"candidate_positions": pair.candidate_positions}
                    if pair.candidate_positions is not None
                    else {}
                ),
            }
        yield prepared


def render_reordered(template, state, qid, question, kind, keys):
    prompt = template.render(state, qid, question)
    if prompt.kind != kind or list(prompt.keys) != keys:
        raise ValueError(
            "task.reorder must preserve the question type and requested option order"
        )
    return prompt


def save_spec(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as temporary:
        temporary.write(content)
        temporary.flush()
        try:
            os.link(temporary.name, path)
        except FileExistsError:
            if path.read_bytes() != content:
                raise ValueError(f"{path} already contains a different template")


def compact_rows(rows):
    views = [
        view
        for row in rows
        for view in (row, row.get("choice_pair"))
        if view is not None
    ]
    if "joint_chunk" in rows[0]:
        yield {"shared_input_ids": rows[0]["input_ids"]}
        for row in rows:
            row.pop("input_ids")
            row["input_tail"] = []
            yield row
        return
    cut = common_token_prefix([view["input_ids"] for view in views])
    if cut:
        yield {"shared_input_ids": views[0]["input_ids"][:cut]}
        for view in views:
            view["input_tail"] = view.pop("input_ids")[cut:]
    yield from rows


def supervision(record, rows):
    import math

    for name in ("teacher_logits", "teacher_hidden"):
        if name not in record:
            continue
        values = record[name]
        if not isinstance(values, dict) or values.keys() != record["questions"].keys():
            raise ValueError(f"{name} must map every question ID to a vector")
        for row in rows:
            origin = row["origin"]
            if origin["candidate_id"] is not None:
                raise ValueError("offline teacher signals require listwise data")
            vector = values[origin["question_id"]]
            if (
                name == "teacher_logits"
                and isinstance(vector, dict)
                and set(vector) == set(row["option_keys"])
            ):
                vector = [vector[key] for key in row["option_keys"]]
            if (
                not isinstance(vector, list)
                or not vector
                or any(
                    type(v) not in (float, int) or not math.isfinite(v) for v in vector
                )
            ):
                raise ValueError(f"{name} requires a nonempty finite numeric vector")
            if name == "teacher_logits" and len(vector) != row["num_options"]:
                raise ValueError("teacher_logits must score every active option")
            row[name] = vector


def training_records(
    source, template, options, *, limit=None, on_prompt=None, line_number=None
):
    """Use identical seeded views for training and for previewing the start of a split."""
    rng = random.Random(options["seed"]) if options["shuffle_choice"] else None
    pair_rng = (
        random.Random(options["seed"]) if options["choice_pair_fraction"] else None
    )
    from ..core.catalog import plugins

    processors = [(impl, {}, options) for _, impl, options in plugins("processors")]
    from .sources import source_rows

    lines = source_rows(source, options.get("reader"))

    def inputs():
        for number, line in islice(lines, limit):
            if line_number is not None and number > line_number:
                break
            selected = line_number is None or number == line_number
            if not selected and rng is None and pair_rng is None and not processors:
                continue
            with record_context(source, number):
                record = load_record_json(line) if isinstance(line, str) else line
                for processor, state, params in processors:
                    record = processor.process(record, state, params)
                    if record is None:
                        break
            if record is not None or not processors:
                yield number, record, selected

    def render(item):
        number, record, selected = item
        with record_context(source, number):
            rows = list(
                parse_row(
                    record,
                    template,
                    rng,
                    pair_rng,
                    options["choice_pair_fraction"],
                    options["choice_strategy"],
                    line_number=number,
                    on_prompt=on_prompt if selected else None,
                )
            )
            if not selected:
                return None
            supervision(record, rows)
            if rng is not None and any(
                isinstance(v, list) for v in record.get("teacher_logits", {}).values()
            ):
                raise ValueError(
                    "use option-keyed teacher_logits with data.shuffle_choice"
                )
            for row in rows:
                for key in ("weight", "difficulty"):
                    if key in record:
                        row[key] = record[key]
            return number, rows

    # Keep stateful processors ordered. Shared random streams and preview callbacks
    # need serial rendering to preserve the existing seeded views and observations.
    workers = (
        options.get("preprocess_workers", 0)
        if rng is None and pair_rng is None and on_prompt is None
        else 0
    )
    try:
        yield from filter(None, ordered_render(inputs(), render, workers))
    finally:
        lines.close()


def ordered_render(items, render, workers):
    if workers < 2:
        yield from map(render, items)
        return
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import copy_context
    from collections import deque

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        for item in items:
            pending.append(pool.submit(copy_context().run, render, item))
            if len(pending) >= 2 * workers:
                yield pending.popleft().result()
        for future in pending:
            yield future.result()


def prepare_file(
    source_path,
    output,
    output_spec,
    template,
    spec_bytes,
    header,
    options,
    *,
    source_sha256=None,
):
    preparation = {
        **options,
        "source_sha256": source_sha256
        or source_digest(source_path, options.get("reader")),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output.parent, delete=False
    ) as out:
        tmp = Path(out.name)
        try:
            out.write(json.dumps({**header, "preparation": preparation}) + "\n")
            for line_number, rows in training_records(source_path, template, options):
                with record_context(source_path, line_number):
                    if options["group_material"]:
                        for row in rows:
                            row["material_id"] = line_number
                    for _, chunk in groupby(
                        rows, key=lambda row: row.get("joint_chunk")
                    ):
                        for row in compact_rows(list(chunk)):
                            out.write(json.dumps(row) + "\n")
                count += len(rows)
            if not count:
                raise ValueError(f"{source_path}: no labeled questions")
            out.flush()
            if (
                source_sha256
                and source_digest(source_path, options.get("reader")) != source_sha256
            ):
                raise ValueError(f"{source_path} changed while preparing data")
            save_spec(output_spec, spec_bytes)
            tmp.replace(output)
        finally:
            tmp.unlink(missing_ok=True)
    return count


def prepared_header(plan, base, spec_bytes):
    template = plan.template
    initial = (
        template.row_ids.copy()
        if head_config(plan.spec).get("initialization") == "token"
        else []
    )
    return {
        "format": PREPARED_FORMAT,
        "spec_sha256": hashlib.sha256(spec_bytes).hexdigest(),
        "tokenizer_files_sha256": tokenizer_fingerprints(base),
        "base_config_sha256": file_sha256(base / "config.json"),
        **({"question_layout": "joint"} if template.joint else {}),
        "label_ids": template.row_ids,
        "init_label_ids": initial,
        "attention": template.attention,
        "head_rows": plan.head_rows,
        "readout": template.readout,
        **(
            {"readout_options": plan.spec["readout_options"]}
            if "readout_options" in plan.spec
            else {}
        ),
    }
