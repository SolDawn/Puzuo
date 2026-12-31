"""Training batches and alternate views of a multiple-choice question."""

from dataclasses import dataclass, field

import torch

from ..core.tasks import task_names, CategoricalTask, resolve_tasks
from .prefix import PackedInputs, pack_inputs


class DecisionBatch(tuple):
    """Keep task order alongside the existing eight tensors, also across worker processes."""

    kinds: tuple[str, ...]
    sequence_lengths: tuple[int, ...] = ()
    stream_lengths: torch.Tensor | None = None
    media: list[dict] | None = None


def collate(rows, pad_token_id, head_rows=None):
    cached = "feature" in rows[0]
    sequences = rows
    anchors = None
    word_counts = []
    if "joint_chunk" in rows[0]:
        sequences, indices, anchors = [], {}, []
        for row in rows:
            key = (row["origin"]["line"], row["joint_chunk"])
            if key not in indices:
                indices[key] = len(sequences)
                sequences.append(row)
                word_counts.append(0)
            word_counts[indices[key]] += 1
            if not cached:
                anchors.append((indices[key], row["question_position"]))
    if cached:
        lengths = torch.tensor(
            [row["input_length"] for row in sequences], dtype=torch.long
        )
        ids = mask = prefixes = None
    else:
        lengths = torch.tensor(
            [len(row["input_ids"]) for row in sequences], dtype=torch.long
        )
        width = int(lengths.max())
        # Some decoder tokenizers have no pad token. Padding is excluded by mask.
        ids = torch.full(
            (len(sequences), width),
            0 if pad_token_id is None else pad_token_id,
            dtype=torch.long,
        )
        for index, row in enumerate(sequences):
            ids[index, : lengths[index]] = torch.tensor(
                row["input_ids"], dtype=torch.long
            )
        mask = torch.arange(width)[None, :] < lengths[:, None]
        prefixes = torch.tensor(
            [row.get("prefix_length", 0) for row in sequences], dtype=torch.long
        )
    options = torch.tensor([row["num_options"] for row in rows], dtype=torch.long)
    option_width = (
        max(map(len, head_rows.values()))
        if head_rows is not None
        else int(options.max())
    )
    numeric = any(type(row["target"]) is float for row in rows)
    targets = torch.zeros(
        (len(rows), option_width), dtype=torch.float32 if numeric else torch.bool
    )
    positions = (
        torch.zeros((len(rows), int(options.max())), dtype=torch.long)
        if "candidate_positions" in rows[0]
        else None
    )
    candidate = positions is not None or (cached and rows[0]["feature"].ndim == 2)
    answer_rows = (
        torch.zeros_like(targets, dtype=torch.long)
        if head_rows is not None and not candidate
        else None
    )
    for index, row in enumerate(rows):
        label = row["target"]
        if type(label) is float:
            targets[index, 0] = label
        elif label != []:
            targets[index, label] = True
        count = row["num_options"]
        if positions is not None:
            positions[index, :count] = torch.tensor(
                row["candidate_positions"], dtype=torch.long
            )
        elif answer_rows is not None:
            answer_rows[index, :count] = torch.tensor(
                head_rows[row["type"]][:count], dtype=torch.long
            )
    if anchors:
        positions = torch.tensor(anchors, dtype=torch.long)
    batch = DecisionBatch(
        (ids, mask, lengths, options, targets, answer_rows, prefixes, positions)
    )
    batch.sequence_lengths = tuple(word_counts)
    if "media" in sequences[0]:
        batch.media = [row["media"] for row in sequences]
    if "stream_lengths" in sequences[0]:
        batch.stream_lengths = torch.tensor(
            [row["stream_lengths"] for row in sequences], dtype=torch.long
        )
    batch.kinds = tuple(row.get("type") for row in rows)
    return batch


def paired_row(row):
    pair = row["choice_pair"]
    mapping, target = pair["original_to_paired"], row["target"]
    target = (
        [mapping[j] for j in target] if isinstance(target, list) else mapping[target]
    )
    return {**row, **pair, "target": target}


def choice_pairs(rows, option_width):
    indices, views, order = [], [], []
    for i, row in enumerate(rows):
        pair = row.get("choice_pair")
        if pair is None:
            continue
        mapping = pair["original_to_paired"]
        indices.append(i)
        views.append(paired_row(row))
        order.append(mapping + [0] * (option_width - len(mapping)))
    return (
        torch.tensor(indices, dtype=torch.long),
        views,
        torch.tensor(order, dtype=torch.long),
    )


@dataclass
class TrainingBatch:
    main: tuple
    scores: torch.Tensor
    original_tasks: torch.Tensor
    paired: tuple | None = None
    paired_indices: torch.Tensor | None = None
    paired_order: torch.Tensor | None = None
    packed: PackedInputs | None = None
    packed_paired: PackedInputs | None = None
    task_indices: dict = field(default_factory=dict)

    features: torch.Tensor | None = None
    paired_features: torch.Tensor | None = None
    weights: torch.Tensor | None = None
    teacher_logits: torch.Tensor | None = None
    teacher_hidden: torch.Tensor | None = None
    classes: tuple = ()
    origins: tuple = ()
    observe: bool = False
    observed: torch.Tensor | None = None

    @property
    def question_count(self):
        return len(self.main[3])

    def token_counts(self):
        original = int(self.main[2].sum())
        actual = original if self.packed is None else self.packed.tokens
        if self.paired is not None:
            paired = int(self.paired[2].sum())
            original += paired
            actual += (
                paired if self.packed_paired is None else self.packed_paired.tokens
            )
        return original, 0 if self.features is not None else actual


def collate_features(items):
    if "feature" not in items[0]:
        return None
    values = [row["feature"] for row in items]
    if values[0].ndim == 2:
        # Each row stores its real candidates followed by the feature for a padded position.
        columns = torch.arange(max(value.shape[0] - 1 for value in values))
        return torch.stack(
            [value[columns.clamp_max(value.shape[0] - 1)] for value in values]
        )
    return torch.stack(values)


def collate_training(
    rows,
    pad_token_id,
    head_rows,
    *,
    with_ordinal=False,
    with_pairs=False,
    attention="causal",
    shared_prefix_limit=None,
    allow_prefix_split=True,
    tasks=None,
    attention_backend="sdpa",
):
    def packed_input(items, original):
        if shared_prefix_limit is None or len(items) < 2 or "feature" in items[0]:
            return None
        if len({row["material_id"] for row in items}) == len(items):
            return None
        return pack_inputs(
            items,
            pad_token_id,
            attention,
            shared_prefix_limit,
            allow_split=allow_prefix_split,
            separate_shape=original[0].shape,
            dense_attention=attention_backend == "sdpa",
        )

    main = collate(rows, pad_token_id, head_rows)
    if tasks is None:
        tasks = resolve_tasks({row["type"] for row in rows})
    scores = torch.tensor(
        [
            i
            for i, row in enumerate(rows)
            if with_ordinal and tasks[row["type"]].ordered
        ],
        dtype=torch.long,
    )
    task_index = {kind: index for index, kind in enumerate(task_names())}
    original = torch.tensor(
        [task_index[row.get("original_type", row["type"])] for row in rows],
        dtype=torch.long,
    )
    batch = TrainingBatch(main, scores, original, features=collate_features(rows))
    batch.classes = tuple(
        (row["type"], row["option_keys"][row["target"]])
        if type(row.get("target")) is int and "option_keys" in row
        else None
        for row in rows
    )
    if any("teacher_logits" in row for row in rows):
        batch.teacher_logits = torch.zeros_like(main[4], dtype=torch.float32)
        for i, row in enumerate(rows):
            if "teacher_logits" not in row:
                raise ValueError(
                    "offline teacher_logits must be provided for every question"
                )
            batch.teacher_logits[i, : row["num_options"]] = torch.tensor(
                row["teacher_logits"]
            )
        if all("teacher_hidden" in row for row in rows):
            batch.teacher_hidden = torch.tensor(
                [row["teacher_hidden"] for row in rows], dtype=torch.float32
            )
    if any("weight" in row for row in rows):
        batch.weights = torch.tensor(
            [row.get("weight", 1.0) for row in rows], dtype=torch.float32
        )
    for index, row in enumerate(rows):
        if (
            getattr(tasks[row["type"]].loss, "__func__", None)
            is not CategoricalTask.loss
        ):
            batch.task_indices.setdefault(row["type"], []).append(index)
    batch.origins = tuple(row.get("origin", {}) for row in rows)
    batch.packed = packed_input(rows, main)
    if with_pairs:
        indices, views, order = choice_pairs(rows, main[4].shape[-1])
        if views:
            batch.paired_features = collate_features(views)
            batch.paired = collate(views, pad_token_id, head_rows)
            batch.paired_indices, batch.paired_order = indices, order
            batch.packed_paired = packed_input(views, batch.paired)
    return batch
