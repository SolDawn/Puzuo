"""Train on one material prefix followed by isolated question branches."""

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import torch

from ..data.prepared import common_token_prefix


def common_prefix(rows, attention):
    first = rows[0]["input_ids"]
    if attention != "causal":
        prefix = rows[0]["prefix_length"]
        if any(
            row["prefix_length"] != prefix
            or row["input_ids"][:prefix] != first[:prefix]
            for row in rows
        ):
            raise ValueError(
                "questions in a shared material have different attention prefixes"
            )
        return prefix
    return common_token_prefix([row["input_ids"] for row in rows])


def pack_groups(rows, attention, max_tokens):
    materials = defaultdict(list)
    for index, row in enumerate(rows):
        materials[row["material_id"]].append((index, row))
    for group in materials.values():
        prefix = common_prefix([row for _, row in group], attention)
        current: list[tuple[int, Any]] = []
        tokens = prefix
        for index, row in group:
            tail = len(row["input_ids"]) - prefix
            if current and (prefix == 0 or tokens + tail > max_tokens):
                yield prefix, current, tokens
                current, tokens = [], prefix
            current.append((index, row))
            tokens += tail
        yield prefix, current, tokens


@dataclass
class PackedInputs:
    ids: torch.Tensor
    positions: torch.Tensor
    branches: torch.Tensor
    read_sequence: torch.Tensor
    read_position: torch.Tensor
    tokens: int
    segment_lengths: torch.Tensor
    prefix_segment: torch.Tensor
    question_segment: torch.Tensor

    def forward_args(self, device, attention):
        positions, branches = self.positions.to(device), self.branches.to(device)
        keys = branches[:, None, :]
        queries = branches[:, :, None]
        material_keys = keys == -1
        left = positions[:, None, :] <= positions[:, :, None]
        question_keys = (keys >= 0) & (keys == queries)
        if attention == "causal":
            allowed = (material_keys | question_keys) & left
        else:
            if attention == "prefix":
                question_keys = question_keys & left
            allowed = material_keys | question_keys
        # Give unused padded query rows a valid key. No valid token can read padding.
        allowed = torch.where(
            queries == -2, (keys != -2) & (positions[:, None, :] == 0), allowed
        )
        return {
            "input_ids": self.ids.to(device),
            "position_ids": positions,
            "attention_mask": allowed[:, None, :, :],
        }

    def mean(self, hidden, lengths):
        # Each packed stream contains a prefix, its question tails, and padding.
        sums = torch.segment_reduce(
            hidden.flatten(0, 1).float(),
            "sum",
            lengths=self.segment_lengths.to(hidden.device),
            unsafe=True,
        )
        return (
            sums[self.prefix_segment.to(hidden.device)]
            + sums[self.question_segment.to(hidden.device)]
        ) / lengths[:, None]

    def read(self, hidden, device):
        return hidden[self.read_sequence.to(device), self.read_position.to(device)]


def reduces_dense_work(streams, packed_width, questions, separate_width):
    slots = streams * packed_width
    return (
        slots < questions * separate_width
        and slots * packed_width <= questions * separate_width**2
    )


def pack_inputs(
    rows,
    pad_token_id,
    attention,
    max_tokens,
    *,
    separate_shape=None,
    dense_attention=True,
):
    groups = list(pack_groups(rows, attention, max_tokens))
    width = max(tokens for _, _, tokens in groups)
    if separate_shape is not None:
        if not any(prefix and len(group) > 1 for prefix, group, _ in groups):
            return None
        if dense_attention:
            # Dense masks scale with batch * width², projections with batch * width.
            if not reduces_dense_work(len(groups), width, *separate_shape):
                return None
    streams: list[torch.Tensor] = []
    positions: list[torch.Tensor] = []
    branches: list[torch.Tensor] = []
    read_sequence = torch.empty(len(rows), dtype=torch.long)
    read_position = torch.empty(len(rows), dtype=torch.long)
    segment_lengths: list[int] = []
    prefix_segment = torch.empty_like(read_sequence)
    question_segment = torch.empty_like(read_sequence)
    for prefix, group, tokens in groups:
        ids = group[0][1]["input_ids"][:prefix]
        position = list(range(prefix))
        branch = [-1] * prefix
        prefix_index = len(segment_lengths)
        segment_lengths.append(prefix)
        for branch_id, (index, row) in enumerate(group):
            tail = len(row["input_ids"]) - prefix
            ids.extend(row["input_ids"][prefix:])
            position.extend(range(prefix, len(row["input_ids"])))
            branch.extend([branch_id] * tail)
            read_sequence[index] = len(streams)
            read_position[index] = len(ids) - 1 if tail else prefix - 1
            prefix_segment[index] = prefix_index
            question_segment[index] = len(segment_lengths)
            segment_lengths.append(tail)
        segment_lengths.append(width - tokens)
        streams.append(torch.tensor(ids, dtype=torch.long))
        positions.append(torch.tensor(position, dtype=torch.long))
        branches.append(torch.tensor(branch, dtype=torch.long))
    pad = torch.nn.utils.rnn.pad_sequence
    padded_ids = pad(
        streams,
        batch_first=True,
        padding_value=0 if pad_token_id is None else pad_token_id,
    )
    return PackedInputs(
        padded_ids,
        pad(positions, batch_first=True),
        pad(branches, batch_first=True, padding_value=-2),
        read_sequence,
        read_position,
        sum(map(len, streams)),
        torch.tensor(segment_lengths),
        prefix_segment,
        question_segment,
    )
