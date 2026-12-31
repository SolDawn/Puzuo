"""Train on one material prefix followed by isolated question branches."""

from collections import defaultdict
from dataclasses import dataclass
from functools import partial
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


def visibility_mask(positions, branches, attention):
    if (
        positions.is_cuda
        and torch.version.cuda
        and positions.numel() * positions.size(1) >= 2**20
        and torch.cuda.get_device_capability(positions.device)[0] >= 8
    ):
        try:
            from .visibility import fused_mask
        except ImportError:
            pass
        else:
            return fused_mask(positions, branches, attention)
    keys = branches[:, None, :]
    queries = branches[:, :, None]
    material_keys = keys == -1
    # Keep only one persistent quadratic buffer. Blocks do not need a triangle.
    allowed = keys == queries
    if attention == "blocks":
        allowed.logical_or_(material_keys)
    else:
        if attention == "causal":
            allowed.logical_or_(material_keys)
        allowed.logical_and_(positions[:, None, :] <= positions[:, :, None])
        if attention == "prefix":
            allowed.logical_or_(material_keys)
    # Give unused padded query rows a valid key. No valid token can read padding.
    allowed = torch.where(
        queries == -2, (keys != -2) & (positions[:, None, :] == 0), allowed
    )
    return allowed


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
        allowed = visibility_mask(positions, branches, attention)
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


def dense_groups(groups, separate_shape, allow_split):
    """Try smaller branches when concatenation would increase dense attention work."""
    # Sampling can place two streams from one material in the same batch.
    # Recombining them can turn a useful plan into an unnecessarily long sequence.
    while True:
        width = max(length for _, _, length in groups)
        if reduces_dense_work(len(groups), width, *separate_shape):
            return groups
        if not allow_split:
            return None
        if any(length == width and len(g) == 1 for _, g, length in groups):
            return None  # Splitting cannot shorten an equally long single question.
        parts = []
        for prefix, group, length in groups:
            if length != width:
                parts.append((prefix, group, length))
                continue
            # Choose a cut near half the tail tokens; never reorder questions.
            left = prefix
            best = length + 1
            for i, (_, row) in enumerate(group[:-1], 1):
                left += len(row["input_ids"]) - prefix
                right = length + prefix - left
                if max(left, right) < best:
                    best, cut, sizes = max(left, right), i, (left, right)
            parts.extend(
                ((prefix, group[:cut], sizes[0]), (prefix, group[cut:], sizes[1]))
            )
        if len(parts) >= separate_shape[0]:
            return None
        groups = parts


def pack_inputs(
    rows, pad_token_id, attention, max_tokens, *, allow_split=True, **limits
):
    from ..core.catalog import plugin

    packer, options = plugin("packers", "shared-prefix")
    packed = packer.pack(
        partial(build_packed, allow_split=allow_split),
        rows,
        pad_token_id,
        attention,
        max_tokens,
        options,
        **limits,
    )
    if packed is not None and not isinstance(packed, PackedInputs):
        raise ValueError("packer.pack must return PackedInputs or None")
    return packed


def build_packed(
    rows,
    pad_token_id,
    attention,
    max_tokens,
    *,
    separate_shape=None,
    dense_attention=True,
    allow_split=True,
):
    groups = list(pack_groups(rows, attention, max_tokens))
    if separate_shape is not None:
        if not any(prefix and len(group) > 1 for prefix, group, _ in groups):
            return None
        if dense_attention:
            # Dense masks scale with batch * width², projections with batch * width.
            groups = dense_groups(groups, separate_shape, allow_split)
            if groups is None:
                return None
    width = max(tokens for _, _, tokens in groups)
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
