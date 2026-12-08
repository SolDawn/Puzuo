"""Backbone inputs and the shared token visibility rules."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..training.prefix import PackedInputs


def attention_mask(mask, prefixes, mode):
    if mode == "causal":
        return mask
    if mode == "bidirectional":
        return mask[:, None, None, :].expand(-1, 1, mask.shape[1], -1)
    positions = torch.arange(mask.shape[-1], device=mask.device)
    material = positions[None, :] < prefixes.to(mask.device)[:, None]
    # Material reads its own block. Each sequence contains just one independent question.
    question_keys = mask[:, None, :]
    if mode == "prefix":
        question_keys = question_keys & (positions[None, :] <= positions[:, None])
    allowed = torch.where(material[:, :, None], material[:, None, :], question_keys)
    return allowed[:, None, :, :]


@dataclass(frozen=True)
class BackboneBatch:
    ids: torch.Tensor
    mask: torch.Tensor
    lengths: torch.Tensor
    prefixes: torch.Tensor
    device: torch.device
    attention: str
    packed: PackedInputs | None = None

    @cached_property
    def padding_mask(self):
        if self.packed is not None:
            return (self.packed.branches != -2).to(self.device)
        return self.mask.to(self.device)

    @cached_property
    def forward_args(self):
        if self.packed is not None:
            return self.packed.forward_args(self.device, self.attention)
        return {
            "input_ids": self.ids.to(self.device),
            "attention_mask": attention_mask(
                self.padding_mask, self.prefixes, self.attention
            ),
        }
