"""Backbone inputs and the shared token visibility rules."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..training.prefix import PackedInputs


def native_visibility():
    from .catalog import uses_builtin

    return uses_builtin("attentions", "visibility")


def check_attention_path(adapter, mode, backend):
    if native_visibility():
        return
    if mode not in getattr(adapter, "mask_modes", adapter.attention_modes):
        raise ValueError(
            f"{mode} uses native backbone kernels that bypass attention.mask. Select attention: visibility or another backbone mode."
        )
    if backend not in ("sdpa", "eager"):
        raise ValueError(
            f"{backend} cannot guarantee custom attention masks. Select sdpa or attention: visibility."
        )


def attention_mask(mask, prefixes, mode):
    from .catalog import plugin

    attention, options = plugin("attentions", "visibility")
    return attention.mask(mask, prefixes, mode, options)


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
            if not native_visibility():
                raise ValueError(
                    "custom attention masks require unpacked input; disable training.shared_prefix_training"
                )
            return self.packed.forward_args(self.device, self.attention)
        return {
            "input_ids": self.ids.to(self.device),
            "attention_mask": attention_mask(
                self.padding_mask, self.prefixes, self.attention
            ),
        }
