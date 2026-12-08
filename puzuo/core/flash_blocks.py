"""FlashAttention for isolated sequences or shared material and question branches."""

from dataclasses import dataclass
from itertools import accumulate

import torch

from .backbones import FLASH_BLOCKS_BACKEND


@dataclass(frozen=True)
class FlashBlocksLayout:
    gather_kv: torch.Tensor | None
    cu_queries: torch.Tensor
    cu_keys: torch.Tensor
    max_queries: int
    max_keys: int
    causal: bool = False


def flash_blocks_attention(
    module,
    query,
    key,
    value,
    attention_mask,
    *,
    puzuo_blocks,
    scaling,
    dropout=0.0,
    **kwargs,
):
    from flash_attn import flash_attn_varlen_func

    layout = puzuo_blocks
    # FP32 master weights in RMSNorm and rotary embeddings can promote Q/K after the BF16 projections.
    dtype = (
        value.dtype
        if value.dtype in (torch.float16, torch.bfloat16)
        else torch.bfloat16
    )
    q = query[0].transpose(0, 1).to(dtype).contiguous()
    # Gather projected material K/V for each question and sum their gradients back into the shared stream.
    k = key[0].transpose(0, 1).to(dtype)
    v = value[0].transpose(0, 1).to(dtype)
    if layout.gather_kv is not None:
        k = k.index_select(0, layout.gather_kv)
        v = v.index_select(0, layout.gather_kv)
    result = flash_attn_varlen_func(
        q,
        k,
        v,
        layout.cu_queries,
        layout.cu_keys,
        layout.max_queries,
        layout.max_keys,
        dropout_p=dropout,
        softmax_scale=scaling,
        causal=layout.causal,
    )
    return result.to(value.dtype).unsqueeze(0), None


def require_flash_blocks(device):
    if torch.device(device).type != "cuda" or not torch.cuda.is_available():
        raise ValueError("Qwen2 FlashAttention blocks requires a CUDA device")
    try:
        from flash_attn import flash_attn_varlen_func
    except (ImportError, OSError) as exc:
        raise ValueError(
            "Qwen2 FlashAttention blocks requires flash-attn built for the installed PyTorch and CUDA"
        ) from exc
    if not callable(flash_attn_varlen_func):
        raise ValueError("flash-attn must provide flash_attn_varlen_func")


def register_flash_blocks(device):
    from transformers import AttentionInterface

    require_flash_blocks(device)
    AttentionInterface.register(FLASH_BLOCKS_BACKEND, flash_blocks_attention)


def flash_blocks_inputs(ids, lengths, prefixes, device, packed, *, mode="blocks"):
    causal = mode == "causal"
    if mode == "bidirectional" and packed is not None:
        raise ValueError("bidirectional attention requires intact input chunks")
    if packed is None:
        lengths, prefixes = lengths.tolist(), prefixes.tolist()
        segments = (
            [
                (prefix, [length - prefix])
                for length, prefix in zip(lengths, prefixes, strict=True)
            ]
            if mode == "blocks"
            else [(0, [length]) for length in lengths]
        )
        positions = (
            torch.arange(ids.shape[1], device=ids.device).expand_as(ids).contiguous()
        )
    else:
        ids, positions = packed.ids, packed.positions
        segments = []
        for branches in packed.branches:
            kinds, sizes = torch.unique_consecutive(branches, return_counts=True)
            segments.append((int(sizes[kinds == -1].sum()), sizes[kinds >= 0].tolist()))

    live_indices, gather_kv, q_sizes, kv_sizes = [], [], [], []
    for sequence, (prefix, tails) in enumerate(segments):
        if mode == "blocks" and (prefix <= 0 or not tails or min(tails) <= 0):
            raise ValueError(
                "FlashAttention blocks requires a material prefix and nonempty question branches"
            )
        offset = len(live_indices)
        if causal and len(tails) <= 1:
            tails = [prefix + sum(tails)]
            prefix = 0
        prefix_indices = range(offset, offset + prefix)
        gather_kv.extend(prefix_indices)
        if prefix:
            q_sizes.append(prefix)
            kv_sizes.append(prefix)
        end = offset + prefix
        for length in tails:
            gather_kv.extend(prefix_indices)
            gather_kv.extend(range(end, end + length))
            q_sizes.append(length)
            kv_sizes.append(prefix + length)
            end += length
        start = sequence * ids.shape[1]
        live_indices.extend(range(start, start + end - offset))

    flat = torch.tensor(live_indices, device=device)
    layout = FlashBlocksLayout(
        torch.tensor(gather_kv, device=device)
        if len(gather_kv) != len(live_indices)
        else None,
        torch.tensor([0, *accumulate(q_sizes)], dtype=torch.int32, device=device),
        torch.tensor([0, *accumulate(kv_sizes)], dtype=torch.int32, device=device),
        max(q_sizes),
        max(kv_sizes),
        causal,
    )
    # Whole-sequence modes pass None. Transformers skips mask construction for the custom backend.
    # FlashAttention isolates sequences via the cumulative lengths and applies layout.causal.
    # Blocks mode passes a per-layer mask mapping so Qwen2 skips its standard causal-mask builder.
    inputs = {
        "input_ids": ids.to(device).flatten().index_select(0, flat).unsqueeze(0),
        "position_ids": positions.to(device)
        .flatten()
        .index_select(0, flat)
        .unsqueeze(0),
        "attention_mask": {"full_attention": None} if mode == "blocks" else None,
        "puzuo_blocks": layout,
    }
    return inputs, flat, ids.shape


def unpack_flash_blocks(hidden, flat, shape):
    width = hidden.size(-1)
    output = hidden.new_zeros((shape.numel(), width)).index_copy_(0, flat, hidden[0])
    return output.view(*shape, width)
