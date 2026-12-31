"""Optional fused CUDA mask for packed SDPA. No quadratic scratch tensors."""

import torch
import triton
import triton.language as tl


@triton.jit
def _visibility(P, B, Output, length, MODE: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * TILE + tl.arange(0, TILE)
    keys = row // length * length + cols
    valid = cols < length
    branch = tl.load(B + row)
    which = tl.load(B + keys, mask=valid, other=-2)
    pos = tl.load(P + keys, mask=valid, other=0)
    same = which == branch
    if MODE == 0:
        allowed = ((which == -1) | same) & (pos <= tl.load(P + row))
    elif MODE == 1:
        allowed = (which == -1) | (same & (pos <= tl.load(P + row)))
    else:
        allowed = (which == -1) | same
    allowed = tl.where(branch == -2, (which != -2) & (pos == 0), allowed)
    tl.store(Output + row.to(tl.int64) * length + cols, allowed, mask=valid)


def fused_mask(positions, branches, attention):
    batch, length = positions.shape
    output = torch.empty(
        (batch, length, length), dtype=torch.bool, device=positions.device
    )
    mode = {"causal": 0, "prefix": 1, "blocks": 2}[attention]
    with torch.cuda.device(positions.device):
        _visibility[(batch * length, triton.cdiv(length, 256))](
            positions.contiguous(),
            branches.contiguous(),
            output,
            length,
            mode,
            256,
        )
    return output
