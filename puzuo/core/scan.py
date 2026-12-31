"""Optional CUDA selective scan. Each program owns a tile of independent channels."""

import torch
import triton
import triton.language as tl


@triton.jit
def _forward(
    X,
    DT,
    A,
    B,
    C,
    Valid,
    Y,
    States,
    L,
    D: tl.constexpr,
    N: tl.constexpr,
    TILE: tl.constexpr,
    SAVE: tl.constexpr,
):
    row = tl.program_id(0)
    d = tl.program_id(1) * TILE + tl.arange(0, TILE)
    n = tl.arange(0, N)
    channel = d[:, None] * N + n[None, :]
    decay = tl.load(A + channel)
    h = tl.full((TILE, N), 0.0, tl.float32)
    for i in range(L):
        pos = row * L + i
        offset = pos * D + d
        x = tl.load(X + offset)
        dt = tl.load(DT + offset)
        b = tl.load(B + pos * N + n)
        c = tl.load(C + pos * N + n)
        valid = tl.load(Valid + pos)
        h = tl.where(
            valid, tl.exp(dt[:, None] * decay) * h + (dt * x)[:, None] * b[None, :], h
        )
        if SAVE:
            tl.store(States + pos * D * N + channel, h)
        tl.store(Y + offset, tl.sum(h * c[None, :], axis=1))


@triton.jit
def _backward(
    X,
    DT,
    A,
    B,
    C,
    Valid,
    States,
    DY,
    DX,
    DDT,
    DA,
    DB,
    DC,
    L,
    D: tl.constexpr,
    N: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    group = tl.program_id(1)
    d = group * TILE + tl.arange(0, TILE)
    n = tl.arange(0, N)
    channel = d[:, None] * N + n[None, :]
    decay = tl.load(A + channel)
    dh = tl.full((TILE, N), 0.0, tl.float32)
    da = tl.full((TILE, N), 0.0, tl.float32)
    for i in range(L):
        pos = (row + 1) * L - i - 1
        offset = pos * D + d
        x = tl.load(X + offset)
        dt = tl.load(DT + offset)
        b = tl.load(B + pos * N + n)
        c = tl.load(C + pos * N + n)
        valid = tl.load(Valid + pos)
        dy = tl.load(DY + offset)
        h = tl.load(States + pos * D * N + channel)
        prev = tl.load(States + (pos - 1) * D * N + channel, mask=i < L - 1, other=0.0)
        dh += dy[:, None] * c[None, :]
        update = tl.where(valid, dh, 0.0)
        factor = tl.exp(dt[:, None] * decay)
        df = update * prev * factor
        da += df * dt[:, None]
        drive = tl.sum(update * b[None, :], axis=1)
        tl.store(DX + offset, drive * dt)
        tl.store(DDT + offset, drive * x + tl.sum(df * decay, axis=1))
        # B and C are shared across channels. Reduce disjoint partials after the scan.
        partial = (pos * (D // TILE) + group) * N + n
        tl.store(DB + partial, tl.sum(update * (dt * x)[:, None], axis=0))
        tl.store(DC + partial, tl.sum(h * dy[:, None], axis=0))
        dh = tl.where(valid, dh * factor, dh)
    tl.store(DA + row * D * N + channel, da)


_TILE = 8


class Scan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, dt, a, b, c, valid, save):
        batch, length, width = x.shape
        state = a.size(1)
        y = torch.empty_like(x)
        states = x.new_empty((batch, length, width, state)) if save else None
        with torch.cuda.device(x.device):
            _forward[(batch, width // _TILE)](
                x,
                dt,
                a,
                b,
                c,
                valid,
                y,
                states,
                length,
                width,
                state,
                _TILE,
                save,
                num_warps=1,
            )
        if save:
            ctx.save_for_backward(x, dt, a, b, c, valid, states)
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        x, dt, a, b, c, valid, states = ctx.saved_tensors
        batch, length, width = x.shape
        groups = width // _TILE
        state = a.size(1)
        dx = torch.empty_like(x)
        ddt = torch.empty_like(dt)
        da = a.new_empty((batch, width, state))
        db = b.new_empty((batch, length, groups, state))
        dc = torch.empty_like(db)
        with torch.cuda.device(x.device):
            _backward[(batch, groups)](
                x,
                dt,
                a,
                b,
                c,
                valid,
                states,
                dy.contiguous(),
                dx,
                ddt,
                da,
                db,
                dc,
                length,
                width,
                state,
                _TILE,
                num_warps=1,
            )
        return dx, ddt, da.sum(0), db.sum(2), dc.sum(2), None, None


def scan(x, dt, a, b, c, valid):
    inputs = (x, dt, a, b, c)
    save = torch.is_grad_enabled() and any(t.requires_grad for t in inputs)
    return Scan.apply(
        *(t.float().contiguous() for t in inputs), valid.contiguous(), save
    )
