"""Token-stream blocks. Inputs and outputs carry right-padding masks."""

import math


class Projection:
    """Project each token to a chosen hidden width."""

    interface_version = 1
    shape = "project"
    parameters = {"width": {"type": "integer", "minimum": 1, "default": 128}}

    def build(self, widths, options):
        from torch import nn

        class Linear(nn.Linear):
            def forward(self, xs, masks):
                return super().forward(xs[0]), masks[0]

        return Linear(widths[0], options["width"])


class Pool:
    """Reduce valid tokens to one vector, retaining a singleton sequence axis."""

    interface_version = 1
    shape = "pool"
    parameters = {
        "mode": {"type": "string", "enum": ["mean", "last", "max"], "default": "mean"}
    }

    def build(self, widths, options):
        import torch
        from torch import nn

        class Reduce(nn.Module):
            def forward(self, xs, masks):
                x, mask = xs[0], masks[0]
                lengths = mask.sum(1)
                if options["mode"] == "last":
                    result = x[torch.arange(len(x), device=x.device), lengths - 1]
                elif options["mode"] == "max":
                    result = x.masked_fill(~mask.unsqueeze(-1), -torch.inf).amax(1)
                else:
                    result = (x * mask.unsqueeze(-1)).sum(1) / lengths[:, None]
                return result[:, None], mask[:, :1]

        return Reduce()


class Combine:
    interface_version = 1
    arity = 2

    def build(self, widths, options):
        import torch
        from torch import nn
        from torch.nn import functional as F

        operation = self.shape

        class Join(nn.Module):
            def forward(self, xs, masks):
                x, y = xs
                mask = masks[0]
                if operation == "stack":
                    # Compact each row so that downstream scans and last pooling
                    # see contiguous valid tokens even for unequal branch lengths.
                    seq = torch.cat(xs, dim=1)
                    valid = torch.cat(masks, dim=1)
                    order = (~valid).long().argsort(dim=1, stable=True)
                    return seq.gather(1, order[..., None].expand_as(seq)), valid.gather(
                        1, order
                    )
                if operation == "concat":
                    return torch.cat(xs, dim=-1), mask
                if operation == "product":
                    return x * y, mask
                if operation == "cosine":
                    return F.cosine_similarity(x, y, dim=-1)[..., None], mask
                return x + y, mask

        return Join()


class Concat(Combine):
    """Concatenate aligned vectors along the feature dimension."""

    shape = "concat"


class Stack(Combine):
    """Append a second sequence of the same width along the token axis."""

    shape = "stack"


class Add(Combine):
    """Residual sum of aligned streams."""

    shape = "add"


class Product(Combine):
    """Element-wise product of aligned streams."""

    shape = "product"


class Cosine(Combine):
    """Cosine similarity of two aligned streams, one channel per position."""

    shape = "cosine"


class Transformer:
    """Pre-norm bidirectional self-attention with a GELU feed-forward residual."""

    interface_version = 1
    shape = "attention"
    parameters = {
        "heads": {"type": "integer", "minimum": 1, "default": 4},
        "hidden": {"type": "integer", "minimum": 1, "default": 256},
        "dropout": {
            "type": "number",
            "minimum": 0,
            "exclusiveMaximum": 1,
            "default": 0.0,
        },
    }

    def build(self, widths, options):
        from torch import nn

        class Encoder(nn.TransformerEncoderLayer):
            def forward(self, xs, masks):
                return super().forward(xs[0], src_key_padding_mask=~masks[0]), masks[0]

        return Encoder(
            widths[0],
            options["heads"],
            options["hidden"],
            options["dropout"],
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )


class CrossAttention:
    """Attend from the first sequence to the second, retaining the query positions."""

    interface_version = 1
    arity = 2
    shape = "attention"
    parameters = {
        "heads": {"type": "integer", "minimum": 1, "default": 4},
        "dropout": {
            "type": "number",
            "minimum": 0,
            "exclusiveMaximum": 1,
            "default": 0.0,
        },
    }

    def build(self, widths, options):
        from torch import nn

        q, kv = widths

        class Cross(nn.Module):
            def __init__(self):
                super().__init__()
                self.query = nn.LayerNorm(q)
                self.memory = nn.LayerNorm(kv)
                self.attn = nn.MultiheadAttention(
                    q,
                    options["heads"],
                    kdim=kv,
                    vdim=kv,
                    dropout=options["dropout"],
                    batch_first=True,
                )

            def forward(self, xs, masks):
                memory = self.memory(xs[1])
                y, _ = self.attn(
                    self.query(xs[0]),
                    memory,
                    memory,
                    key_padding_mask=~masks[1],
                    need_weights=False,
                )
                return xs[0] + y, masks[0]

        return Cross()


def selective_scan(u, dt, a, b, c, mask):
    import torch

    # The CUDA kernel uses full tiles. Keep a portable recurrence for all other shapes.
    if (
        u.is_cuda
        and u.size(2) % 8 == 0
        and a.size(1) in (4, 8, 16, 32)
        and u.numel() * a.size(1) < 2**31
        and u.dtype != torch.float64
    ):
        try:
            from puzuo.core.scan import scan
        except ImportError:
            pass
        else:
            return scan(u, dt, a, b, c, mask)
    return reference_scan(u, dt, a, b, c, mask)


def reference_scan(u, dt, a, b, c, mask):
    import torch

    inner, state = a.shape
    h = dt.new_zeros(len(u), inner, state)
    result = []
    for i in range(u.size(1)):
        delta = dt[:, i, :, None]
        update = (delta * a).exp() * h + delta * u[:, i, :, None] * b[:, i, None, :]
        h = torch.where(mask[:, i, None, None], update, h)
        result.append((h * c[:, i, None, :]).sum(-1))
    return torch.stack(result, dim=1)


class Mamba:
    """Causal depthwise convolution and input-selective diagonal state-space scan."""

    interface_version = 1
    parameters = {
        "state_size": {"type": "integer", "minimum": 1, "default": 16},
        "kernel": {"type": "integer", "minimum": 1, "default": 4},
        "expand": {"type": "integer", "minimum": 1, "default": 2},
    }

    def build(self, widths, options):
        import torch
        from torch import nn
        from torch.nn import functional as F

        width = widths[0]
        inner = width * options["expand"]
        rank = math.ceil(width / 16)
        state = options["state_size"]
        kernel = options["kernel"]

        class SelectiveScan(nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = nn.LayerNorm(width)
                self.in_proj = nn.Linear(width, inner * 2, bias=False)
                self.conv = nn.Conv1d(
                    inner, inner, kernel, groups=inner, padding=kernel - 1
                )
                self.x_proj = nn.Linear(inner, rank + 2 * state, bias=False)
                self.dt = nn.Linear(rank, inner)
                nn.init.constant_(self.dt.bias, -3.0)
                self.log_a = nn.Parameter(
                    torch.arange(1, state + 1, dtype=torch.float32)
                    .log()
                    .repeat(inner, 1)
                )
                self.skip = nn.Parameter(torch.ones(inner))
                self.out_proj = nn.Linear(inner, width, bias=False)

            def forward(self, xs, masks):
                x = xs[0]
                u, z = self.in_proj(self.norm(x)).chunk(2, dim=-1)
                u = F.silu(
                    self.conv(u.transpose(1, 2))[..., : x.size(1)].transpose(1, 2)
                )
                dt, b, c = self.x_proj(u).split([rank, state, state], dim=-1)
                dt = F.softplus(self.dt(dt).float())
                a = -self.log_a.float().exp()
                y = selective_scan(u, dt, a, b, c, masks[0]) + u * self.skip
                return x + self.out_proj((y * F.silu(z)).to(x.dtype)), masks[0]

        return SelectiveScan()


class MoE:
    """Route each token to its top-k feed-forward experts with a residual connection."""

    interface_version = 1
    shape = "moe"
    parameters = {
        "experts": {"type": "integer", "minimum": 2, "default": 4},
        "top_k": {"type": "integer", "minimum": 1, "default": 2},
        "hidden": {"type": "integer", "minimum": 1, "default": 128},
    }

    def validate(self, options):
        if options["top_k"] > options["experts"]:
            raise ValueError("top_k cannot exceed the number of experts")

    def build(self, widths, options):
        import torch
        from torch import nn

        width = widths[0]
        hidden = options["hidden"]

        class Sparse(nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = nn.LayerNorm(width)
                self.router = nn.Linear(width, options["experts"], bias=False)
                self.experts = nn.ModuleList(
                    nn.Sequential(
                        nn.Linear(width, hidden), nn.SiLU(), nn.Linear(hidden, width)
                    )
                    for _ in range(options["experts"])
                )

            def forward(self, xs, masks):
                x = xs[0]
                active = masks[0]
                tokens = self.norm(x[active])
                weights, indices = (
                    self.router(tokens).float().softmax(-1).topk(options["top_k"])
                )
                if options["top_k"] > 1:
                    weights = weights / weights.sum(-1, keepdim=True)
                routed = torch.zeros_like(tokens)
                for i, expert in enumerate(self.experts):
                    rows, slot = torch.where(indices == i)
                    values = expert(tokens[rows]) * weights[rows, slot, None]
                    routed.index_add_(0, rows, values.to(tokens.dtype))
                result = x.clone()
                result[active] = x[active] + routed
                return result, active

        return Sparse()


COMPONENTS = {
    "project": Projection,
    "pool": Pool,
    "concat": Concat,
    "stack": Stack,
    "add": Add,
    "product": Product,
    "cosine": Cosine,
    "transformer": Transformer,
    "cross-attention": CrossAttention,
    "mamba": Mamba,
    "moe": MoE,
}
