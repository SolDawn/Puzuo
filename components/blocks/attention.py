"""Rotary positions, grouped-query attention and pre-normalized feed-forward layers."""


def rotate(x, theta):
    """Apply the same frequency basis to every head. Sequence is the penultimate axis."""
    import torch

    width = x.size(-1)
    positions = torch.arange(x.size(-2), device=x.device, dtype=torch.float32)
    powers = torch.arange(0, width, 2, device=x.device, dtype=torch.float32) / width
    phase = positions[:, None] * (theta**-powers)
    cos, sin = phase.cos().to(x.dtype), phase.sin().to(x.dtype)
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.stack(
        (even * cos - odd * sin, even * sin + odd * cos), dim=-1
    ).flatten(-2)


class Rotary:
    """Rotate adjacent channel pairs by token position. Use gqa for rotary queries and keys."""

    interface_version = 1
    shape = "rotary"
    parameters = {"theta": {"type": "number", "minimum": 1, "default": 10000.0}}

    def build(self, widths, options):
        from torch import nn

        class Rotation(nn.Module):
            def forward(self, xs, masks):
                return rotate(xs[0], options["theta"]), masks[0]

        return Rotation()


class GQA:
    """Residual grouped-query self-attention with optional causal masking and rotary Q/K."""

    interface_version = 1
    shape = "grouped-attention"
    parameters = {
        "heads": {"type": "integer", "minimum": 1, "default": 4},
        "kv_heads": {"type": "integer", "minimum": 1, "default": 2},
        "rope": {"type": "boolean", "default": True},
        "theta": {"type": "number", "minimum": 1, "default": 10000.0},
        "causal": {"type": "boolean", "default": False},
        "dropout": {
            "type": "number",
            "minimum": 0,
            "exclusiveMaximum": 1,
            "default": 0.0,
        },
    }

    def build(self, widths, options):
        from torch import nn
        from torch.nn import functional as F

        width = widths[0]
        heads, kv = options["heads"], options["kv_heads"]
        dim = width // heads

        class Attention(nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = nn.RMSNorm(width, eps=1e-6)
                self.qkv = nn.Linear(width, (heads + 2 * kv) * dim, bias=False)
                self.out = nn.Linear(width, width, bias=False)

            def forward(self, xs, masks):
                x, valid = xs[0], masks[0]
                b, length, _ = x.shape
                qk, v = (
                    self.qkv(self.norm(x))
                    .view(b, length, heads + 2 * kv, dim)
                    .transpose(1, 2)
                    .split((heads + kv, kv), dim=1)
                )
                if options["rope"]:
                    qk = rotate(qk, options["theta"])
                q, k = qk.split((heads, kv), dim=1)
                # Valid tokens precede all padding, so a causal query cannot read padding.
                causal = options["causal"]
                y = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=None if causal else valid[:, None, None, :],
                    is_causal=causal,
                    enable_gqa=heads != kv,
                    dropout_p=options["dropout"] if self.training else 0.0,
                )
                y = self.out(y.transpose(1, 2).reshape(b, length, width))
                return x + y, valid

        return Attention()


class SwiGLU:
    """Residual RMS-normalized SwiGLU feed-forward layer, preserving token width."""

    interface_version = 1
    parameters = {"hidden": {"type": "integer", "minimum": 1, "default": 256}}

    def build(self, widths, options):
        from torch import nn
        from torch.nn import functional as F

        width = widths[0]
        inner = options["hidden"]

        class FeedForward(nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = nn.RMSNorm(width, eps=1e-6)
                self.up_gate = nn.Linear(width, 2 * inner, bias=False)
                self.down = nn.Linear(inner, width, bias=False)

            def forward(self, xs, masks):
                x = xs[0]
                up, gate = self.up_gate(self.norm(x)).chunk(2, dim=-1)
                return x + self.down(up * F.silu(gate)), masks[0]

        return FeedForward()


class GroupedBlock(GQA):
    """One pre-norm grouped-query attention layer followed by one SwiGLU layer."""

    parameters = {
        **GQA.parameters,
        "hidden": {"type": "integer", "minimum": 1, "default": 256},
    }

    def build(self, widths, options):
        from torch import nn

        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.attention = GQA().build(widths, options)
                self.ffn = SwiGLU().build(widths, options)

            def forward(self, xs, masks):
                x, valid = self.attention(xs, masks)
                return self.ffn((x,), (valid,))

        return Block()


COMPONENTS = {"rope": Rotary, "gqa": GQA, "swiglu": SwiGLU, "gqa-block": GroupedBlock}
