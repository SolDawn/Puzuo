class Projection:
    """Project the final feature dimension with an optional bias."""

    interface_version = 1
    parameters = {
        "input_size": {"type": "integer", "minimum": 1},
        "output_size": {"type": "integer", "minimum": 1, "default": 256},
        "bias": {"type": "boolean", "default": True},
    }

    def build(self, width, options):
        from torch import nn

        if options.get("input_size", width) != width:
            from puzuo.core.contracts import WidthMismatch

            raise WidthMismatch(options["input_size"], width)
        size = options["output_size"]
        return nn.Linear(width, size, bias=options["bias"]), size


class LayerNorm:
    """Normalize the last feature dimension with learnable scale and shift."""

    interface_version = 1

    def build(self, width, options):
        from torch import nn

        return nn.LayerNorm(width), width


class RMSNorm:
    """Normalize by root mean square with learnable scale."""

    interface_version = 1

    def build(self, width, options):
        from torch import nn

        return nn.RMSNorm(width), width


class Dropout:
    """Drop features during training only."""

    interface_version = 1
    parameters = {
        "p": {"type": "number", "minimum": 0, "exclusiveMaximum": 1, "default": 0.1}
    }

    def build(self, width, options):
        from torch import nn

        return nn.Dropout(options["p"]), width


class Activation:
    """Apply a pointwise activation without changing feature dimensions."""

    interface_version = 1
    parameters = {
        "function": {
            "type": "string",
            "enum": ["gelu", "silu", "tanh", "relu"],
            "default": "gelu",
        }
    }

    def build(self, width, options):
        from torch import nn

        return {"gelu": nn.GELU, "silu": nn.SiLU, "tanh": nn.Tanh, "relu": nn.ReLU}[
            options["function"]
        ](), width


class Residual:
    """Residual MLP with a pre-normalized bottleneck."""

    interface_version = 1
    parameters = {"hidden_size": {"type": "integer", "minimum": 1, "default": 128}}

    def build(self, width, options):
        from torch import nn

        hidden = options["hidden_size"]

        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.mlp = nn.Sequential(
                    nn.LayerNorm(width),
                    nn.Linear(width, hidden),
                    nn.GELU(),
                    nn.Linear(hidden, width),
                )

            def forward(self, x):
                return x + self.mlp(x)

        return Block(), width


COMPONENTS = {
    "linear": Projection,
    "layernorm": LayerNorm,
    "rmsnorm": RMSNorm,
    "dropout": Dropout,
    "activation": Activation,
    "residual": Residual,
}
