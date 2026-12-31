"""Local token features and learned multi-stream fusion."""


class Convolution:
    """Length-preserving token convolution with GELU, optionally causal or depthwise."""

    interface_version = 1
    parameters = {
        "kernel": {"type": "integer", "minimum": 1, "default": 3},
        "dilation": {"type": "integer", "minimum": 1, "default": 1},
        "depthwise": {"type": "boolean", "default": False},
        "causal": {"type": "boolean", "default": False},
    }

    def build(self, widths, options):
        from torch import nn
        from torch.nn import functional as F

        width = widths[0]
        span = (options["kernel"] - 1) * options["dilation"]
        left = span if options["causal"] else span // 2

        class Conv(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv1d(
                    width,
                    width,
                    options["kernel"],
                    dilation=options["dilation"],
                    groups=width if options["depthwise"] else 1,
                )

            def forward(self, xs, masks):
                valid = masks[0]
                x = xs[0].masked_fill(~valid[..., None], 0).transpose(1, 2)
                y = self.conv(F.pad(x, (left, span - left))).transpose(1, 2)
                return F.gelu(y), valid

        return Conv()


class GatedFusion:
    """Learn a per-channel interpolation between two aligned equal-width streams."""

    interface_version = 1
    arity = 2
    shape = "add"
    parameters = {"bias": {"type": "number", "default": 0.0}}

    def build(self, widths, options):
        import torch
        from torch import nn

        class Fusion(nn.Module):
            def __init__(self):
                super().__init__()
                self.gate = nn.Linear(sum(widths), widths[0])
                nn.init.constant_(self.gate.bias, options["bias"])

            def forward(self, xs, masks):
                weight = self.gate(torch.cat(xs, -1)).sigmoid()
                return torch.lerp(xs[0], xs[1], weight), masks[0]

        return Fusion()


COMPONENTS = {"conv1d": Convolution, "gated-fusion": GatedFusion}
