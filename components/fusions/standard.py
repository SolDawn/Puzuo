class Mean:
    """Average representations from the selected backbone layers."""

    interface_version = 1

    def build(self, width, count, options):
        from torch import nn

        class Average(nn.Module):
            def forward(self, x):
                return x.mean(-2)

        return Average(), width


class Concat:
    """Concatenate the selected representations in recipe order."""

    interface_version = 1

    def build(self, width, count, options):
        from torch import nn

        return nn.Flatten(start_dim=-2), width * count


class WeightedSum:
    """Learn a normalized scalar mixture over the selected layers."""

    interface_version = 1

    def build(self, width, count, options):
        import torch
        from torch import nn

        class Weighted(nn.Module):
            def __init__(self):
                super().__init__()
                self.weights = nn.Parameter(torch.zeros(count))

            def forward(self, x):
                return (x * self.weights.softmax(0)[:, None]).sum(-2)

        return Weighted(), width


class Attention:
    """Compute question-specific attention weights over layers or feature sources."""

    interface_version = 1

    def build(self, width, count, options):
        from torch import nn

        class AttentionFusion(nn.Module):
            def __init__(self):
                super().__init__()
                self.score = nn.Linear(width, 1, bias=False)

            def forward(self, x):
                return (x * self.score(x).softmax(-2)).sum(-2)

        return AttentionFusion(), width


COMPONENTS = {
    "mean": Mean,
    "concat": Concat,
    "weighted-sum": WeightedSum,
    "attention": Attention,
}
