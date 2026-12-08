"""Conditional ordinal regression for ordered score levels."""


class OrdinalHead:
    interface_version = 1
    requires = {"task.score_only"}
    uses_option_counts = True

    def validate(self, options):
        if options:
            raise ValueError("ordinal head takes no options")

    def validate_rows(self, rows):
        levels = rows.get("score", [])
        if rows.keys() != {"score"} or levels != list(range(len(levels))):
            raise ValueError(
                "ordinal requires consecutive score rows starting at zero, in level order"
            )

    def build(self, input_size, output_size, options):
        if output_size < 2:
            raise ValueError("ordinal head requires at least two score levels")

        import torch
        from torch import nn
        from torch.nn import functional as F

        class ConditionalOrdinalClassifier(nn.Module):
            def __init__(self, input_size, levels):
                super().__init__()
                self.thresholds = nn.Linear(input_size, levels - 1)

            def forward(self, features, counts=None):
                # For a valid level k, reach k by passing each earlier threshold,
                # then stop at k unless it is the question's highest possible level.
                thresholds = self.thresholds(features)
                reach = F.pad(F.logsigmoid(thresholds).cumsum(-1), (1, 0))
                stop = F.pad(F.logsigmoid(-thresholds), (0, 1))
                if counts is not None:
                    levels = torch.arange(reach.size(-1), device=reach.device)
                    stop = stop.masked_fill(levels >= counts[:, None] - 1, 0)
                return reach + stop

        return ConditionalOrdinalClassifier(input_size, output_size)


COMPONENTS = {"ordinal": OrdinalHead}
