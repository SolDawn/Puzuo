"""An MLP scoring head for question features."""

import math


class MLPHead:
    interface_version = 1

    def validate(self, options):
        width, dropout = options.get("hidden_size", 256), options.get("dropout", 0.0)
        if (
            options.keys() - {"hidden_size", "dropout"}
            or type(width) is not int
            or width < 1
            or type(dropout) not in (int, float)
            or not math.isfinite(dropout)
            or not 0 <= dropout < 1
        ):
            raise ValueError(
                "mlp head requires a positive hidden_size and dropout in [0, 1)"
            )

    def build(self, input_size, output_size, options):
        from torch import nn

        width = options.get("hidden_size", 256)
        return nn.Sequential(
            nn.Linear(input_size, width),
            nn.GELU(),
            nn.Dropout(options.get("dropout", 0.0)),
            nn.Linear(width, output_size),
        )


class CandidateMLPHead(MLPHead):
    candidate_only = True

    def output_rows(self, label_count):
        return 1

    def build(self, input_size, output_size, options):
        return super().build(input_size, 1, options)

    def score_candidates(self, module, features):
        return module(features).squeeze(-1)


class CandidateSetHead(CandidateMLPHead):
    uses_option_counts = True

    def build(self, input_size, output_size, options):
        import torch
        from torch import nn

        class CandidateSetScorer(nn.Module):
            def __init__(self, input_size, width, dropout):
                super().__init__()
                self.encoder = nn.Sequential(nn.Linear(input_size, width), nn.GELU())
                self.scorer = nn.Sequential(
                    nn.Linear(2 * width, width),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(width, 1),
                )

            def forward(self, features, counts=None):
                encoded = self.encoder(features)
                if counts is None:
                    summary = encoded.mean(1, keepdim=True)
                else:
                    valid = (
                        torch.arange(encoded.size(1), device=encoded.device)
                        < counts[:, None]
                    )
                    summary = (
                        encoded.masked_fill(~valid[:, :, None], 0).sum(1, keepdim=True)
                        / counts[:, None, None]
                    )
                return self.scorer(
                    torch.cat((encoded, summary.expand_as(encoded)), dim=-1)
                ).squeeze(-1)

        return CandidateSetScorer(
            input_size, options.get("hidden_size", 256), options.get("dropout", 0.0)
        )

    def score_candidates(self, module, features, counts=None):
        return module(features, counts)


COMPONENTS = {
    "mlp": MLPHead,
    "candidate-mlp": CandidateMLPHead,
    "candidate-set": CandidateSetHead,
}
