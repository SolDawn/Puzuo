"""Linear scoring heads."""


class LinearHead:
    """Score questions or use a separate weight row for each candidate position."""

    interface_version = 1
    parameters = {"bias": {"type": "boolean", "default": False}}
    supports_token_initialization = True

    def validate(self, options):
        if options.keys() - {"bias"} or type(options.get("bias", False)) is not bool:
            raise ValueError("linear head accepts only a boolean bias option")

    def build(self, input_size, output_size, options):
        from torch import nn

        return nn.Linear(input_size, output_size, bias=options.get("bias", False))

    def score_candidates(self, module, features):
        import torch

        count = features.shape[1]
        logits = torch.einsum("bch,ch->bc", features, module.weight[:count])
        return logits if module.bias is None else logits + module.bias[:count]


class CandidateLinearHead:
    """Score every candidate with the same linear weights."""

    interface_version = 1
    parameters = {"bias": {"type": "boolean", "default": False}}
    candidate_only = True

    def validate(self, options):
        if options.keys() - {"bias"} or type(options.get("bias", False)) is not bool:
            raise ValueError("candidate-linear head accepts only a boolean bias option")

    def output_rows(self, label_count):
        return 1

    def build(self, input_size, output_size, options):
        from torch import nn

        return nn.Linear(
            input_size, self.output_rows(output_size), bias=options.get("bias", False)
        )

    def score_candidates(self, module, features):
        return module(features).squeeze(-1)


COMPONENTS = {"linear": LinearHead, "candidate-linear": CandidateLinearHead}
