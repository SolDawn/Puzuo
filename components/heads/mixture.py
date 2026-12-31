"""Combine expert classifiers using weights learned from each question."""


class GatedMixtureHead:
    interface_version = 1
    parameters = {"experts": {"type": "integer", "minimum": 2, "default": 4}}

    def validate(self, options):
        experts = options.get("experts", 4)
        if options.keys() - {"experts"} or type(experts) is not int or experts < 2:
            raise ValueError("gated-mixture head requires an integer experts >= 2")

    def build(self, input_size, output_size, options):
        import torch
        from torch import nn

        class GatedClassifier(nn.Module):
            def __init__(self, input_size, output_size, experts):
                super().__init__()
                self.experts = experts
                self.gate = nn.Linear(input_size, experts)
                self.classifiers = nn.Linear(input_size, experts * output_size)

            def forward(self, features):
                scores = self.classifiers(features).unflatten(-1, (self.experts, -1))
                weights = torch.softmax(self.gate(features), dim=-1)
                return (weights.unsqueeze(-1) * scores).sum(-2)

        return GatedClassifier(input_size, output_size, options.get("experts", 4))


COMPONENTS = {"gated-mixture": GatedMixtureHead}
