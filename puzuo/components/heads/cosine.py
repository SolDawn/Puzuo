"""Score answer codes by scaled cosine similarity."""

import math


class CosineHead:
    interface_version = 1

    def validate(self, options):
        if options:
            raise ValueError("cosine head takes no options")

    def build(self, input_size, output_size, options):
        import torch
        from torch import nn
        from torch.nn import functional as F

        class CosineClassifier(nn.Module):
            def __init__(self, input_size, output_size):
                super().__init__()
                self.weight = nn.Parameter(torch.empty(output_size, input_size))
                nn.init.normal_(self.weight, std=input_size**-0.5)
                # Inverse sigmoid for an initial scale of 10 between 1 and 100.
                self.scale_logit = nn.Parameter(torch.tensor(math.log(9 / 90)))

            def forward(self, features):
                similarity = F.linear(
                    F.normalize(features, dim=-1), F.normalize(self.weight, dim=-1)
                )
                scale = 1 + 99 * self.scale_logit.sigmoid()
                return scale * similarity

        return CosineClassifier(input_size, output_size)


COMPONENTS = {"cosine": CosineHead}
