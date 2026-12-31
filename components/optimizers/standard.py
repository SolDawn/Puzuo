class AdamW:
    """Adam with decoupled weight decay and per-group learning rates."""

    interface_version = 1
    parameters = {"eps": {"type": "number", "exclusiveMinimum": 0, "default": 1e-8}}

    def state_bytes_per_parameter(self, options):
        return 8

    def build(self, groups, config, options):
        import torch

        return torch.optim.AdamW(
            groups,
            fused=config.get("fused_adamw"),
            weight_decay=config.get("weight_decay", 0.01),
            **options,
        )


class SGD:
    """Stochastic gradient descent with optional momentum."""

    interface_version = 1
    parameters = {
        "momentum": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.0}
    }

    def state_bytes_per_parameter(self, options):
        return 4 if options.get("momentum") else 0

    def build(self, groups, config, options):
        import torch

        return torch.optim.SGD(groups, weight_decay=config["weight_decay"], **options)


COMPONENTS = {"adamw": AdamW, "sgd": SGD}
