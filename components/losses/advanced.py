"""Objectives over scalar predictions, active labels and pairwise preferences."""


class BCE:
    """Average binary cross entropy over active labels."""

    interface_version = 1
    target_kinds = ("multilabel", "categorical")
    parameters = {
        "positive_weight": {"type": "number", "exclusiveMinimum": 0, "default": 1.0}
    }

    def compute(self, losses, logits, counts, targets, options):
        from puzuo.training.losses import binary_loss

        return binary_loss(logits, counts, targets, options["positive_weight"])


class Dice:
    """Soft Dice loss over independent active labels."""

    interface_version = 1
    target_kinds = ("multilabel",)
    parameters = {"smooth": {"type": "number", "exclusiveMinimum": 0, "default": 1.0}}

    def compute(self, losses, logits, counts, targets, options):
        from puzuo.training.losses import mask_inactive

        probs = mask_inactive(logits, counts).sigmoid()
        smooth = options["smooth"]
        return 1 - (2 * (probs * targets).sum(-1) + smooth) / (
            (probs + targets).sum(-1) + smooth
        )


class LabelSmoothing:
    """Mix the task loss with cross entropy against the uniform active distribution."""

    interface_version = 1
    target_kinds = ("categorical",)
    parameters = {
        "epsilon": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.1}
    }

    def compute(self, losses, logits, counts, targets, options):
        from puzuo.training.losses import mask_inactive, active_columns

        log_prob = mask_inactive(logits, counts).log_softmax(-1)
        uniform = (
            -log_prob.masked_fill(~active_columns(logits, counts), 0).sum(-1) / counts
        )
        return losses.lerp(uniform, options["epsilon"])


class ClassBalanced:
    """Weight examples by effective class sample counts in answer row order."""

    interface_version = 1
    target_kinds = ("categorical",)
    parameters = {
        "counts": {
            "type": "array",
            "items": {"type": "integer", "minimum": 1},
            "minItems": 1,
            "required": True,
        },
        "beta": {
            "type": "number",
            "minimum": 0,
            "exclusiveMaximum": 1,
            "default": 0.999,
        },
    }

    def compute(self, losses, logits, counts, targets, options):
        import torch

        beta = options["beta"]
        n = torch.tensor(options["counts"], dtype=torch.float64, device=logits.device)
        if counts.max() > n.numel():
            raise ValueError("class-balanced.counts must cover every active label")
        weights = (1 - beta) / (1 - beta**n)
        weights = (weights / weights.mean()).to(logits.dtype)
        return (
            losses
            * (targets[:, : len(weights)].float() * weights[: targets.size(1)]).sum(-1)
            / targets.sum(-1).clamp_min(1)
        )


class Pairwise:
    """Rank relevant options above negatives with pairwise logistic loss."""

    interface_version = 1
    target_kinds = ("categorical",)

    def compute(self, losses, logits, counts, targets, options):
        from puzuo.training.losses import pairwise_loss

        return pairwise_loss(logits, counts, targets)


class Triplet:
    """Apply a margin between positive and negative candidate scores for each query."""

    interface_version = 1
    target_kinds = ("categorical",)
    parameters = {"margin": {"type": "number", "exclusiveMinimum": 0, "default": 1.0}}

    def compute(self, losses, logits, counts, targets, options):
        from puzuo.training.losses import pairwise_loss

        return pairwise_loss(logits, counts, targets, options["margin"])


class Contrastive:
    """Contrast positive options against in-question negatives with temperature scaling."""

    interface_version = 1
    target_kinds = ("categorical",)
    parameters = {
        "temperature": {"type": "number", "exclusiveMinimum": 0, "default": 0.1}
    }

    def compute(self, losses, logits, counts, targets, options):
        from puzuo.training.losses import decision_nll

        return decision_nll(logits / options["temperature"], counts, targets.bool())


class MSE:
    """Squared error on a scalar regression output."""

    interface_version = 1
    target_kinds = ("scalar",)

    def compute(self, losses, logits, counts, targets, options):
        return (logits[:, 0] - targets[:, 0]).square()


class Huber:
    """Quadratic error near zero and linear error beyond the transition point."""

    interface_version = 1
    target_kinds = ("scalar",)
    parameters = {"delta": {"type": "number", "exclusiveMinimum": 0, "default": 1.0}}

    def compute(self, losses, logits, counts, targets, options):
        from torch.nn.functional import huber_loss

        return huber_loss(
            logits[:, 0], targets[:, 0].float(), reduction="none", **options
        )


class SupervisedContrastive:
    """Pull together examples with the same target ID within each task and local microbatch."""

    interface_version = 1
    scope = "embedding"
    requires = ["readout.question_features"]
    target_kinds = ("categorical",)
    parameters = {
        "temperature": {"type": "number", "exclusiveMinimum": 0, "default": 0.1}
    }

    def compute(self, losses, logits, counts, targets, options, *, embeddings, classes):
        import torch
        from torch.nn.functional import normalize

        if embeddings.ndim != 2 or any(label is None for label in classes):
            raise ValueError(
                "supervised-contrastive needs question pooling and a single label per question"
            )
        if len(classes) < 2:
            return embeddings.sum(-1) * 0
        x = normalize(embeddings.float(), dim=-1)
        sims = (x @ x.T) / options["temperature"]
        other = ~torch.eye(len(x), device=x.device, dtype=torch.bool)
        same_task = torch.tensor(
            [[i[0] == j[0] for j in classes] for i in classes], device=x.device
        )
        positive = (
            torch.tensor([[i == j for j in classes] for i in classes], device=x.device)
            & other
        )
        # A singleton task has no supervised pairs and contributes zero.
        logp = sims.masked_fill(
            ~(same_task & other), torch.finfo(sims.dtype).min
        ).log_softmax(-1)
        return -logp.masked_fill(~positive, 0).sum(-1) / positive.sum(-1).clamp_min(1)


COMPONENTS = {
    "supervised-contrastive": SupervisedContrastive,
    "bce": BCE,
    "dice": Dice,
    "label-smoothing": LabelSmoothing,
    "class-balanced": ClassBalanced,
    "pairwise-ranking": Pairwise,
    "triplet": Triplet,
    "contrastive": Contrastive,
    "mse": MSE,
    "huber": Huber,
}
