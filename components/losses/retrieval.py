"""Dual-encoder losses over matching pairs in a local microbatch."""


class Retrieval:
    interface_version = 1
    scope = "retrieval"
    requires = ["readout.question_features", "task.matching_only"]
    target_kinds = ("categorical",)
    parameters = {
        "query": {"type": "string", "default": "q"},
        "document": {"type": "string", "default": "d"},
    }


class InfoNCE(Retrieval):
    """Multi-positive InfoNCE with in-batch negatives and optional reverse retrieval."""

    batch_negatives = True
    parameters = {
        **Retrieval.parameters,
        "temperature": {"type": "number", "minimum": 1e-6, "default": 0.07},
        "symmetric": {"type": "boolean", "default": False},
    }

    def compute(self, losses, logits, counts, targets, options, *, pairs):
        import torch

        def direction(scores, positive, unique):
            scores = scores / options["temperature"]
            floor = torch.finfo(scores.dtype).min
            candidates = scores.masked_fill(~unique, floor)
            positive = positive | ~positive.any(1, keepdim=True)
            relevant = candidates.masked_fill(~positive, floor)
            return candidates.logsumexp(1) - relevant.logsumexp(1)

        values = direction(pairs.scores, pairs.positive, pairs.documents)
        if options["symmetric"]:
            reverse = direction(pairs.scores.T, pairs.positive.T, pairs.queries)
            values = (values + reverse) * 0.5
        # Explicit negative rows supply candidates but never a positive diagonal.
        return values.masked_fill(~pairs.matched, 0.0)


class HardNegative(Retrieval):
    """Mine top-k nonmatching documents and enforce a cosine margin per positive pair."""

    batch_negatives = True
    parameters = {
        **Retrieval.parameters,
        "top_k": {"type": "integer", "minimum": 1, "default": 1},
        "margin": {"type": "number", "minimum": 0, "maximum": 2, "default": 0.2},
    }

    def compute(self, losses, logits, counts, targets, options, *, pairs):
        import torch

        negative = ~pairs.positive & pairs.documents
        scores = pairs.scores.masked_fill(~negative, -torch.inf)
        hardest = scores.topk(min(len(scores), options["top_k"]), dim=1).values
        terms = (options["margin"] + hardest - pairs.similarity[:, None]).relu()
        return (terms.sum(1) / hardest.isfinite().sum(1).clamp_min(1)).masked_fill(
            ~pairs.matched, 0.0
        )


class PairContrastive(Retrieval):
    """Pull labeled matches together and penalize nonmatches above a cosine threshold."""

    parameters = {
        **Retrieval.parameters,
        "margin": {"type": "number", "minimum": -1, "maximum": 1, "default": 0.2},
    }

    def compute(self, losses, logits, counts, targets, options, *, pairs):
        import torch

        sim = pairs.similarity
        return torch.where(
            pairs.matched, (1 - sim).square(), (sim - options["margin"]).relu().square()
        )


COMPONENTS = {
    "info-nce": InfoNCE,
    "hard-negative": HardNegative,
    "pair-contrastive": PairContrastive,
}
