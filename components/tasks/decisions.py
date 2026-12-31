"""Independent labels, numeric targets, ranked options and binary decisions."""

import math

from puzuo.core.tasks import CategoricalTask


class Multilabel(CategoricalTask):
    """Select all relevant options independently, including an empty set."""

    interface_version = 1
    output_kind = "multilabel"
    allow_empty = True
    candidate_scoring = True

    def target(self, keys, value):
        if (
            not isinstance(value, list)
            or any(not isinstance(v, str) or v not in keys for v in value)
            or len(set(value)) != len(value)
        ):
            raise ValueError(
                "multilabel expects an array of distinct option keys, possibly empty"
            )
        return sorted(keys.index(v) for v in value)

    def probabilities(self, logits, counts):
        from puzuo.training.losses import mask_inactive

        return mask_inactive(logits, counts).sigmoid()

    def loss(self, logits, counts, targets):
        from puzuo.training.losses import binary_loss

        return binary_loss(logits, counts, targets)

    calibration_loss = loss

    def decode(self, keys, descriptions, scores):
        probs = dict(zip(keys, scores))
        return {
            "labels": [k for k, p in probs.items() if p >= 0.5],
            "probabilities": probs,
        }

    def metrics(self, logits, counts, targets):
        prob = self.probabilities(logits, counts)
        pred = prob >= 0.5
        truth = targets.bool()
        tp = (pred & truth).sum().item()
        total = counts.sum().item()
        true_n, pred_n = truth.sum().item(), pred.sum().item()
        return {
            "count": len(targets),
            "accuracy": (pred == truth).all(-1).float().mean().item(),
            "precision": tp / max(pred_n, 1),
            "recall": tp / max(true_n, 1),
            "f1": 2 * tp / (pred_n + true_n) if pred_n + true_n else 1.0,
            "hamming_loss": (pred != truth).sum().item() / total,
            "nll": self.loss(logits, counts, targets).mean().item(),
            "brier": (prob - targets.float()).square().sum().item() / total,
        }


class Regression(CategoricalTask):
    """Predict a real value directly from one scalar logit."""

    interface_version = 1
    output_kind = "scalar"
    min_options = max_options = 1
    accepts_multiple_targets = False
    calibratable = False

    def options(self, criteria, spec):
        if criteria is not None and not isinstance(criteria, str):
            raise ValueError(
                "regression criteria must be a description of the target value"
            )
        return ["value"], [criteria or "Numeric value"]

    def target(self, keys, value):
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or abs(value) > 3.4e38
        ):
            raise ValueError("regression expects a finite numeric target")
        return float(value)

    def probabilities(self, logits, counts):
        return logits

    def decode(self, keys, descriptions, scores):
        return {"value": scores[0]}

    def loss(self, logits, counts, targets):
        return (logits[:, 0] - targets[:, 0]).square()

    def metrics(self, logits, counts, targets):
        y = targets[:, 0].float()
        error = logits[:, 0] - y
        mse = error.square().mean().item()
        result = {
            "count": len(y),
            "mae": error.abs().mean().item(),
            "mse": mse,
            "rmse": math.sqrt(mse),
        }
        if (var := y.var(unbiased=False).item()) > 0:
            result["r2"] = 1 - mse / var
        return result


class Ranking(CategoricalTask):
    """Rank options using pairwise preferences for the relevant set."""

    interface_version = 1
    min_options = 2
    candidate_scoring = True

    def target(self, keys, value):
        target = super().target(keys, value)
        if isinstance(target, list) and len(target) == len(keys):
            raise ValueError("ranking needs at least one negative option")
        return target

    def loss(self, logits, counts, targets):
        from puzuo.training.losses import pairwise_loss

        return pairwise_loss(logits, counts, targets)

    def decode(self, keys, descriptions, scores):
        result = super().decode(keys, descriptions, scores)
        result["ranking"] = sorted(keys, key=result["probabilities"].get, reverse=True)
        return result

    def metrics(self, logits, counts, targets):
        import torch
        from puzuo.training.losses import mask_inactive

        summary = super().metrics(logits, counts, targets)
        order = mask_inactive(logits, counts).argsort(
            dim=-1, descending=True, stable=True
        )
        relevant = targets.gather(1, order).float()
        ranks = torch.arange(1, order.size(1) + 1, device=logits.device)
        discounts = 1 / torch.log2(ranks + 1.0)
        ideal = (discounts * (ranks <= targets.sum(-1, keepdim=True))).sum(-1)
        summary.update(
            mrr=(relevant / ranks).amax(-1).mean().item(),
            ndcg=((relevant * discounts).sum(-1) / ideal).mean().item(),
        )
        return summary


class Pairwise(Ranking):
    """Choose the preferred candidate from exactly two alternatives."""

    interface_version = 1
    max_options = 2
    accepts_multiple_targets = False


class Matching(CategoricalTask):
    """Estimate whether the supplied candidate matches the input."""

    interface_version = 1
    min_options = max_options = 2
    accepts_multiple_targets = False
    field = "match"

    def options(self, criteria, spec):
        if criteria is None:
            raise ValueError(
                f"{self.field} needs a description or candidate in criteria"
            )
        return ["no", "yes"], ["no", criteria]

    def target(self, keys, value):
        if type(value) is not bool:
            raise ValueError(f"{self.field} expects a boolean target")
        return int(value)

    def decode(self, keys, descriptions, scores):
        return {self.field: scores[1] >= 0.5, "probability": scores[1]}


class Anomaly(Matching):
    """Estimate the supervised probability of an abnormal observation."""

    interface_version = 1
    field = "anomaly"


class SequenceTag(CategoricalTask):
    """Assign a categorical tag to each indexed token in its sequence context."""

    interface_version = 1
    min_options = 2
    accepts_multiple_targets = False

    def decode(self, keys, descriptions, scores):
        result = super().decode(keys, descriptions, scores)
        return {"tag": result.pop("choice"), **result}

    def metrics(self, logits, counts, targets):
        result = super().metrics(logits, counts, targets)
        result["token_accuracy"] = result["accuracy"]
        return result


COMPONENTS = {
    "multilabel": Multilabel,
    "regression": Regression,
    "ranking": Ranking,
    "pairwise": Pairwise,
    "matching": Matching,
    "anomaly": Anomaly,
    "sequence": SequenceTag,
}
