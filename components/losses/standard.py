class NLL:
    """Negative log likelihood over the accepted answer set."""

    interface_version = 1

    def compute(self, losses, logits, counts, targets, options):
        return losses


class Focal:
    """Down-weight easy decisions using the accepted probability mass."""

    interface_version = 1
    parameters = {"gamma": {"type": "number", "minimum": 0, "default": 2.0}}

    def compute(self, losses, logits, counts, targets, options):
        return losses * (-(-losses).expm1()).clamp_min(0).pow(options["gamma"])


class Ordinal:
    """Penalize probability mass far from the correct ordered level."""

    interface_version = 1
    scope = "ordered"
    requires = ["task.ordered"]

    def compute(self, losses, logits, counts, targets, options):
        from puzuo.training.losses import ordinal_loss

        return ordinal_loss(logits, counts, targets)


class Consistency:
    """Match the predicted probabilities of paired, reordered questions."""

    interface_version = 1
    scope = "paired"
    requires = ["task.reorder"]

    def compute(self, losses, logits, counts, targets, options, *, paired, alignment):
        from puzuo.training.losses import choice_consistency_loss

        return choice_consistency_loss(logits, paired, counts, alignment)


COMPONENTS = {
    "nll": NLL,
    "focal": Focal,
    "ordinal": Ordinal,
    "consistency": Consistency,
}
