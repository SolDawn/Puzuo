class Constant:
    """Keep group learning rates unchanged."""

    interface_version = 1
    uses_schedule = False

    def build(self, optimizer, warmup, steps, options):
        return None


class Cosine:
    """Linear warmup followed by cosine decay."""

    interface_version = 1

    def build(self, optimizer, warmup, steps, options):
        from transformers import get_cosine_schedule_with_warmup

        return get_cosine_schedule_with_warmup(optimizer, warmup, steps)


class Linear:
    """Linear warmup followed by linear decay."""

    interface_version = 1

    def build(self, optimizer, warmup, steps, options):
        from transformers import get_linear_schedule_with_warmup

        return get_linear_schedule_with_warmup(optimizer, warmup, steps)


COMPONENTS = {"constant": Constant, "cosine": Cosine, "linear": Linear}
