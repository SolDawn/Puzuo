class Transformers:
    """Use the configured Transformers kernel, allowing automatic selection on supported hardware."""

    interface_version = 1
    parameters = {"implementation": {"type": "string"}}

    def select(self, options):
        return options.get("implementation")

    def resolve(self, plan, config, device, amp, automatic, options):
        return automatic(plan, config, device, amp)


class SDPA:
    """Use PyTorch scaled dot product attention."""

    interface_version = 1

    def select(self, options):
        return "sdpa"

    def resolve(self, plan, config, device, amp, automatic, options):
        return self.select(options)


class Eager(SDPA):
    """Use explicit attention operations for supported causal models."""

    interface_version = 1

    def select(self, options):
        return "eager"


COMPONENTS = {"transformers": Transformers, "sdpa": SDPA, "eager": Eager}
