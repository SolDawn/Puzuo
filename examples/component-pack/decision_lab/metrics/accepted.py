class AcceptedMass:
    """Mean probability of the accepted set, optionally limited to hard examples."""

    interface_version = 1
    requires_puzuo = ">=1,<2"
    dependencies = ["torch>=2"]
    version = "1.0.0"
    direction = "max"
    requires = ["task.options"]
    parameters = {
        "ceiling": {"type": "number", "exclusiveMinimum": 0, "maximum": 1, "default": 1}
    }

    def compute(self, probabilities, counts, targets, summary, options):
        mass = (probabilities * targets).sum(-1)
        subset = mass[mass <= options["ceiling"]]
        return subset.mean().item() if subset.numel() else None


COMPONENTS = {"accepted_mass": AcceptedMass}
