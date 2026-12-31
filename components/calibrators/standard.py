class Temperature:
    """Minimize calibration loss on a logarithmic temperature grid including one."""

    interface_version = 1
    parameters = {
        "resolution": {"type": "integer", "minimum": 1, "maximum": 500, "default": 40}
    }

    def fit(self, task, logits, counts, targets, options):
        import torch

        candidates = torch.logspace(
            -1, 1, 2 * options.get("resolution", 40) + 1
        ).tolist()
        return min(
            candidates,
            key=lambda t: (
                task.calibration_loss(logits / t, counts, targets).mean().item()
            ),
        )


class Unit:
    """Leave uncalibrated probabilities unchanged."""

    interface_version = 1

    def fit(self, task, logits, counts, targets, options):
        return 1.0


COMPONENTS = {"temperature": Temperature, "none": Unit}
