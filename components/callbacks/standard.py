class StopOnLoss:
    """Abort when an optimizer step exceeds a configured loss limit."""

    interface_version = 1
    parameters = {"limit": {"type": "number", "exclusiveMinimum": 0, "required": True}}

    def on_event(self, event, payload, options):
        if event == "step" and payload["loss"] > options["limit"]:
            raise ValueError(
                f"loss exceeded {options['limit']} at step {payload['step']}"
            )


COMPONENTS = {"loss_limit": StopOnLoss}
