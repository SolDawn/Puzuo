"""Step-based schedules and validation-driven learning rate reduction."""

import math


def warm(optimizer, warmup, steps, curve):
    from torch.optim.lr_scheduler import LambdaLR

    def scale(step):
        if step < warmup:
            return step / warmup
        return curve(min(1.0, (step - warmup) / max(steps - warmup, 1)))

    return LambdaLR(optimizer, scale)


class Restarts:
    """Warm up once and restart cosine decay at equal intervals."""

    interface_version = 1
    parameters = {"cycles": {"type": "integer", "minimum": 1, "default": 2}}

    def build(self, optimizer, warmup, steps, options):
        def curve(x):
            return (
                0.0
                if x >= 1
                else 0.5 * (1 + math.cos(math.pi * ((options["cycles"] * x) % 1)))
            )

        return warm(optimizer, warmup, steps, curve)


class Polynomial:
    """Decay by a polynomial to a fraction of each group's peak learning rate."""

    interface_version = 1
    parameters = {
        "power": {"type": "number", "exclusiveMinimum": 0, "default": 2.0},
        "end_ratio": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.0},
    }

    def build(self, optimizer, warmup, steps, options):
        end = options["end_ratio"]
        return warm(
            optimizer,
            warmup,
            steps,
            lambda x: end + (1 - end) * (1 - x) ** options["power"],
        )


class WSD:
    """Warm up, hold a stable rate, then apply cosine decay."""

    interface_version = 1
    parameters = {
        "decay_ratio": {
            "type": "number",
            "exclusiveMinimum": 0,
            "maximum": 1,
            "default": 0.2,
        }
    }

    def build(self, optimizer, warmup, steps, options):
        def curve(x):
            return 0.5 * (
                1 - math.cos(math.pi * min(1.0, (1 - x) / options["decay_ratio"]))
            )

        return warm(optimizer, warmup, steps, curve)


class OneCycle:
    """Increase to each group's peak rate and anneal to a small final rate."""

    interface_version = 1
    parameters = {
        "div_factor": {"type": "number", "minimum": 1, "default": 25.0},
        "final_div_factor": {"type": "number", "minimum": 1, "default": 10000.0},
    }

    def build(self, optimizer, warmup, steps, options):
        from torch.optim.lr_scheduler import LambdaLR

        peak = min(max(1, warmup or round(steps * 0.3)), max(1, steps - 1))
        start = 1 / options["div_factor"]
        end = start / options["final_div_factor"]

        def scale(step):
            if steps == 1:
                return 1.0
            if step <= peak:
                return start + 0.5 * (1 - start) * (1 - math.cos(math.pi * step / peak))
            return end + 0.5 * (1 - end) * (
                1 + math.cos(math.pi * min(1.0, (step - peak) / (steps - peak)))
            )

        return LambdaLR(optimizer, scale)


class Multistage:
    """Multiply learning rates at explicit optimizer step boundaries."""

    interface_version = 1
    parameters = {
        "milestones": {
            "type": "array",
            "items": {"type": "integer", "minimum": 1},
            "minItems": 1,
            "uniqueItems": True,
        },
        "gamma": {
            "type": "number",
            "exclusiveMinimum": 0,
            "exclusiveMaximum": 1,
            "default": 0.1,
        },
    }

    def validate(self, options):
        if (
            not options.get("milestones")
            or sorted(options["milestones"]) != options["milestones"]
        ):
            raise ValueError(
                "multistage.milestones must list increasing positive steps"
            )

    def build(self, optimizer, warmup, steps, options):
        from bisect import bisect_right
        from torch.optim.lr_scheduler import LambdaLR

        if not warmup <= options["milestones"][0] or options["milestones"][-1] >= steps:
            raise ValueError(
                "multistage milestones must follow warmup and precede the end of the schedule"
            )
        return LambdaLR(
            optimizer,
            lambda n: (
                n / warmup
                if n < warmup
                else options["gamma"] ** bisect_right(options["milestones"], n)
            ),
        )


class Plateau:
    """Reduce rates when the validation metric stops improving."""

    interface_version = 1
    uses_validation = True
    parameters = {
        "metric": {"type": "string", "default": "nll"},
        "mode": {"type": "string", "enum": ["min", "max"]},
        "patience": {"type": "integer", "minimum": 0, "default": 2},
        "factor": {
            "type": "number",
            "exclusiveMinimum": 0,
            "exclusiveMaximum": 1,
            "default": 0.5,
        },
    }

    def build(self, optimizer, warmup, steps, options):
        from torch.optim.lr_scheduler import ReduceLROnPlateau
        from puzuo.runs.selection import objective
        from puzuo.core.tasks import task_names

        if warmup:
            raise ValueError("plateau does not use warmup")
        settings = objective(
            {k: v for k, v in options.items() if k in ("metric", "mode")}, task_names()
        )
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode=settings["mode"],
            factor=options["factor"],
            patience=options["patience"],
        )
        scheduler.validation_objective = settings
        return scheduler


COMPONENTS = {
    "cosine-restarts": Restarts,
    "polynomial": Polynomial,
    "wsd": WSD,
    "onecycle": OneCycle,
    "multistage": Multistage,
    "plateau": Plateau,
}
