"""Optimizers share regular PyTorch state dictionaries and named groups."""


class Adafactor:
    """Factor the second moment of matrix gradients to save optimizer memory."""

    interface_version = 1
    parameters = {"decay": {"type": "number", "exclusiveMaximum": 0, "default": -0.8}}

    def build(self, groups, config, options):
        from torch.optim import Adafactor

        return Adafactor(
            groups,
            beta2_decay=options["decay"],
            weight_decay=config["weight_decay"],
            foreach=False,
        )


class AdamW8bit:
    """Store Adam moments of large tensors in blockwise 8-bit precision."""

    interface_version = 1
    dependencies = ["bitsandbytes>=0.49"]
    supports_fsdp = False
    parameters = {
        "min_8bit_size": {"type": "integer", "minimum": 4096, "default": 4096}
    }

    def state_bytes_per_parameter(self, options):
        return 2

    def build(self, groups, config, options):
        from bitsandbytes.optim import AdamW8bit

        if any(p.device.type != "cuda" for g in groups for p in g["params"]):
            raise ValueError("adamw8bit requires CUDA parameters")
        return AdamW8bit(groups, weight_decay=config["weight_decay"], **options)


class Lion:
    """Update weights in the direction of the sign of smoothed gradients."""

    interface_version = 1
    parameters = {
        "beta1": {
            "type": "number",
            "minimum": 0,
            "exclusiveMaximum": 1,
            "default": 0.9,
        },
        "beta2": {
            "type": "number",
            "minimum": 0,
            "exclusiveMaximum": 1,
            "default": 0.99,
        },
    }

    def state_bytes_per_parameter(self, options):
        return 4

    def build(self, groups, config, options):
        import torch

        class SignOptimizer(torch.optim.Optimizer):
            @torch.no_grad()
            def step(self, closure=None):
                loss = None
                if closure is not None:
                    with torch.enable_grad():
                        loss = closure()
                for group in self.param_groups:
                    lr = group["lr"]
                    for p in group["params"]:
                        if p.grad is None:
                            continue
                        state = self.state[p]
                        if not state:
                            state["moment"] = torch.zeros_like(p)
                        m = state["moment"]
                        update = m.lerp(p.grad, 1 - group["beta1"]).sign_()
                        p.mul_(1 - lr * group["weight_decay"]).add_(update, alpha=-lr)
                        m.lerp_(p.grad, 1 - group["beta2"])
                return loss

        return SignOptimizer(
            groups, dict(weight_decay=config["weight_decay"], **options)
        )


class Muon:
    """Orthogonalize matrix updates with Muon and use AdamW on vectors."""

    interface_version = 1
    supports_fsdp = False
    parameters = {
        "momentum": {
            "type": "number",
            "minimum": 0,
            "exclusiveMaximum": 1,
            "default": 0.95,
        },
        "ns_steps": {"type": "integer", "minimum": 1, "default": 5},
    }

    def build(self, groups, config, options):
        import torch

        partitions = {True: [], False: []}
        for group in groups:
            for matrix, entries in partitions.items():
                params = [p for p in group["params"] if (p.ndim == 2) == matrix]
                if params:
                    entries.append(
                        {
                            **group,
                            "params": params,
                            "name": group["name"] + ("_matrix" if matrix else "_other"),
                        }
                    )
        if not partitions[True]:
            raise ValueError("muon requires at least one trainable matrix")
        decay = config["weight_decay"]
        implementations = [
            torch.optim.Muon(
                partitions[True],
                weight_decay=decay,
                adjust_lr_fn="match_rms_adamw",
                **options,
            )
        ]
        if partitions[False]:
            implementations.append(
                torch.optim.AdamW(partitions[False], weight_decay=decay)
            )

        class Composite(torch.optim.Optimizer):
            def __init__(self):
                super().__init__(
                    [g for opt in implementations for g in opt.param_groups], {}
                )
                self.bind()

            def bind(self):
                start = 0
                for opt in implementations:
                    end = start + len(opt.param_groups)
                    opt.param_groups = self.param_groups[start:end]
                    opt.state = self.state
                    start = end

            def load_state_dict(self, state_dict):
                super().load_state_dict(state_dict)
                self.bind()

            def step(self, closure=None):
                loss = closure() if closure is not None else None
                for opt in implementations:
                    opt.step()
                return loss

        return Composite()


class GaLore:
    """Project matrix gradients into a periodically refreshed low-rank SVD basis before AdamW."""

    interface_version = 1
    supports_fsdp = False
    parameters = {
        "rank": {"type": "integer", "minimum": 1, "default": 8},
        "interval": {"type": "integer", "minimum": 1, "default": 200},
        "scale": {"type": "number", "exclusiveMinimum": 0, "default": 1.0},
    }

    def build(self, groups, config, options):
        import torch

        if not any(
            p.ndim == 2 and min(p.shape) > options["rank"]
            for g in groups
            for p in g["params"]
        ):
            raise ValueError(
                "galore.rank must be smaller than both dimensions of at least one trainable matrix"
            )

        class ProjectedAdam(torch.optim.Optimizer):
            @torch.no_grad()
            def step(self, closure=None):
                loss = None
                if closure is not None:
                    with torch.enable_grad():
                        loss = closure()
                for group in self.param_groups:
                    lr, rank = group["lr"], group["rank"]
                    for p in group["params"]:
                        if p.grad is None:
                            continue
                        grad, state = p.grad.float(), self.state[p]
                        t = state.get("step", 0)
                        reduced = grad.ndim == 2 and min(grad.shape) > rank
                        if reduced:
                            right = grad.shape[0] >= grad.shape[1]
                            if t % group["interval"] == 0:
                                u, _, vh = torch.linalg.svd(grad, full_matrices=False)
                                state["basis"] = (
                                    vh[:rank] if right else u[:, :rank]
                                ).clone()
                            basis = state["basis"]
                            grad = grad @ basis.T if right else basis.T @ grad
                        if t == 0:
                            state.update(
                                m=torch.zeros_like(grad), v=torch.zeros_like(grad)
                            )
                        state["step"] = t = t + 1
                        m = state["m"].lerp_(grad, 0.1)
                        v = state["v"].mul_(0.999).addcmul_(grad, grad, value=0.001)
                        update = (m / (1 - 0.9**t)) / (
                            (v / (1 - 0.999**t)).sqrt() + 1e-8
                        )
                        if reduced:
                            update = (
                                update @ basis if right else basis @ update
                            ) * group["scale"]
                        p.mul_(1 - lr * group["weight_decay"]).add_(update, alpha=-lr)
                return loss

        return ProjectedAdam(
            groups, dict(weight_decay=config["weight_decay"], **options)
        )


COMPONENTS = {
    "adafactor": Adafactor,
    "adamw8bit": AdamW8bit,
    "lion": Lion,
    "muon": Muon,
    "galore": GaLore,
}
