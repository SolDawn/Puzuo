"""Mergeable PEFT updates stored as dense trainable tensors for exact resume."""

from puzuo.core.tuning import ParameterTuner
from puzuo.core.adaptation import select_targets, matches


class Mergeable(ParameterTuner):
    interface_version = 1
    mode = "partial"
    full_precision = False
    supports_fsdp = False
    supports_ddp = True
    parameters = {
        "lr": {"type": "number", "exclusiveMinimum": 0},
        "layers": {"type": "object"},
        "target_modules": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "uniqueItems": True,
        },
    }

    def configure(self, backbone, config, profile, options):
        from peft import get_peft_model

        settings = self.adapter(backbone, profile, options)
        return get_peft_model(backbone, settings)

    def merge(self, model, options):
        return model.merge_and_unload(safe_merge=True)


class IA3(Mergeable):
    """Train multiplicative vectors on attention outputs and feed-forward inputs."""

    parameters = {
        **Mergeable.parameters,
        "feedforward_modules": {
            "type": "array",
            "items": {"type": "string"},
            "uniqueItems": True,
        },
    }

    def adapter(self, backbone, profile, options):
        from peft import IA3Config

        target = select_targets(backbone, profile, options)
        feedforward = options.get(
            "feedforward_modules", ["down_proj", "fc2", "output.dense"]
        )
        if "feedforward_modules" in options:
            for key in feedforward:
                if not any(matches(n, key) for n in target):
                    raise ValueError(
                        f"ia3.feedforward_modules {key!r} must match a selected projection"
                    )
        return IA3Config(
            target_modules=target,
            feedforward_modules=[
                n for n in target if any(matches(n, k) for k in feedforward)
            ],
        )


class VeRA(Mergeable):
    """Share frozen random low-rank projections and train per-layer scaling vectors."""

    parameters = {
        **Mergeable.parameters,
        "rank": {"type": "integer", "minimum": 1, "default": 32},
        "projection_seed": {"type": "integer", "minimum": 0, "default": 1234},
    }

    def adapter(self, backbone, profile, options):
        from peft import VeraConfig

        return VeraConfig(
            target_modules=select_targets(backbone, profile, options),
            r=options["rank"],
            projection_prng_key=options["projection_seed"],
            save_projection=True,
        )

    def save(self, model, directory, options):
        from safetensors.torch import save_file

        super().save(model, directory, options)
        save_file(
            {
                k: v.detach().clone().contiguous()
                for k, v in model.named_buffers()
                if "vera_A." in k or "vera_B." in k
            },
            directory / "projections.safetensors",
        )

    def resume(self, model, directory, options):
        from safetensors.torch import load_file

        super().resume(model, directory, options)
        projections = load_file(directory / "projections.safetensors")
        for name, buffer in model.named_buffers():
            if "vera_A." in name or "vera_B." in name:
                buffer.copy_(projections[name])


class AdaLoRA(Mergeable):
    """Allocate an adaptive rank budget using smoothed parameter sensitivities."""

    parameters = {
        **Mergeable.parameters,
        "init_rank": {"type": "integer", "minimum": 2, "default": 12},
        "target_rank": {"type": "integer", "minimum": 1, "default": 4},
        "alpha": {"type": "integer", "minimum": 1, "default": 16},
        "steps": {"type": "integer", "minimum": 2, "required": True},
        "warmup": {"type": "integer", "minimum": 0, "default": 0},
        "final_steps": {"type": "integer", "minimum": 0, "default": 1},
        "interval": {"type": "integer", "minimum": 1, "default": 1},
    }

    def validate(self, options):
        if options["init_rank"] <= options["target_rank"]:
            raise ValueError("adalora requires init_rank > target_rank")
        if options["steps"] <= options["warmup"] + options["final_steps"]:
            raise ValueError("adalora.steps must exceed warmup + final_steps")

    def adapter(self, backbone, profile, options):
        from peft import AdaLoraConfig

        return AdaLoraConfig(
            target_modules=select_targets(backbone, profile, options),
            init_r=options["init_rank"],
            target_r=options["target_rank"],
            lora_alpha=options["alpha"],
            tinit=options["warmup"],
            tfinal=options["final_steps"],
            deltaT=options["interval"],
            total_step=options["steps"],
        )

    def after_step(self, model, step, options):
        model.base_model.update_and_allocate(step)

    def save(self, model, directory, options):
        import torch

        super().save(model, directory, options)
        allocator = model.base_model.rankallocator
        torch.save(
            {
                "rank_pattern": model.peft_config["default"].rank_pattern,
                "averages": {
                    name: getattr(allocator, name)
                    for name in ("ipt", "exp_avg_ipt", "exp_avg_unc")
                },
            },
            directory / "allocation.pt",
        )

    def resume(self, model, directory, options):
        import torch

        super().resume(model, directory, options)
        state = torch.load(
            directory / "allocation.pt",
            map_location=next(model.parameters()).device,
            weights_only=True,
        )
        model.peft_config["default"].rank_pattern = state["rank_pattern"]
        for name in ("ipt", "exp_avg_ipt", "exp_avg_unc"):
            setattr(model.base_model.rankallocator, name, state["averages"][name])


COMPONENTS = {"ia3": IA3, "vera": VeRA, "adalora": AdaLoRA}
