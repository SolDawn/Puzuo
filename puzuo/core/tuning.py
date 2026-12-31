"""Backbone update lifecycle. Legacy apply-only factories reuse their declared format."""

from .catalog import default_plugin, plugin


class ParameterTuner:
    """Update a subset of existing parameters and checkpoint only those tensors."""

    interface_version = 1
    mode = "partial"
    full_precision = True
    supports_fsdp = False
    supports_ddp = True
    checkpoint_files = ("updates.safetensors",)

    def select(self, name, parameter, options):
        raise NotImplementedError

    def training_fields(self, options):
        return {"backbone_lr": options["lr"]} if "lr" in options else {}

    def configure(self, backbone, config, profile, options):
        for name, param in backbone.named_parameters():
            param.requires_grad_(self.select(name, param, options))
        if not any(p.requires_grad for p in backbone.parameters()):
            raise ValueError(
                "tuner matched no trainable parameters. Check the parameter names and tuner options."
            )
        return backbone

    def apply(self, backbone, context, options):
        return self.configure(backbone, context[0], context[1], options), None

    def inspect(self, adapter, config, profile, training, options):
        import torch

        with torch.random.fork_rng(devices=[]), torch.device("meta"):
            self.configure(adapter.meta_model(config), training, profile, options)

    def groups(self, model, config, options):
        return [
            {
                "name": "backbone",
                "params": [p for p in model.parameters() if p.requires_grad],
                "lr": config["backbone_lr"],
            }
        ]

    def save(self, model, directory, options):
        from safetensors.torch import save_file

        save_file(
            {
                k: v.detach().contiguous()
                for k, v in model.named_parameters()
                if v.requires_grad
            },
            directory / self.checkpoint_files[0],
        )

    def resume(self, model, directory, options):
        import torch
        from safetensors.torch import load_file

        state = load_file(directory / self.checkpoint_files[0])
        target = {k: v for k, v in model.named_parameters() if v.requires_grad}
        if state.keys() != target.keys():
            raise ValueError(
                f"{directory}: checkpoint does not match trainable parameters"
            )
        with torch.no_grad():
            for key, param in target.items():
                if (
                    state[key].shape != param.shape
                    or not torch.isfinite(state[key]).all()
                ):
                    raise ValueError(f"{directory}: invalid update for {key}")
                param.copy_(state[key])

    def restore(self, model, directory, config, profile, options):
        model = self.configure(model, config, profile, options)
        self.resume(model, directory, options)
        return model

    def merge(self, model, options):
        return model


HOOKS = ("configure", "groups", "save", "resume", "restore", "merge")


def validate_tuner(factory, name):
    mode = getattr(factory, "mode", None)
    if not isinstance(mode, str) or not mode:
        raise ValueError(f"tuners/{name} must declare a checkpoint mode")
    if mode not in {"lora", "frozen", "full"}:
        for method in HOOKS:
            if not callable(getattr(factory, method, None)):
                raise ValueError(
                    f"tuners/{name} must implement {method}() or inherit ParameterTuner"
                )
    if getattr(factory, "supports_fsdp", False) and mode not in {"full", "lora"}:
        raise ValueError("FSDP requires a full or LoRA checkpoint format")


class Lifecycle:
    """Bind the selected options, falling back only for version-one checkpoint modes."""

    def __init__(self, tuning):
        factory, self.options = plugin("tuners", tuning or "frozen")
        self.factory = factory

    def __getattr__(self, name):
        if hasattr(self.factory, name):
            return getattr(self.factory, name)
        if self.factory.mode in {"lora", "frozen", "full"}:
            return getattr(default_plugin("tuners", self.factory.mode), name)
        raise AttributeError(name)

    def loading(self, device, *, training):
        if setup := getattr(self.factory, "load_options", None):
            return setup(device, self.options, training=training)
        return {}

    def call(self, hook, *args):
        return getattr(self, hook)(*args, self.options)
