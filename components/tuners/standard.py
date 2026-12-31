from time import monotonic
from puzuo.core.tuning import ParameterTuner

from puzuo.core.adaptation import (
    adapter_config,
    adapter_groups,
    validate_patterns,
    layer_index,
    layer_selection,
)


class LoRA:
    """Low rank adaptation with optional DoRA and PiSSA initialization."""

    interface_version = 1
    mode = "lora"
    supports_fsdp = True
    supports_ddp = True
    full_precision = False
    checkpoint_files = ("adapter_config.json", "adapter_model.safetensors")

    def validate(self, options):
        validate_patterns(options)

    def inspect(self, adapter, config, profile, training, options):
        import torch
        from puzuo.artifacts.pissa import projections

        with torch.device("meta"), torch.random.fork_rng(devices=[]):
            model = adapter.meta_model(config)
            settings = adapter_config(model, training, profile, options)
            if training.get("lora_init", "").startswith("pissa"):
                projections(model, settings.target_modules, settings.r, settings)
            wrapped = self.configure(model, training, profile, options)
            adapter_groups(wrapped, training, options)

    def configure(self, backbone, config, profile, options):
        from peft import get_peft_model

        return get_peft_model(
            backbone,
            adapter_config(backbone, config, profile, options),
            low_cpu_mem_usage=True,
        )

    def sharded_model(self, backbone, config, profile, options):
        from peft import get_peft_model

        return get_peft_model(
            backbone, adapter_config(backbone, config, profile, options)
        )

    def groups(self, model, config, options):
        return adapter_groups(model, config, options)

    def save(self, model, artifact, options):
        from puzuo.artifacts import PISSA_CHECKSUM

        model.save_pretrained(artifact, save_embedding_layers=False)
        if digest := getattr(model, "puzuo_pissa_sha256", None):
            (artifact / PISSA_CHECKSUM).write_text(digest + "\n")
        (artifact / "README.md").unlink(missing_ok=True)

    def resume(self, model, directory, options):
        from peft import get_peft_model_state_dict, set_peft_model_state_dict
        from safetensors.torch import load_file

        weights = load_file(directory / "adapter_model.safetensors")
        if (
            weights.keys()
            != get_peft_model_state_dict(model, save_embedding_layers=False).keys()
        ):
            raise ValueError(
                f"{directory}: checkpoint LoRA weights do not match the model"
            )
        set_peft_model_state_dict(model, weights)

    def restore(self, backbone, directory, training, profile, options):
        from peft import PeftModel

        if training.get("lora_init", "default").startswith("pissa"):
            from puzuo.artifacts.pissa import (
                apply_initial,
                checked_initial,
                projections,
            )

            config = adapter_config(backbone, training, profile, options)
            layers = projections(backbone, config.target_modules, config.r, config)
            apply_initial(layers, checked_initial(directory), config)
        backbone = PeftModel.from_pretrained(backbone, directory)

        return backbone

    def merge(self, model, options):
        return model.merge_and_unload(safe_merge=True)

    parameters = {
        "target_modules": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "uniqueItems": True,
        },
        "exclude_modules": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "uniqueItems": True,
        },
        "layers": {"type": "object"},
        "layers_to_transform": {
            "type": "array",
            "items": {"type": "integer", "minimum": 0},
            "minItems": 1,
            "uniqueItems": True,
        },
        "modules_to_save": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "uniqueItems": True,
        },
        "rank_pattern": {
            "type": "object",
            "additionalProperties": {"type": "integer", "minimum": 1},
        },
        "alpha_pattern": {
            "type": "object",
            "additionalProperties": {"type": "integer", "minimum": 1},
        },
        "lr_pattern": {
            "type": "object",
            "additionalProperties": {"type": "number", "exclusiveMinimum": 0},
        },
        "rank": {"type": "integer", "minimum": 1},
        "alpha": {"type": "integer", "minimum": 1},
        "dropout": {"type": "number", "minimum": 0, "exclusiveMaximum": 1},
        "lr": {"type": "number", "exclusiveMinimum": 0},
        "variant": {"type": "string", "enum": ["standard", "dora"]},
        "init": {"type": "string"},
        "scaling": {"type": "string", "enum": ["standard", "rslora"]},
        "plus_lr_ratio": {"type": "number", "exclusiveMinimum": 0},
    }

    def training_fields(self, options):
        return {
            "lora_" + k: v
            for k, v in options.items()
            if k
            in (
                "rank",
                "alpha",
                "dropout",
                "lr",
                "variant",
                "init",
                "scaling",
                "plus_lr_ratio",
            )
        }

    def apply(self, backbone, context, options):
        from peft import get_peft_model

        config, profile, distributed, root, resume = context
        pissa_seconds = None
        adapter = adapter_config(backbone, config, profile, options)
        init = config.get("lora_init", "default")
        if init.startswith("pissa"):
            from puzuo.artifacts.pissa import initialize_pissa

            start = monotonic()
            if distributed.rank == 0:
                print(
                    "Restoring PiSSA initial factors"
                    if resume
                    else f"Computing PiSSA initial factors ({init})",
                    flush=True,
                )
            backbone = initialize_pissa(
                backbone, adapter, init, root, resume, distributed
            )
            pissa_seconds = monotonic() - start
            if distributed.rank == 0:
                print(
                    f"PiSSA initialization took {pissa_seconds:.2f}s: {backbone.puzuo_pissa_timings}",
                    flush=True,
                )
        else:
            backbone = get_peft_model(backbone, adapter)

        return backbone, pissa_seconds


class QLoRA(LoRA):
    """Train low-rank updates over frozen blockwise 4-bit weights."""

    dependencies = ["bitsandbytes>=0.49"]
    supports_fsdp = False
    frozen_parameter_bytes = 0.55
    parameters = {
        **LoRA.parameters,
        "quant_type": {"type": "string", "enum": ["nf4", "fp4"], "default": "nf4"},
        "double_quant": {"type": "boolean", "default": True},
    }

    def inspect(self, adapter, config, profile, training, options):
        if training.get("lora_init", "default") != "default":
            raise ValueError(
                "QLoRA requires default initialization. PiSSA needs dense weights."
            )
        super().inspect(adapter, config, profile, training, options)

    def load_options(self, device, options, *, training):
        import torch
        from transformers import BitsAndBytesConfig

        if training and device.type != "cuda":
            raise ValueError("QLoRA training requires a CUDA device")
        return {
            "quantization_config": BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type=options["quant_type"],
                bnb_4bit_use_double_quant=options["double_quant"],
                llm_int8_skip_modules=options.get("modules_to_save", []),
            )
        }

    def apply(self, backbone, context, options):
        from peft import prepare_model_for_kbit_training

        if not getattr(backbone, "is_loaded_in_4bit", False):
            raise ValueError("QLoRA expected a 4-bit backbone")
        prepare_model_for_kbit_training(backbone, use_gradient_checkpointing=False)
        return super().apply(backbone, context, options)

    def restore(self, backbone, directory, training, profile, options):
        from peft import prepare_model_for_kbit_training

        prepare_model_for_kbit_training(backbone, use_gradient_checkpointing=False)
        return super().restore(backbone, directory, training, profile, options)

    def restore_for_export(self, backbone, directory, training, profile, options):
        # Dense LoRA must wrap the dequantized projections, not bitsandbytes layers.
        import torch

        backbone.dequantize(dtype=torch.float32)
        backbone.is_loaded_in_4bit = False
        return super().restore(backbone, directory, training, profile, options)


class LoRAFA(LoRA):
    """Freeze the A projection and update B only."""

    def freeze_a(self, model):
        for name, parameter in model.named_parameters():
            if ".lora_A." in name:
                parameter.requires_grad_(False)
        return model

    def configure(self, backbone, config, profile, options):
        return self.freeze_a(super().configure(backbone, config, profile, options))

    def apply(self, backbone, context, options):
        model, timing = super().apply(backbone, context, options)
        return self.freeze_a(model), timing


class Full(ParameterTuner):
    """Update all backbone parameters in full precision."""

    interface_version = 1
    mode = "full"
    supports_fsdp = True
    checkpoint_files = ("backbone.safetensors",)

    def configure(self, backbone, config, profile, options):
        return backbone.float().requires_grad_(True)

    def inspect(self, adapter, config, profile, training, options):
        pass

    def save(self, model, directory, options):
        from safetensors.torch import save_model

        save_model(model, directory / self.checkpoint_files[0])

    def resume(self, model, directory, options):
        from safetensors.torch import load_model

        load_model(model, directory / self.checkpoint_files[0])

    parameters = {"lr": {"type": "number", "exclusiveMinimum": 0}}

    def training_fields(self, options):
        return {"backbone_lr": options["lr"]} if "lr" in options else {}

    def apply(self, backbone, context, options):
        return self.configure(backbone, context[0], context[1], options), None


class Frozen:
    """Train only the head on cached features."""

    interface_version = 1
    mode = "frozen"
    full_precision = False
    supports_fsdp = False
    supports_ddp = True
    checkpoint_files = ()

    def configure(self, backbone, config, profile, options):
        return backbone.requires_grad_(False)

    def groups(self, model, config, options):
        return []

    def save(self, model, directory, options):
        pass

    def resume(self, model, directory, options):
        pass

    def restore(self, model, directory, config, profile, options):
        return model

    def merge(self, model, options):
        return model

    def apply(self, backbone, context, options):
        if backbone is not None:
            backbone.requires_grad_(False)
        return backbone, None


class Norm(ParameterTuner):
    """Train normalization weights and biases while keeping other backbone parameters fixed."""

    interface_version = 1
    mode = "partial"
    parameters = {"lr": {"type": "number", "exclusiveMinimum": 0}}

    def select(self, name, parameter, options):
        return "norm" in name.lower() and parameter.ndim == 1


class Layers(ParameterTuner):
    """Update only selected Transformer blocks, with optional layer-wise learning rate decay."""

    interface_version = 1
    mode = "partial"
    parameters = {
        "layers": {"type": "object", "required": True},
        "lr": {"type": "number", "exclusiveMinimum": 0},
        "decay": {
            "type": "number",
            "exclusiveMinimum": 0,
            "maximum": 1,
            "default": 1.0,
        },
    }

    def configure(self, backbone, config, profile, options):
        chosen = layer_selection(options["layers"], backbone.config.num_hidden_layers)
        found = set()
        for name, param in backbone.named_parameters():
            index = layer_index(name)
            param.requires_grad_(index in chosen)
            if param.requires_grad:
                found.add(index)
        if chosen != found:
            raise ValueError(
                f"unmatched tuner.layers indices: {sorted(chosen - found)}"
            )
        return backbone

    def groups(self, model, config, options):
        groups = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                index = layer_index(name)
                groups.setdefault(index, []).append(param)
        return [
            {
                "name": f"layer_{i}",
                "params": params,
                "lr": config["backbone_lr"] * options["decay"] ** (max(groups) - i),
            }
            for i, params in groups.items()
        ]


class BitFit(ParameterTuner):
    """Update only backbone biases. Requires a backbone with bias parameters."""

    interface_version = 1
    mode = "partial"
    parameters = {"lr": {"type": "number", "exclusiveMinimum": 0}}

    def select(self, name, parameter, options):
        return name.endswith(".bias")


COMPONENTS = {
    "qlora": QLoRA,
    "lora-fa": LoRAFA,
    "layers": Layers,
    "bitfit": BitFit,
    "lora": LoRA,
    "full": Full,
    "frozen": Frozen,
    "norm": Norm,
}
