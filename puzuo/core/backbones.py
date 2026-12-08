"""Resolve backbone profiles and delegate model behavior to adapters."""

import json
from pathlib import Path

CAUSAL_VARLEN = "puzuo_causal_varlen"
BIDIRECTIONAL_VARLEN = "puzuo_bidirectional_varlen"
VARLEN_BACKENDS = frozenset({CAUSAL_VARLEN, BIDIRECTIONAL_VARLEN})
FLASH_BLOCKS_BACKEND = "puzuo_blocks"
_UNSET = object()

# Decoder families that share the Llama/Qwen projection names.
ATTENTION_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")
SWIGLU_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


def lora_config(training, targets):
    from peft import LoraConfig

    return LoraConfig(
        r=training["lora_rank"],
        lora_alpha=training["lora_alpha"],
        lora_dropout=training["lora_dropout"],
        target_modules=targets,
        bias="none",
        use_dora=training.get("lora_variant") == "dora",
        use_rslora=training.get("lora_scaling") == "rslora",
    )


class TransformersBackbone:
    """Adapter for standard Transformers causal text decoders."""

    interface_version = 1
    is_encoder = False
    attention_layers = frozenset({"full_attention"})
    attention_modes = ("causal",)
    packed_attention_modes: tuple[str, ...] = ()
    supports_causal_varlen = False
    lora_target_modules: tuple[str, ...]

    def config(self, checkpoint):
        from transformers import AutoConfig

        return AutoConfig.from_pretrained(
            checkpoint, local_files_only=True, trust_remote_code=False
        )

    def profile(self, config):
        return {
            "model_type": config.model_type,
            "lora_target_modules": list(self.lora_target_modules),
            "attention_modes": list(self.attention_modes),
            "packed_attention_modes": list(self.packed_modes(config)),
        }

    def packed_modes(self, config):
        return self.packed_attention_modes

    def supports_joint_prefix_cache(self, config):
        return False

    def supports_bidirectional_varlen(self, config):
        return False

    def validate(self, config, attention, shared_prefix_training):
        model_type = config.model_type
        layers = getattr(config, "layer_types", None)
        supported = (
            not getattr(config, "use_sliding_window", False)
            if layers is None
            else bool(layers) and set(layers) <= self.attention_layers
        )
        if (
            config.is_encoder_decoder
            or getattr(config, "vision_config", None) is not None
            or not supported
            or not isinstance(getattr(config, "hidden_size", None), int)
        ):
            raise ValueError(
                f"{model_type}: Puzuo expects a text model with supported attention layers"
            )
        if self.is_encoder and getattr(config, "is_decoder", False):
            raise ValueError(
                f"{model_type}: Puzuo requires a bidirectional encoder checkpoint"
            )
        if (
            attention == "bidirectional"
            and layers
            and "linear_attention" in layers
            and "full_attention" not in layers
        ):
            raise ValueError(
                f"{model_type}: bidirectional requires at least one full-attention layer"
            )
        if attention not in self.attention_modes:
            raise ValueError(f"{model_type}: unsupported attention mode {attention!r}")
        if shared_prefix_training and attention not in self.packed_modes(config):
            raise ValueError(
                f"{model_type}: shared-prefix training is unavailable with {attention} attention"
            )

    def checkpoint_load_options(self, base, label_ids):
        return {}

    def load(
        self,
        base,
        device,
        config,
        label_ids,
        attn_implementation,
        *,
        full_precision=False,
    ):
        import torch
        from transformers import AutoModel, AutoModelForCausalLM

        dtype = (
            torch.float32
            if full_precision
            or getattr(config, "puzuo_backbone_dtype", None) == "float32"
            else torch.bfloat16
        )
        options = {
            "config": config,
            "local_files_only": True,
            "trust_remote_code": False,
            "dtype": dtype,
            "attn_implementation": attn_implementation,
            "device_map": {"": str(device)},
            **self.checkpoint_load_options(base, label_ids),
        }
        if label_ids is None:
            return AutoModel.from_pretrained(base, **options)
        if self.is_encoder:
            raise ValueError(
                f"{config.model_type}: token initialization needs a causal LM with output embeddings"
            )
        lm = AutoModelForCausalLM.from_pretrained(base, **options)
        output = lm.get_output_embeddings()
        if (
            output is None
            or lm.base_model is lm
            or lm.base_model.get_output_embeddings() is not None
        ):
            raise ValueError(
                f"{config.model_type}: expected a causal LM with a separate decoder and output embeddings"
            )
        weight = output.weight
        if any(not 0 <= index < weight.shape[0] for index in label_ids):
            raise ValueError("answer token IDs exceed the LM output vocabulary")
        indices = torch.tensor(label_ids, device=weight.device)
        return lm.base_model, weight.detach().index_select(0, indices).float()

    def hidden_states(self, model, inputs):
        return model(**inputs, use_cache=False).last_hidden_state

    def forward_hidden(self, model, batch):
        backend = getattr(model.config, "_attn_implementation", None)
        if backend not in VARLEN_BACKENDS and backend != FLASH_BLOCKS_BACKEND:
            return self.hidden_states(model, batch.forward_args)
        attention = {
            CAUSAL_VARLEN: "causal",
            BIDIRECTIONAL_VARLEN: "bidirectional",
            FLASH_BLOCKS_BACKEND: "blocks",
        }[backend]
        if batch.attention != attention:
            raise ValueError(f"the {backend} backend requires {attention} attention")
        from .flash_blocks import flash_blocks_inputs, unpack_flash_blocks

        inputs, flat, shape = flash_blocks_inputs(
            batch.ids,
            batch.lengths,
            batch.prefixes,
            batch.device,
            batch.packed,
            mode=attention,
        )
        return unpack_flash_blocks(self.hidden_states(model, inputs), flat, shape)

    def setup_attention_backend(self, model_type, attention, backend, device):
        if attention == "blocks" and backend == "flash_attention_2":
            raise ValueError(
                f"{model_type}: the selected adapter does not support FlashAttention with blocks"
            )
        return backend

    def meta_model(self, config):
        import torch
        from transformers import AutoModel

        with torch.device("meta"):
            return AutoModel.from_config(config, trust_remote_code=False)

    def validate_lora_targets(self, config, targets):
        import torch
        from peft import LoraConfig, get_peft_model

        with torch.device("meta"), torch.random.fork_rng(devices=[]):
            model = self.meta_model(config)
            missing = missing_lora_targets(
                (name for name, _ in model.named_modules()), targets
            )
            if missing:
                raise ValueError(f"missing LoRA modules: {', '.join(missing)}")
            return get_peft_model(
                model,
                LoraConfig(r=1, target_modules=targets, bias="none"),
                low_cpu_mem_usage=True,
            )


class SharedPrefixBackbone(TransformersBackbone):
    supports_causal_varlen = True
    packed_attention_modes = ("causal", "prefix", "blocks")
    attention_modes = (*packed_attention_modes, "bidirectional")
    cache_rope_types = ("default",)
    pack_cached_tails = False

    def supports_bidirectional_varlen(self, config):
        # Flattening sequences requires token-local layers and length-independent RoPE.
        if not self.supports_causal_varlen:
            return False
        layers = getattr(config, "layer_types", None)
        rope = getattr(config, "rope_parameters", None) or {}
        return (
            not (layers and set(layers) != {"full_attention"})
            and not getattr(config, "sliding_window", None)
            and rope.get("rope_type", "default") in self.cache_rope_types
        )

    def supports_joint_prefix_cache(self, config):
        # Sequence-length-dependent rotary embeddings can change earlier keys.
        rope = config.rope_parameters or {}
        layers = getattr(config, "layer_types", None)
        if layers is None:
            if getattr(config, "sliding_window", None) or getattr(
                config, "attention_chunk_size", None
            ):
                return False
        elif "full_attention" not in layers:
            return False
        return rope.get(
            "rope_type"
        ) in self.cache_rope_types and config._attn_implementation in ("eager", "sdpa")

    def cached_forward(self, model, ids, cache=None, **kwargs):
        return model(input_ids=ids, past_key_values=cache, use_cache=True, **kwargs)


class LlamaBackbone(SharedPrefixBackbone):
    cache_rope_types = ("default", "llama3")
    pack_cached_tails = True
    lora_target_modules = ATTENTION_PROJECTIONS


class QwenBackbone(SharedPrefixBackbone):
    lora_target_modules = (*ATTENTION_PROJECTIONS, *SWIGLU_PROJECTIONS)


class Qwen2Backbone(QwenBackbone):
    flash_blocks_types = frozenset({"qwen2"})

    def uses_flash_blocks(self, model_type, attention, backend):
        return (
            model_type in self.flash_blocks_types
            and attention == "blocks"
            and backend == "flash_attention_2"
        )

    def check_attention_backend(self, model_type, attention, backend, device):
        if device is not None and self.uses_flash_blocks(
            model_type, attention, backend
        ):
            from .flash_blocks import require_flash_blocks

            require_flash_blocks(device)

    def setup_attention_backend(self, model_type, attention, backend, device):
        if self.uses_flash_blocks(model_type, attention, backend):
            from .flash_blocks import register_flash_blocks

            register_flash_blocks(device)
            return FLASH_BLOCKS_BACKEND
        return super().setup_attention_backend(model_type, attention, backend, device)


class Qwen35Backbone(QwenBackbone):
    # Its recurrent layers require separate batch sequences in causal mode.
    supports_causal_varlen = False
    attention_layers = frozenset({"full_attention", "linear_attention"})
    packed_attention_modes = ("prefix", "blocks")
    lora_target_modules = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "in_proj_qkv",
        "in_proj_z",
        "in_proj_a",
        "in_proj_b",
        "out_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )

    def config(self, checkpoint):
        source = super().config(checkpoint)
        return source.get_text_config()

    def check_runtime(self, attention, device):
        if attention == "causal" and runtime_device(device).type != "cpu":
            return
        from .qwen35 import require_kernels

        require_kernels()

    def cached_forward(self, model, ids, cache=None):
        if ids.device.type == "cpu":
            from .qwen35 import use_cpu_kernels

            use_cpu_kernels(model)
        return super().cached_forward(model, ids, cache)

    def forward_hidden(self, model, batch):
        if batch.device.type == "cpu":
            from .qwen35 import use_cpu_kernels

            use_cpu_kernels(model)
        if batch.attention == "causal":
            if batch.packed is not None:
                raise ValueError(
                    "Qwen3.5 shared-prefix training requires prefix or blocks attention"
                )
            return self.hidden_states(model, batch.forward_args)
        from .qwen35 import hidden_states

        return hidden_states(
            model, batch.forward_args, batch.padding_mask, batch.packed
        )


class SlidingWindowBackbone(SharedPrefixBackbone):
    """Keep native sliding windows in causal mode; use Puzuo masks in other modes."""

    attention_layers = frozenset({"full_attention", "sliding_attention"})
    supports_causal_varlen = False
    lora_target_modules = (*ATTENTION_PROJECTIONS, *SWIGLU_PROJECTIONS)

    def packed_modes(self, config):
        if getattr(config, "sliding_window", None) or "sliding_attention" in (
            getattr(config, "layer_types", None) or ()
        ):
            return ("prefix", "blocks")
        return super().packed_modes(config)

    def supports_joint_prefix_cache(self, config):
        # Cached sliding-window masks need separate validation when a prefix exceeds the window.
        return "causal" in self.packed_modes(
            config
        ) and super().supports_joint_prefix_cache(config)


class Phi3Backbone(SlidingWindowBackbone):
    lora_target_modules = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")


class Qwen3MoeBackbone(SharedPrefixBackbone):
    # Transformers implements routed experts as fused parameters.
    supports_causal_varlen = False
    lora_target_modules = ATTENTION_PROJECTIONS


class Gemma3Backbone(SlidingWindowBackbone):
    def config(self, checkpoint):
        return super().config(checkpoint).get_text_config()

    def checkpoint_load_options(self, base, label_ids):
        metadata = json.loads((Path(base) / "config.json").read_text(encoding="utf-8"))
        if metadata["model_type"] != "gemma3":
            return {}
        # Load just the text weights from the multimodal checkpoint.
        language_model = r"^(?:model\.)?language_model\."
        if label_ids is not None:
            return {"key_mapping": {language_model: ""}}
        return {"key_mapping": {language_model + r"(?:model\.)?": ""}}


class BertBackbone(TransformersBackbone):
    """Bidirectional encoder with Puzuo's explicit attention masks."""

    is_encoder = True
    packed_attention_modes = ("prefix", "blocks")
    attention_modes = (*packed_attention_modes, "bidirectional")
    lora_target_modules = (
        "query",
        "key",
        "value",
        "intermediate.dense",
        "output.dense",
    )

    def supports_bidirectional_varlen(self, config):
        return getattr(config, "position_embedding_type", "absolute") == "absolute"

    def checkpoint_load_options(self, base, label_ids):
        # The decision readout uses token states and never consumes BERT's pooler.
        return {"add_pooling_layer": False}

    def hidden_states(self, model, inputs):
        return model(**inputs).last_hidden_state


QWEN35_BACKBONE = Qwen35Backbone()
GEMMA3_BACKBONE = Gemma3Backbone()
BUILTINS = {
    "llama": LlamaBackbone(),
    "qwen2": Qwen2Backbone(),
    "qwen3": QwenBackbone(),
    "qwen3_5": QWEN35_BACKBONE,
    "qwen3_5_text": QWEN35_BACKBONE,
    "qwen3_moe": Qwen3MoeBackbone(),
    "mistral": SlidingWindowBackbone(),
    "phi3": Phi3Backbone(),
    "gemma3": GEMMA3_BACKBONE,
    "gemma3_text": GEMMA3_BACKBONE,
    "bert": BertBackbone(),
}


def supports_flash_blocks(model_type):
    adapter = backbone_adapter(model_type)
    return model_type in getattr(adapter, "flash_blocks_types", ())


def validate_attention_backend(profile, attention, backend, device=None):
    model_type = profile["model_type"]
    adapter = backbone_adapter(model_type)
    if backend in ("eager", "sdpa"):
        return
    from transformers import AttentionInterface
    from transformers.integrations.hub_kernels import is_kernel

    if (
        backend in VARLEN_BACKENDS
        or backend == FLASH_BLOCKS_BACKEND
        or (backend not in AttentionInterface() and not is_kernel(backend))
    ):
        raise ValueError(f"unknown Transformers attention backend {backend!r}")
    if check := getattr(adapter, "check_attention_backend", None):
        check(model_type, attention, backend, device)


def backbone_adapter(model_type):
    if model_type not in BUILTINS:
        raise ValueError(
            f"unsupported backbone model_type {model_type!r}. Supported types: {', '.join(sorted(BUILTINS))}. "
            "Add framework support in puzuo/core/backbones.py to use a new family."
        )
    return BUILTINS[model_type]


def resolve_backbone_profile(checkpoint, *, expected_profile=_UNSET, quantization=None):
    path = Path(checkpoint) / "config.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    model_type = metadata.get("model_type") if isinstance(metadata, dict) else None
    if not isinstance(model_type, str) or not model_type:
        raise ValueError(f"{path}: expected a model_type")
    adapter = backbone_adapter(model_type)
    try:
        config = adapter.config(checkpoint)
    except ValueError as error:
        from transformers import AutoConfig, __version__

        try:
            AutoConfig.for_model(model_type)
        except ValueError:
            raise ImportError(
                f"Transformers {__version__} does not recognize the selected {model_type!r} backbone. "
                "Install a supported Transformers version with this model family."
            ) from error
        raise
    stored = metadata.get("quantization_config") or getattr(
        config, "quantization_config", None
    )
    if quantization == "int8":
        if (
            not isinstance(stored, dict)
            or stored.get("quant_method") != "torchao"
            or stored.get("quant_type", {}).get("default", {}).get("_type")
            != "Int8WeightOnlyConfig"
        ):
            raise ValueError(
                "INT8 export metadata differs from the backbone quantization configuration"
            )
    elif stored or quantization is not None:
        raise ValueError(
            "expected an unquantized backbone or a supported INT8 deployment export"
        )
    if backbone_adapter(config.model_type) is not adapter:
        raise ValueError(
            f"{model_type}: incompatible text decoder {config.model_type!r}"
        )
    profile = adapter.profile(config)
    if expected_profile is not _UNSET and expected_profile != profile:
        raise ValueError(
            f"{checkpoint}: framework backbone settings differ from the saved model"
        )
    return config, profile, adapter


def unsupported_attention(profile, attention):
    modes = profile["attention_modes"]
    if attention not in modes:
        return (
            f"{profile['model_type']} does not support Puzuo attention mode {attention!r}; "
            f"choose from {', '.join(modes)}"
        )
    return None


def resolve_backbone(
    checkpoint,
    attention,
    *,
    shared_prefix_training=False,
    expected_profile=_UNSET,
    quantization=None,
):
    config, profile, adapter = resolve_backbone_profile(
        checkpoint, expected_profile=expected_profile, quantization=quantization
    )
    if message := unsupported_attention(profile, attention):
        raise ValueError(message)
    adapter.validate(config, attention, shared_prefix_training)
    return config, profile


def load_backbone(
    base,
    device,
    config,
    label_ids=None,
    attn_implementation="sdpa",
    *,
    attention="causal",
    full_precision=False,
    execution_device=None,
):
    adapter = backbone_adapter(config.model_type)
    if check_runtime := getattr(adapter, "check_runtime", None):
        check_runtime(attention, execution_device or device)
    attn_implementation = adapter.setup_attention_backend(
        config.model_type, attention, attn_implementation, execution_device or device
    )
    if (
        full_precision
        and getattr(adapter.load, "__func__", None) is TransformersBackbone.load
    ):
        return adapter.load(
            base, device, config, label_ids, attn_implementation, full_precision=True
        )
    return adapter.load(base, device, config, label_ids, attn_implementation)


def missing_lora_targets(names, targets):
    names = tuple(names)
    return [
        target
        for target in targets
        if not any(name == target or name.endswith("." + target) for name in names)
    ]


def runtime_device(requested=None):
    import torch

    return torch.device(requested or ("cuda:0" if torch.cuda.is_available() else "cpu"))


def serving_backend(profile, attention, device, requested=None):
    backend = requested or "sdpa"
    if (
        attention != "causal"
        and backend != "sdpa"
        and not (
            attention == "blocks"
            and backend == "flash_attention_2"
            and supports_flash_blocks(profile["model_type"])
        )
    ):
        raise ValueError(f"{attention} attention requires sdpa on this adapter")
    if backend.startswith("flash_attention") and device.type != "cuda":
        raise ValueError(f"{backend} requires a CUDA device")
    validate_attention_backend(profile, attention, backend, device)
    return backend
