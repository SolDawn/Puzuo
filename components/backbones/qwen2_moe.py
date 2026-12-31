from puzuo.core.backbones import ATTENTION_PROJECTIONS, TransformersBackbone


class Decoder(TransformersBackbone):
    """Causal qwen2_moe text decoder. LoRA targets attention projections, leaving routed experts intact."""

    interface_version = 1
    model_types = ("qwen2_moe",)
    attention_modes = ("causal",)
    attention_layers = frozenset(("full_attention",))
    lora_target_modules = ATTENTION_PROJECTIONS


COMPONENTS = {"qwen2_moe": Decoder}
