from puzuo.core.backbones import SharedPrefixBackbone, ATTENTION_PROJECTIONS


class Qwen3MoeBackbone(SharedPrefixBackbone):
    interface_version = 1
    model_types = ("qwen3_moe",)
    description = "Transformers adapter for qwen3_moe."
    # Transformers implements routed experts as fused parameters.
    supports_causal_varlen = False
    lora_target_modules = ATTENTION_PROJECTIONS


COMPONENTS = {"qwen3_moe": Qwen3MoeBackbone}
