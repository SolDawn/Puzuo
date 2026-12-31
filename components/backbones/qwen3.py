from puzuo.core.backbones import (
    SharedPrefixBackbone,
    ATTENTION_PROJECTIONS,
    SWIGLU_PROJECTIONS,
)


class Qwen3Backbone(SharedPrefixBackbone):
    interface_version = 1
    model_types = ("qwen3",)
    description = "Transformers adapter for qwen3."
    lora_target_modules = (*ATTENTION_PROJECTIONS, *SWIGLU_PROJECTIONS)


COMPONENTS = {"qwen3": Qwen3Backbone}
