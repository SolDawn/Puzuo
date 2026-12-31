from puzuo.core.backbones import SlidingWindowBackbone


class Phi3Backbone(SlidingWindowBackbone):
    interface_version = 1
    prompt_defaults = {"score_anchor": "<|endoftext|>", "joint": None}
    model_types = ("phi3",)
    description = "Transformers adapter for phi3."
    lora_target_modules = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")


COMPONENTS = {"phi3": Phi3Backbone}
