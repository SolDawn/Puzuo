from puzuo.core.backbones import SlidingWindowBackbone


class MistralBackbone(SlidingWindowBackbone):
    interface_version = 1
    prompt_defaults = {"score_anchor": "</s>", "joint": None}
    model_types = ("mistral",)
    description = "Transformers adapter for mistral."


COMPONENTS = {"mistral": MistralBackbone}
