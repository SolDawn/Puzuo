from puzuo.core.backbones import SharedPrefixBackbone, ATTENTION_PROJECTIONS


class LlamaBackbone(SharedPrefixBackbone):
    interface_version = 1
    prompt_defaults = {
        "score_anchor": "<|reserved_special_token_0|>",
        "independent": "You are a text decision assistant.",
    }
    model_types = ("llama",)
    description = "Transformers adapter for llama."
    cache_rope_types = ("default", "llama3")
    pack_cached_tails = True
    lora_target_modules = ATTENTION_PROJECTIONS


COMPONENTS = {"llama": LlamaBackbone}
