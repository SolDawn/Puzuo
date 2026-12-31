from puzuo.core.backbones import ATTENTION_PROJECTIONS, GatedDeltaBackbone


class Decoder(GatedDeltaBackbone):
    """Causal qwen3_5_moe text decoder. LoRA targets attention projections, leaving routed experts intact."""

    interface_version = 1
    model_types = ("qwen3_5_moe", "qwen3_5_moe_text")
    attention_modes = ("causal",)
    lora_target_modules = ATTENTION_PROJECTIONS + (
        "in_proj_qkv",
        "in_proj_z",
        "in_proj_a",
        "in_proj_b",
        "out_proj",
    )

    def config(self, checkpoint):
        return super().config(checkpoint).get_text_config()

    def use_cpu_kernels(self, model):
        from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as kernels
        from puzuo.core.backbones import cpu_delta_kernels

        cpu_delta_kernels(model, kernels, kernels.Qwen3_5MoeRMSNormGated)


COMPONENTS = {"qwen3_5_moe": Decoder, "qwen3_5_moe_text": Decoder}
