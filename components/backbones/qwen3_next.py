from puzuo.core.backbones import ATTENTION_PROJECTIONS, GatedDeltaBackbone


class Decoder(GatedDeltaBackbone):
    """Causal qwen3_next text decoder. LoRA targets attention projections, leaving routed experts intact."""

    interface_version = 1
    model_types = ("qwen3_next",)
    attention_modes = ("causal",)
    lora_target_modules = ATTENTION_PROJECTIONS + (
        "in_proj_qkvz",
        "in_proj_ba",
        "out_proj",
    )

    def use_cpu_kernels(self, model):
        from transformers.models.qwen3_next import modeling_qwen3_next as kernels
        from puzuo.core.backbones import cpu_delta_kernels

        cpu_delta_kernels(model, kernels, kernels.Qwen3NextRMSNormGated)


COMPONENTS = {"qwen3_next": Decoder}
