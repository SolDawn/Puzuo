from puzuo.core.backbones import (
    SharedPrefixBackbone,
    ATTENTION_PROJECTIONS,
    SWIGLU_PROJECTIONS,
    FLASH_BLOCKS_BACKEND,
)


class Qwen2Backbone(SharedPrefixBackbone):
    interface_version = 1
    model_types = ("qwen2",)
    description = "Transformers adapter for qwen2."
    lora_target_modules = (*ATTENTION_PROJECTIONS, *SWIGLU_PROJECTIONS)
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
            from puzuo.core.flash_blocks import require_flash_blocks

            require_flash_blocks(device)

    def setup_attention_backend(self, model_type, attention, backend, device):
        if self.uses_flash_blocks(model_type, attention, backend):
            from puzuo.core.flash_blocks import register_flash_blocks

            register_flash_blocks(device)
            return FLASH_BLOCKS_BACKEND
        return super().setup_attention_backend(model_type, attention, backend, device)


COMPONENTS = {"qwen2": Qwen2Backbone}
