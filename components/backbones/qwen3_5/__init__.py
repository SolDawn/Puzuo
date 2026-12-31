from puzuo.core.backbones import SharedPrefixBackbone, runtime_device


class Qwen35Backbone(SharedPrefixBackbone):
    interface_version = 1
    model_types = ("qwen3_5", "qwen3_5_text")
    description = "Transformers adapter for qwen3_5, qwen3_5_text."
    # Its recurrent layers require separate batch sequences in causal mode.
    supports_causal_varlen = False
    mask_modes = ("causal",)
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
        from .kernels import require_kernels

        require_kernels()

    def prepare_native(self, model):
        from .kernels import use_cpu_kernels

        use_cpu_kernels(model)

    def cached_forward(self, model, ids, cache=None):
        if ids.device.type == "cpu":
            from .kernels import use_cpu_kernels

            use_cpu_kernels(model)
        return super().cached_forward(model, ids, cache)

    def forward_layers(self, model, batch, layers):
        if batch.device.type == "cpu":
            from .kernels import use_cpu_kernels

            use_cpu_kernels(model)
        if batch.attention == "causal":
            return super().forward_layers(model, batch, layers)
        from .kernels import hidden_states

        return hidden_states(
            model, batch.forward_args, batch.padding_mask, batch.packed, layers=layers
        )

    def forward_hidden(self, model, batch):
        if batch.device.type == "cpu":
            from .kernels import use_cpu_kernels

            use_cpu_kernels(model)
        if batch.attention == "causal":
            if batch.packed is not None:
                raise ValueError(
                    "Qwen3.5 shared-prefix training requires prefix or blocks attention"
                )
            return self.hidden_states(model, batch.forward_args)
        from .kernels import hidden_states

        return hidden_states(
            model, batch.forward_args, batch.padding_mask, batch.packed
        )


COMPONENTS = {"qwen3_5": Qwen35Backbone, "qwen3_5_text": Qwen35Backbone}
