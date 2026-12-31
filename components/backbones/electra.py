from puzuo.core.backbones import TransformersBackbone


class ElectraBackbone(TransformersBackbone):
    """Bidirectional ELECTRA encoder with a separate embedding projection."""

    interface_version = 1
    prompt_defaults = {"score_anchor": "[SEP]", "joint": None}
    model_types = ("electra",)
    is_encoder = True
    packed_attention_modes = ("prefix", "blocks")
    attention_modes = (*packed_attention_modes, "bidirectional")
    lora_target_modules = (
        "query",
        "key",
        "value",
        "intermediate.dense",
        "output.dense",
    )

    def hidden_states(self, model, inputs):
        return model(**inputs).last_hidden_state


COMPONENTS = {"electra": ElectraBackbone}
