from puzuo.core.backbones import TransformersBackbone


class DistilBertBackbone(TransformersBackbone):
    """DistilBERT encoder using its native attention and feed-forward projections."""

    interface_version = 1
    prompt_defaults = {"score_anchor": "[SEP]", "joint": None}
    model_types = ("distilbert",)
    is_encoder = True
    packed_attention_modes = ("prefix", "blocks")
    attention_modes = (*packed_attention_modes, "bidirectional")
    lora_target_modules = ("q_lin", "k_lin", "v_lin", "out_lin", "lin1", "lin2")

    def hidden_states(self, model, inputs):
        return model(**inputs).last_hidden_state


COMPONENTS = {"distilbert": DistilBertBackbone}
