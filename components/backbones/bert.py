from puzuo.core.backbones import TransformersBackbone


class BertBackbone(TransformersBackbone):
    """Bidirectional encoder with Puzuo's explicit attention masks."""

    interface_version = 1
    prompt_defaults = {"score_anchor": "[SEP]", "joint": None}
    model_types = ("bert",)
    description = "Transformers adapter for bert."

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

    def supports_bidirectional_varlen(self, config):
        return getattr(config, "position_embedding_type", "absolute") == "absolute"

    def checkpoint_load_options(self, base, label_ids):
        # The decision readout uses token states and never consumes BERT's pooler.
        return {"add_pooling_layer": False}

    def hidden_states(self, model, inputs):
        return model(**inputs).last_hidden_state


COMPONENTS = {"bert": BertBackbone}
