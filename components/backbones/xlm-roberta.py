from puzuo.core.backbones import TransformersBackbone


class Encoder(TransformersBackbone):
    """Bidirectional xlm-roberta encoder with explicit token visibility."""

    interface_version = 1
    prompt_defaults = {"score_anchor": "</s>", "joint": None}
    model_types = ("xlm-roberta",)
    is_encoder = True
    attention_modes = ("bidirectional", "prefix", "blocks")
    lora_target_modules = (
        "query",
        "key",
        "value",
        "intermediate.dense",
        "output.dense",
    )

    def token_limit(self, config):
        # Absolute positions start at padding_idx + 1 for the first valid token.
        return config.max_position_embeddings - (config.pad_token_id or 0) - 1

    def checkpoint_load_options(self, base, label_ids):
        return {"add_pooling_layer": False}

    def hidden_states(self, model, inputs):
        return model(**inputs).last_hidden_state


COMPONENTS = {"xlm-roberta": Encoder}
