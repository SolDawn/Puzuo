"""Local token tables for frozen embedding streams, with no encoder layers."""

import json
from pathlib import Path
from types import SimpleNamespace

from puzuo.core.backbones import TransformersBackbone


class TokenTable(TransformersBackbone):
    interface_version = 1
    embedding_only = True
    model_types = ("token_table",)
    attention_modes = ("causal",)
    lora_target_modules = ()

    def config(self, checkpoint):
        data = json.loads(
            (Path(checkpoint) / "config.json").read_text(encoding="utf-8")
        )
        if any(
            type(data.get(k)) is not int or data[k] <= 0
            for k in ("hidden_size", "vocab_size")
        ):
            raise ValueError("invalid token table dimensions")
        return SimpleNamespace(
            model_type="token_table",
            hidden_size=data["hidden_size"],
            vocab_size=data["vocab_size"],
            num_hidden_layers=0,
            is_encoder_decoder=False,
            tie_word_embeddings=False,
            transformers_version=data.get("transformers_version"),
            source_model_type=data.get("source_model_type"),
        )

    def meta_model(self, config):
        from torch import nn

        class Table(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = config
                self.embed_tokens = nn.Embedding(
                    config.vocab_size, config.hidden_size, device="meta"
                )

            def get_input_embeddings(self):
                return self.embed_tokens

            def get_output_embeddings(self):
                return None

            def save_pretrained(self, directory, **kwargs):
                from safetensors.torch import save_file

                directory = Path(directory)
                directory.mkdir(exist_ok=True, parents=True)
                save_file(self.state_dict(), directory / "model.safetensors")
                (directory / "config.json").write_text(
                    json.dumps(vars(self.config), indent=2) + "\n", encoding="utf-8"
                )

        return Table()

    def load(self, base, device, config, label_ids, attn_implementation):
        from safetensors.torch import load_file

        if label_ids is not None:
            raise ValueError("a token table cannot initialize a language model head")
        config._attn_implementation = attn_implementation
        model = self.meta_model(config)
        state = load_file(Path(base) / "model.safetensors", device=str(device))
        model.load_state_dict(state, assign=True)
        return model.requires_grad_(False)


COMPONENTS = {"token_table": TokenTable}
