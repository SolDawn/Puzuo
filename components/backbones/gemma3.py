import json
from pathlib import Path

from puzuo.core.backbones import SlidingWindowBackbone


class Gemma3Backbone(SlidingWindowBackbone):
    interface_version = 1
    prompt_defaults = {"score_anchor": "<eos>", "joint": None}
    model_types = ("gemma3", "gemma3_text")
    description = "Transformers adapter for gemma3, gemma3_text."

    def config(self, checkpoint):
        return super().config(checkpoint).get_text_config()

    def checkpoint_load_options(self, base, label_ids):
        metadata = json.loads((Path(base) / "config.json").read_text(encoding="utf-8"))
        if metadata["model_type"] != "gemma3":
            return {}
        # Load just the text weights from the multimodal checkpoint.
        language_model = r"^(?:model\.)?language_model\."
        if label_ids is not None:
            return {"key_mapping": {language_model: ""}}
        return {"key_mapping": {language_model + r"(?:model\.)?": ""}}


COMPONENTS = {"gemma3": Gemma3Backbone, "gemma3_text": Gemma3Backbone}
