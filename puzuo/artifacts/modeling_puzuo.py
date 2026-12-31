"""Standalone classifier shipped with HF bundles. Only PyTorch and Transformers required."""

import torch
from torch import nn
from transformers import AutoModel, PreTrainedModel
from transformers.modeling_outputs import SequenceClassifierOutput


def make_layer(layer):
    kind, args = layer
    return {
        "Linear": nn.Linear,
        "LayerNorm": nn.LayerNorm,
        "RMSNorm": nn.RMSNorm,
        "GELU": nn.GELU,
        "Dropout": nn.Dropout,
    }[kind](**args)


def classify(model, head, mode, readout, ids, mask, prefix_lengths=None, anchors=None):
    # Pass explicit visibility to both eager Transformers and the ONNX tracer.
    pos = torch.arange(ids.shape[1], device=ids.device)
    valid = mask[:, None, None, :].bool()
    if mode == "causal":
        visible = valid & (pos[None, :] <= pos[:, None])
    elif mode == "bidirectional":
        visible = valid.expand(-1, 1, mask.shape[1], -1)
    elif mode in ("prefix", "blocks"):
        if prefix_lengths is None:
            raise ValueError(
                "prefix_lengths is required for prefix and blocks attention"
            )
        material = pos[None, :] < prefix_lengths[:, None]
        questions = valid
        if mode == "prefix":
            questions = valid & (pos[None, :] <= pos[:, None])
        is_material = material[:, None, :, None]
        visible = (is_material & material[:, None, None, :] & valid) | (
            ~is_material & questions
        )
    else:
        raise ValueError("unsupported attention mode")
    dtype = model.get_input_embeddings().weight.dtype
    additive = torch.zeros_like(visible, dtype=dtype).masked_fill(
        ~visible, torch.finfo(dtype).min
    )
    hidden = model(
        input_ids=ids, attention_mask=additive, return_dict=True
    ).last_hidden_state
    lengths = mask.sum(1, keepdim=True)
    if readout == "question-mean":
        x = (hidden.float() * mask.unsqueeze(-1)).sum(1) / lengths
    elif readout == "question-anchor":
        if anchors is None:
            raise ValueError(
                "anchors must contain [batch index, token position] for each question"
            )
        index = anchors[:, 0] * ids.size(1) + anchors[:, 1]
        x = hidden.flatten(0, 1).index_select(0, index)
    else:
        x = hidden.gather(
            1, (lengths - 1).unsqueeze(-1).expand(-1, 1, hidden.size(-1))
        ).squeeze(1)
    return head(x.to(hidden.dtype))


class PuzuoClassifier(PreTrainedModel):
    base_model_prefix = "backbone"
    _supports_sdpa = True

    def __init__(self, config):
        super().__init__(config)
        kwargs = (
            {"add_pooling_layer": False}
            if config.model_type in ("bert", "roberta", "xlm-roberta")
            else {}
        )
        self.backbone = AutoModel.from_config(config, trust_remote_code=False, **kwargs)
        self.head = nn.Sequential(*(make_layer(s) for s in config.puzuo_layers))
        self.post_init()

    def forward(
        self, input_ids, attention_mask, prefix_lengths=None, anchors=None, **kwargs
    ):
        logits = classify(
            self.backbone,
            self.head,
            self.config.puzuo_attention,
            self.config.puzuo_readout,
            input_ids,
            attention_mask,
            prefix_lengths,
            anchors,
        )
        return SequenceClassifierOutput(logits=logits)
