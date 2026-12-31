"""Frozen Qwen3.5 visual tower with optional native text decoder integration."""

import json
from pathlib import Path


def vision_weights(directory):
    from safetensors import safe_open

    prefix = "model.visual."
    values = {}
    for path in sorted(Path(directory).glob("*.safetensors")):
        with safe_open(path, framework="pt", device="cpu") as f:
            for name in f.keys():
                if name.startswith(prefix):
                    values[name[len(prefix) :]] = f.get_tensor(name)
    if not values:
        raise ValueError(
            "expected model.visual.* weights from a complete Qwen3.5 checkpoint"
        )
    return values


class QwenVision:
    """Qwen3.5 image tokens after the pretrained patch merger, or native image and prompt with M-RoPE."""

    interface_version = 1
    modality = "image"
    native_backbone = "qwen3_5_text"
    checkpoint_family = "qwen3_5"
    size_multiple = 32
    parameters = {}

    def profile(self, directory, options, transform):
        path = Path(directory)
        cfg = json.loads((path / "config.json").read_bytes())
        if cfg.get("model_type") != "qwen3_5" or not cfg.get("vision_config"):
            raise ValueError(
                "select a full Qwen3.5 checkpoint with vision_config and visual weights"
            )
        vis = cfg["vision_config"]
        size = transform["options"].get("size")
        step = vis["patch_size"] * vis["spatial_merge_size"]
        if not size or size % step:
            raise ValueError(
                f"transform.size must be divisible by {step} for this patch merger"
            )
        pre = json.loads((path / "preprocessor_config.json").read_bytes())
        if vis.get("in_channels", 3) != 3 or any(
            vis[k] != pre[p]
            for k, p in (
                ("patch_size", "patch_size"),
                ("spatial_merge_size", "merge_size"),
                ("temporal_patch_size", "temporal_patch_size"),
            )
        ):
            raise ValueError(
                "image processor and vision_config have incompatible patch settings"
            )
        if not all(len(pre[k]) == 3 for k in ("image_mean", "image_std")) or not all(
            s > 0 for s in pre["image_std"]
        ):
            raise ValueError(
                "expected three image means and three positive standard deviations"
            )
        return dict(
            context_tokens=2,
            width=vis["out_hidden_size"],
            tokens=(size // step) ** 2,
            vision=vis,
            mean=pre["image_mean"],
            std=pre["image_std"],
            start=cfg["vision_start_token_id"],
            end=cfg["vision_end_token_id"],
        )

    def build(self, profile):
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
        from transformers.models.qwen3_5.configuration_qwen3_5 import (
            Qwen3_5VisionConfig,
        )

        config = Qwen3_5VisionConfig(**profile["vision"])
        config._attn_implementation = "sdpa"
        return Qwen3_5VisionModel(config)

    def load(self, path, profile, device, exported):
        import torch
        from accelerate import init_empty_weights

        with init_empty_weights(include_buffers=False):
            model = self.build(profile)
        if exported:
            from safetensors.torch import load_file

            state = load_file(str(path / "model.safetensors"))
        else:
            state = vision_weights(path)
        # Cast weights only. Qwen's nonpersistent rotary frequencies stay in fp32.
        dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
        state = {k: v.to(device=device, dtype=dtype) for k, v in state.items()}
        model.load_state_dict(state, strict=True, assign=True)
        return model.to(device=device).eval().requires_grad_(False)

    def save(self, model, directory):
        from safetensors.torch import save_model

        save_model(model, str(directory / "model.safetensors"))

    def encode(self, model, values, profile):
        import torch
        from puzuo.media import FeatureStream

        cfg = model.config
        p, m, t = cfg.patch_size, cfg.spatial_merge_size, cfg.temporal_patch_size
        b, c, h, w = values.shape
        rows, cols = h // p // m, w // p // m
        device = next(model.parameters()).device
        # Match the fused RGB rescale used by the checkpoint's processor before casting to BF16.
        x = values.to(device, dtype=torch.float32)
        mean = x.new_tensor(profile["mean"])[None, :, None, None] * 255
        std = x.new_tensor(profile["std"])[None, :, None, None] * 255
        x = (x - mean) / std
        patches = x.view(b, c, rows, m, p, cols, m, p).permute(0, 2, 5, 3, 6, 1, 4, 7)
        patches = (
            patches.unsqueeze(-3)
            .expand(-1, -1, -1, -1, -1, -1, t, -1, -1)
            .reshape(-1, c * t * p * p)
        )
        grid = torch.tensor([[1, rows * m, cols * m]] * b, device=device)
        with torch.no_grad():
            tokens = model(
                patches.to(model.dtype), grid_thw=grid
            ).pooler_output.reshape(b, rows * cols, -1)
        idx = torch.arange(rows * cols, device=device)
        positions = torch.stack(
            (torch.zeros_like(idx), idx // cols, idx % cols), -1
        ).expand(b, -1, -1)
        return FeatureStream(
            tokens.float(),
            torch.ones(tokens.shape[:2], device=device, dtype=torch.bool),
            "image",
            positions,
            {"grid_thw": grid},
        )

    def integrate(self, model, image, ids, mask, profile):
        """Place one visual span first, then continue text coordinates after its largest axis."""
        import torch
        from puzuo.media import FeatureStream

        if ids.device.type == "cpu":
            from puzuo.core.backbones import backbone_adapter

            adapter = backbone_adapter(model.config.model_type)
            adapter.prepare_native(model)
        b, n = image.mask.shape
        delimiters = ids.new_tensor([profile["start"], profile["end"]]).expand(b, -1)
        text = model.get_input_embeddings()(torch.cat((delimiters, ids), dim=1))
        embeds = torch.cat(
            (text[:, :1], image.tokens.to(text.dtype), text[:, 1:]), dim=1
        )
        valid = torch.cat((mask.new_ones((b, n + 2)), mask), 1)
        pos = image.positions + 1
        rest = (
            pos.amax((1, 2))[:, None, None]
            + 1
            + torch.arange(ids.size(1) + 1, device=ids.device)[None, :, None]
        )
        coords = torch.cat(
            (pos.new_zeros((b, 1, 3)), pos, rest.expand(-1, -1, 3)), 1
        ).masked_fill(~valid[..., None], 0)
        hidden = model(
            inputs_embeds=embeds,
            attention_mask=valid,
            position_ids=coords.permute(2, 0, 1),
            use_cache=False,
        ).last_hidden_state
        return FeatureStream(
            hidden.float(), valid, "image-text", coords, image.metadata
        )


COMPONENTS = {"qwen3_5-vision": QwenVision}
