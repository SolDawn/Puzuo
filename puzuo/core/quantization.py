"""Weight-only INT8 export using the Transformers torchao safetensors format."""


def int8_config():
    try:
        from transformers import TorchAoConfig
        from torchao.quantization import Int8WeightOnlyConfig

        return TorchAoConfig(Int8WeightOnlyConfig(version=2, set_inductor_config=False))
    except (
        ImportError,
        OSError,
        AttributeError,
        TypeError,
        ValueError,
        RuntimeError,
    ) as exc:
        raise RuntimeError(
            "INT8 export requires compatible torch, torchao and transformers installations. "
            "Install the project dependencies with `pip install -e .` in the repository root. "
            f"Unable to initialize the INT8 configuration: {exc}"
        ) from exc


def quantize_backbone(model, device, config):
    # Reconstruct the headless decoder from the already merged weights. Staging
    # them on CPU avoids keeping two complete copies on the export GPU.
    return (
        type(model)
        .from_pretrained(
            None,
            config=model.config,
            state_dict=model.cpu().state_dict(),
            dtype=model.dtype,
            quantization_config=config,
            device_map={"": str(device)},
            attn_implementation="sdpa",
        )
        .eval()
    )
