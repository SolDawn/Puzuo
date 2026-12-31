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
            use_kernels=False,
            dtype=model.dtype,
            quantization_config=config,
            device_map={"": str(device)},
            attn_implementation="sdpa",
        )
        .eval()
    )


def export_folder(requested):
    from .catalog import component_name

    return "export-" + component_name(requested) if requested else "export"


def for_export(code, requested):
    """Explicit overrides are resolved in the exporting project, defaults from the run."""
    from ..recipe.model_directory import Selection
    from .catalog import active_component_dir, instantiate

    code = dict(code)
    selected = next(
        (c for (group, _), c in code.items() if group == "quantizers"), None
    )
    if requested and (selected is None or requested != selected.name):
        if selected:
            del code["quantizers", selected.name]
        Selection(active_component_dir(), {}, code, {}).python(
            requested, "quantizers", "--quantization"
        )
        selected = code["quantizers", requested]
    if not selected:
        return code, None, None, {}
    factory = instantiate(selected)
    options = selected.options or {}
    if check := getattr(factory, "preflight", None):
        check(options)
    return code, selected.name, factory, options


def validate_precision(name, metadata, stored):
    from .catalog import selected_codes, instantiate, default_plugin

    if name is None and not stored:
        return
    selected = selected_codes("quantizers")
    if selected and (len(selected) != 1 or name != selected[0].name):
        raise ValueError("deployment quantization differs from the selected quantizer")
    if selected:
        factory, options = instantiate(selected[0]), selected[0].options or {}
    elif name == "int8":
        # Early v1 exports predate saved quantizer identities.
        factory, options = default_plugin("quantizers", "int8"), {}
    elif stored or name is not None:
        raise ValueError(
            "expected an unquantized backbone or a supported INT8 deployment export"
        )
    else:
        return
    if check := getattr(factory, "validate_checkpoint", None):
        check(metadata, stored, options)
    elif stored:
        raise ValueError(
            f"quantizers/{name} must validate its stored quantization configuration"
        )
