class Merged:
    """Save a standalone model with merged weights and integrity fingerprints."""

    interface_version = 1
    label = "Puzuo"

    def save(self, save_merged, arguments, options):
        return save_merged(**arguments)


class Sharded:
    """Save a portable deployment with a customizable maximum safetensors shard size."""

    interface_version = 1
    parameters = {
        "max_shard_bytes": {"type": "integer", "minimum": 1024, "default": 1000000000}
    }

    def save(self, save_merged, arguments, options):
        return save_merged(**arguments, max_shard_size=options["max_shard_bytes"])


class Adapter:
    """Publish unmerged PEFT weights and the decision head for the original backbone."""

    interface_version = 1
    export_kind = "checkpoint"
    label = "PEFT Adapter"
    instructions = "Load adapter_model.safetensors with PEFT and the original backbone in base.json. The separate decision head requires Puzuo."

    def save_checkpoint(self, context, options):
        from puzuo.artifacts.delivery import adapter_only

        adapter_only(context.checkpoint, context.output, context.definition)


class HuggingFace:
    """Export a Transformers sequence classifier with a tensor input contract."""

    interface_version = 1
    export_kind = "portable"
    label = "Hugging Face"
    classifier = True
    instructions = "Consult hf/interface.json before loading. Classifiers with modeling_puzuo.py require reviewing that file and explicitly enabling trust_remote_code=True."

    def convert(self, context, options):
        from puzuo.artifacts.portable import convert

        convert(context)

    def load_logits(self, folder, options):
        from puzuo.artifacts.portable import runtime

        return runtime(folder, "hf")


class Onnx:
    """Export a tensor classifier for ONNX Runtime with optional quantization."""

    interface_version = 1
    export_kind = "portable"
    label = "ONNX"
    classifier = True
    instructions = (
        "Use ONNX Runtime with onnx/model.onnx and the inputs in onnx/interface.json."
    )
    requirements = ("onnxruntime",)

    def validate_plan(self, spec, training, options):
        if spec["readout"] == "question-anchor" and (
            not training.get("export_dynamic_axes", True)
            or training.get("export_precision") in ("awq", "gptq")
        ):
            raise ValueError("question-anchor needs dynamic ONNX axes without AWQ/GPTQ")

    def preflight(self, definition, options):
        from puzuo.recipe.controls import check_precision

        config = definition["training"]
        check_precision(config)
        if (
            config.get("export_precision") in ("awq", "gptq")
            and "calibration" not in definition["data"]
        ):
            raise ValueError("GPTQ/AWQ require a local data.calibration split")
        from importlib import import_module

        try:
            for package in ("onnx", "onnxruntime"):
                import_module(package)
        except (ImportError, OSError) as exc:
            raise RuntimeError(
                f"ONNX export needs {package}. Install the ONNX extra with pip install 'puzuo[onnx]'. {exc}"
            ) from exc

    def convert(self, context, options):
        from puzuo.artifacts.portable import convert

        convert(context)

    def load_logits(self, folder, options):
        from puzuo.artifacts.portable import runtime

        return runtime(folder, "onnx")


COMPONENTS = {
    "merged": Merged,
    "sharded": Sharded,
    "adapter": Adapter,
    "hf": HuggingFace,
    "onnx": Onnx,
}
