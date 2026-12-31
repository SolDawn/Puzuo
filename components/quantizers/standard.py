class Int8:
    """TorchAO weight-only INT8 deployment."""

    interface_version = 1
    cpu_shard_restore = True

    def preflight(self, options):
        from puzuo.core.quantization import int8_config

        int8_config()

    def validate_checkpoint(self, metadata, stored, options):
        if (
            not isinstance(stored, dict)
            or stored.get("quant_method") != "torchao"
            or stored.get("quant_type", {}).get("default", {}).get("_type")
            != "Int8WeightOnlyConfig"
        ):
            raise ValueError(
                "INT8 export metadata differs from the backbone quantization configuration"
            )

    def quantize(self, model, device, options):
        from puzuo.core.quantization import quantize_backbone, int8_config

        return quantize_backbone(model, device, int8_config())


class BF16:
    """Cast the merged backbone to BF16, retaining full precision in the decision head."""

    interface_version = 1
    cpu_shard_restore = True

    def validate_checkpoint(self, metadata, stored, options):
        if stored or metadata.get("puzuo_backbone_dtype") != "bfloat16":
            raise ValueError("expected a BF16 deployment backbone")

    def quantize(self, model, device, options):
        return model.bfloat16().to(device).eval()


class FP16:
    """Store the backbone in half precision while keeping the decision head in FP32."""

    interface_version = 1
    cpu_shard_restore = True

    def validate_checkpoint(self, metadata, stored, options):
        if stored or metadata.get("puzuo_backbone_dtype") != "float16":
            raise ValueError("expected a FP16 backbone")

    def quantize(self, model, device, options):
        return model.half().to(device).eval()


COMPONENTS = {"int8": Int8, "bf16": BF16, "fp16": FP16}
