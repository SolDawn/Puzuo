"""Optional tensor-in/logits-out artifacts for Transformers and ONNX Runtime."""

from copy import deepcopy
from importlib import import_module

import torch
from torch import nn

from .deployment import write_json


def layers(module):
    from ..core.structure import FeatureGraph

    if isinstance(module, FeatureGraph):
        yield from layers(module.projector)
        yield from layers(module.head)
    elif type(module) is nn.Sequential:
        for layer in module:
            yield from layers(layer)
    else:
        yield module


def layer_config(layer):
    args: dict
    if type(layer) is nn.Linear:
        args = dict(
            in_features=layer.in_features,
            out_features=layer.out_features,
            bias=layer.bias is not None,
        )
    elif type(layer) in (nn.LayerNorm, nn.RMSNorm):
        args = dict(normalized_shape=list(layer.normalized_shape), eps=layer.eps)
    elif type(layer) is nn.GELU:
        args = dict(approximate=layer.approximate)
    elif type(layer) is nn.Dropout:
        args = dict(p=layer.p)
    else:
        raise ValueError(
            f"Unsupported portable layer {type(layer).__name__}. Use merged."
        )
    return [type(layer).__name__, args]


class Classifier(nn.Module):
    def __init__(self, artifact, spec):
        super().__init__()
        self.model = artifact.backbone.float()
        self.model.config.use_cache = False
        self.head = nn.Sequential(*layers(artifact.head)).float()
        self.schema = [layer_config(x) for x in self.head]
        self.mode = spec["attention"]
        self.readout = spec["readout"]
        self.inputs = ["input_ids", "attention_mask"]
        if self.mode in ("prefix", "blocks"):
            self.inputs.append("prefix_lengths")
        if self.readout == "question-anchor":
            self.inputs.append("anchors")

    def forward(self, input_ids, attention_mask, *extra):
        from .modeling_puzuo import classify

        return classify(
            self.model,
            self.head,
            self.mode,
            self.readout,
            input_ids,
            attention_mask,
            **dict(zip(self.inputs[2:], extra, strict=True)),
        )


def native_hf(module, artifact, folder):
    from accelerate import init_empty_weights  # type: ignore[import-untyped]
    from transformers import AutoModelForSequenceClassification
    from . import modeling_puzuo
    from shutil import copyfile

    config = deepcopy(module.model.config)
    config.num_labels = module.head[-1].out_features
    config.pad_token_id = artifact.prompt.tokenizer.pad_token_id
    config.auto_map = {}
    direct = (
        module.mode == "causal"
        and module.readout == "question-last"
        and len(module.head) == 1
        and module.head[0].bias is None
        and config.pad_token_id is not None
    )
    if direct:
        with init_empty_weights():
            model = AutoModelForSequenceClassification.from_config(
                config, trust_remote_code=False
            )
        model.model = module.model
        model.score = module.head[0]
    else:
        config.puzuo_attention = module.mode
        config.puzuo_readout = module.readout
        config.puzuo_layers = module.schema
        config.auto_map = {
            "AutoModelForSequenceClassification": "modeling_puzuo.PuzuoClassifier"
        }
        with init_empty_weights():
            model = modeling_puzuo.PuzuoClassifier(config)
        model.backbone = module.model
        model.head = module.head
        copyfile(modeling_puzuo.__file__, folder / "modeling_puzuo.py")
    model.eval().save_pretrained(folder)
    artifact.prompt.tokenizer.save_pretrained(folder)


def runtime(folder, target):
    if target == "hf":
        from transformers import AutoModelForSequenceClassification, AutoConfig
        from .modeling_puzuo import PuzuoClassifier

        config = AutoConfig.from_pretrained(
            folder, local_files_only=True, trust_remote_code=False
        )
        if getattr(config, "puzuo_layers", None):
            model = PuzuoClassifier.from_pretrained(
                folder,
                config=config,
                local_files_only=True,
                use_kernels=False,
                dtype=torch.float32,
                attn_implementation="eager",
            ).eval()
        else:
            model = AutoModelForSequenceClassification.from_pretrained(
                folder,
                local_files_only=True,
                use_kernels=False,
                trust_remote_code=False,
                dtype=torch.float32,
            ).eval()

        def predict(**inputs):
            return model(**inputs).logits
    else:
        ort = import_module("onnxruntime")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        session = ort.InferenceSession(
            str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )
        shape = session.get_inputs()[0].shape

        def predict(**inputs):
            data = {k: v.long().numpy() for k, v in inputs.items()}
            if isinstance(shape[1], int):
                rows = []
                for i in range(len(data["input_ids"])):
                    line = fixed_input(
                        {key: value[i : i + 1] for key, value in data.items()}, shape[1]
                    )
                    rows.append(torch.from_numpy(session.run(None, line)[0]).float())
                return torch.cat(rows)
            return torch.from_numpy(session.run(None, data)[0]).float()

    return predict


def scoring(predict, header):
    """Adapters consume the original batch layout and return unsliced CPU logits."""
    if not callable(predict):
        raise ValueError("load_logits must return a callable")
    width = max(i for indices in header["head_rows"].values() for i in indices) + 1

    @torch.inference_mode()
    def batch(inputs, features):
        ids, mask, _, counts, targets, rows, prefixes, anchors = inputs
        kwargs = dict(input_ids=ids, attention_mask=mask.long())
        if header["attention"] in ("prefix", "blocks"):
            kwargs["prefix_lengths"] = prefixes
        if header["readout"] == "question-anchor":
            kwargs["anchors"] = anchors
        logits = predict(**kwargs)
        if (
            not isinstance(logits, torch.Tensor)
            or logits.shape != (len(counts), width)
            or not logits.is_floating_point()
            or not torch.isfinite(logits).all()
        ):
            raise ValueError(
                f"export verification requires finite floating logits of shape [{len(counts)}, {width}]"
            )
        logits = logits.float().cpu()
        return (
            logits.gather(1, rows)
            if rows is not None
            else logits[:, : targets.shape[1]],
            counts,
            targets,
        )

    return batch


def calibration_inputs(checkpoint, definition, base, code):
    from ..core.catalog import using_components
    from ..data.prepared import read_prepared
    from ..runs.snapshot import run_split

    if "calibration" not in definition["data"]:
        raise ValueError("GPTQ/AWQ require a local data.calibration split")
    with using_components(code):
        path = run_split(
            checkpoint.parent.parent,
            definition,
            "calibration",
            evaluation=True,
            base=base,
        )
        _, rows = read_prepared(path, expected=definition["prepared_header"])
        records = rows.__getitems__(range(min(128, len(rows))))
    return [
        {
            "input_ids": torch.tensor([r["input_ids"]]).numpy(),
            **(
                {"prefix_lengths": torch.tensor([r["prefix_length"]]).numpy()}
                if definition["decision"]["attention"] in ("prefix", "blocks")
                else {}
            ),
            "attention_mask": torch.ones(
                (1, len(r["input_ids"])), dtype=torch.long
            ).numpy(),
        }
        for r in records
    ]


def quantize(path, precision, exclude, inputs):
    onnx = import_module("onnx")
    graph = onnx.load(str(path))
    nodes = [
        n.name
        for n in graph.graph.node
        if any(pattern in n.name for pattern in exclude)
    ]
    if exclude and not nodes:
        raise ValueError(f"export.exclude did not match ONNX node names: {exclude}")
    if precision == "fp16":
        module = import_module("onnxruntime.transformers.float16")
        model = module.convert_float_to_float16(
            graph, keep_io_types=True, node_block_list=nodes
        )
    elif precision == "int8":
        q = import_module("onnxruntime.quantization")
        q.quantize_dynamic(
            graph,
            str(path),
            op_types_to_quantize=["MatMul"],
            nodes_to_exclude=nodes,
            weight_type=q.QuantType.QInt8,
        )
        return
    elif precision == "gptq":
        q = import_module("onnxruntime.quantization.neural_compressor.weight_only")
        # Explicit fp32 entries keep exclusions intact even on ORT versions whose
        # MatMulNBitsQuantizer forwards nodes_to_exclude only to RTN.
        config = {name: "fp32" for name in nodes}
        model = q.gptq_quantize(
            graph,
            dataloader=((sample, None) for sample in inputs),
            weight_config=config,
            scheme="sym",
            group_size=32,
            n_samples=-1,
        ).model
    elif precision in ("int4", "awq"):
        if precision == "awq":
            from .awq import rescale

            rescale(graph, inputs, nodes)
        q = import_module("onnxruntime.quantization.matmul_nbits_quantizer")
        worker = q.MatMulNBitsQuantizer(
            graph,
            block_size=32,
            is_symmetric=True,
            nodes_to_exclude=nodes,
        )
        worker.process()
        model = worker.model.model
    else:
        raise ValueError(f"unsupported ONNX precision: {precision}")
    onnx.save(model, str(path))


def build_classifier(context):
    from ..inference import DecisionModel
    from .formats import check_classifier

    spec = context.definition["decision"]
    check_classifier(
        spec, spec["components"]["backbone"]["profile"]["model_type"], context.name
    )
    artifact = DecisionModel(
        context.native, device="cpu", attention_backend="sdpa", trust_export_code=True
    )
    model = Classifier(artifact, spec).eval()
    model.model.set_attn_implementation("eager")
    return model, artifact


class OnnxRMSNorm(nn.Module):
    """Use opset 18 primitives for the one-dimensional RMSNorm projector."""

    def __init__(self, layer):
        super().__init__()
        self.weight = layer.weight
        self.eps = (
            layer.eps if layer.eps is not None else torch.finfo(torch.float32).eps
        )

    def forward(self, x):
        scale = torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)
        return x * scale * self.weight


def convert(context):
    definition, target, folder = context.definition, context.name, context.output
    config = definition["training"]
    model, artifact = build_classifier(context)
    precision = config.get("export_precision", "fp32") if target == "onnx" else "fp32"
    dynamic = target != "onnx" or config.get("export_dynamic_axes", True)
    length = 8 if dynamic else config.get("export_sequence_length", 512)
    exclude = config.get(
        "export_exclude", ["/head/"] if precision in ("int4", "awq", "gptq") else []
    )
    pad = artifact.prompt.tokenizer.pad_token_id

    def probe(n, size):
        ids = torch.full((n, size), 2 if pad == 1 else 1, dtype=torch.long)
        mask = torch.ones_like(ids)
        if n > 1:
            mask[0, -2:] = 0
            ids[0, -2:] = pad or 0
        inputs = dict(input_ids=ids, attention_mask=mask)
        if "prefix_lengths" in model.inputs:
            inputs["prefix_lengths"] = mask.sum(1) // 2
        if "anchors" in model.inputs:
            inputs["anchors"] = torch.stack([torch.arange(n), mask.sum(1) - 1], dim=1)
        return inputs

    if target == "hf":
        native_hf(model, artifact, folder)
    else:
        for index, layer in enumerate(model.head):
            if isinstance(layer, nn.RMSNorm):
                model.head[index] = OnnxRMSNorm(layer).eval()
        path = folder / "model.onnx"
        axes = {
            key: {0: "batch", 1: "tokens"} for key in ("input_ids", "attention_mask")
        }
        if "prefix_lengths" in model.inputs:
            axes["prefix_lengths"] = {0: "batch"}
        if "anchors" in model.inputs:
            axes["anchors"] = {0: "questions"}
        axes["logits"] = {0: "questions" if "anchors" in model.inputs else "batch"}
        torch.onnx.export(
            model,
            tuple(probe(1, length).values()),
            str(path),
            input_names=model.inputs,
            output_names=["logits"],
            opset_version=18,
            dynamo=False,
            dynamic_axes=axes if dynamic else None,
        )
        if precision != "fp32":
            inputs = (
                calibration_inputs(
                    context.checkpoint, definition, context.base, context.components
                )
                if precision in ("awq", "gptq")
                else []
            )
            if not dynamic:
                inputs = [fixed_input(r, length) for r in inputs]
            quantize(path, precision, exclude, inputs)
    predict = runtime(folder, target)
    errors = []
    with torch.no_grad():
        for n, size in [(1, 8), (2, 11)] if dynamic else [(1, length)]:
            inputs = probe(n, size)
            actual = predict(**inputs)
            expected = model(*inputs.values())
            if (
                actual.shape != expected.shape
                or not torch.isfinite(actual).all()
                or not torch.isfinite(expected).all()
            ):
                raise ValueError(f"{target} returned invalid logits")
            drift = float((expected - actual).abs().max())
            if precision == "fp32" and drift > 1e-3:
                raise ValueError(f"{target} logit drift {drift} exceeds 0.001")
            errors.append(drift)
    write_json(
        folder / "interface.json",
        {
            "inputs": model.inputs,
            "attention": model.mode,
            "readout": model.readout,
            "requires_custom_code": (folder / "modeling_puzuo.py").exists(),
            "padding": "right",
            "output": "logits",
            "rows": definition["prepared_header"]["head_rows"],
            "precision": precision,
            "shape": ["batch", "tokens"] if dynamic else [1, length],
            "excluded": exclude,
            "probe_max_logit_error": max(errors),
        },
    )


def fixed_input(inputs, length):
    import numpy as np

    pad = length - inputs["input_ids"].shape[1]
    if pad < 0:
        raise ValueError(
            "ONNX input exceeds export.sequence_length. Increase it or enable dynamic_axes."
        )
    return {
        k: np.pad(v, ((0, 0), (0, pad))) if k in ("input_ids", "attention_mask") else v
        for k, v in inputs.items()
    }
