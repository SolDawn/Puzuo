"""Activation-aware scaling for constant MatMul weights before ORT block packing."""

from collections import defaultdict
from importlib import import_module

import torch


def search_scale(x, weight):
    # Search a per-input-channel rescaling against the original activations.
    # Limit the search cost on wide matrices, but scale every output channel.
    w = weight[:, :: max(1, weight.shape[1] // 256)]
    magnitude = x.abs().mean(0).clamp_min(1e-6)
    expected = x @ w
    best = torch.ones_like(magnitude)
    error = float("inf")
    for exponent in range(11):
        scale = magnitude.pow(exponent / 10)
        scale /= (scale.min() * scale.max()).sqrt()
        scaled = scale[:, None] * w
        blocks = torch.nn.functional.pad(scaled.T, (0, (-w.shape[0]) % 32)).reshape(
            w.shape[1], -1, 32
        )
        step = blocks.abs().amax(-1, keepdim=True).clamp_min(1e-8) / 7
        approx = (
            ((blocks / step).round().clamp(-7, 7) * step).flatten(1)[:, : w.shape[0]].T
        )
        cost = float((expected - (x / scale) @ approx).square().mean())
        if cost < error:
            best, error = scale, cost
    return best


def rescale(graph, inputs, excluded):
    onnx = import_module("onnx")
    ort = import_module("onnxruntime")
    arrays = onnx.numpy_helper
    weights = {w.name: w for w in graph.graph.initializer}
    nodes = [
        n
        for n in graph.graph.node
        if n.op_type == "MatMul" and n.input[1] in weights and n.name not in excluded
    ]
    if not nodes:
        raise ValueError("AWQ found no eligible MatMul nodes")
    names = list(dict.fromkeys(n.input[0] for n in nodes))
    graph.graph.output.extend(
        onnx.helper.make_empty_tensor_value_info(name) for name in names
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(
        graph.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    del graph.graph.output[-len(names) :]
    samples: dict[str, list] = defaultdict(list)
    for item in inputs[:16]:
        for name, value in zip(names, session.run(names, item), strict=True):
            matrix = torch.from_numpy(value).reshape(-1, value.shape[-1])
            samples[name].append(matrix[:: max(1, len(matrix) // 8)][:8].clone())
    del session
    selected = {n.name for n in nodes}
    updated = []
    unused = set()
    for index, node in enumerate(graph.graph.node):
        if node.name in selected:
            source, key = node.input
            weight = torch.from_numpy(arrays.to_array(weights[key]).copy())
            scale = search_scale(torch.cat(samples[source]), weight)
            prefix = f"puzuo_awq_{index}"
            graph.graph.initializer.extend(
                [
                    arrays.from_array(scale.numpy(), prefix + "_scale"),
                    arrays.from_array(
                        (weight * scale[:, None]).numpy(), prefix + "_weight"
                    ),
                ]
            )
            updated.append(
                onnx.helper.make_node(
                    "Div", [source, prefix + "_scale"], [prefix + "_input"], name=prefix
                )
            )
            node.input[0], node.input[1] = prefix + "_input", prefix + "_weight"
            unused.add(key)
        updated.append(node)
    del graph.graph.node[:]
    graph.graph.node.extend(updated)
    for key in unused - {value for node in updated for value in node.input}:
        graph.graph.initializer.remove(weights[key])
