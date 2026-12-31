"""Model geometry and resource estimates without materializing backbone weights."""

from math import ceil
from collections import Counter

from .core.catalog import using_components, plugin
from .recipe.assembly import load_model_inputs, compile_recipe, require_assembly


def module_tree(module):
    """Collapse homogeneous repeated layers while preserving the exact counts."""
    rows = []

    def visit(name, node, depth):
        params = list(node.parameters())
        rows.append(
            {
                "name": name,
                "depth": depth,
                "class": type(node).__name__,
                "parameters": sum(p.numel() for p in params),
                "trainable": sum(p.numel() for p in params if p.requires_grad),
                "shapes": {
                    key: list(p.shape)
                    for key, p in node.named_parameters(recurse=False)
                },
            }
        )
        children = list(node.named_children())
        if (
            len(children) > 3
            and all(k.isdecimal() for k, _ in children)
            and len({type(v) for _, v in children}) == 1
        ):
            children = [(f"0 (first of {len(children)})", children[0][1])]
        for key, child in children:
            visit(key, child, depth + 1)

    visit("model", module, 0)
    return rows


def stages(backbone, head, extras, width, output):
    """Use the same constructed modules and widths as the training forward pass."""

    def stage(modules, inputs, out):
        params = {id(p): p for module in modules for p in module.parameters()}
        return {
            "input": inputs,
            "output": out,
            "parameters": sum(p.numel() for p in params.values()),
            "trainable": sum(p.numel() for p in params.values() if p.requires_grad),
        }

    result = {"backbone": stage([backbone], None, width)}
    for i, aux in enumerate(extras):
        result[f"aux.{i}"] = stage([aux], None, aux.config.hidden_size)
    widths = getattr(head, "widths", [width])
    if getattr(head, "fusion", None) is not None:
        result["fusion"] = stage(
            [head.align, head.fusion], head.input_widths, widths[0]
        )
    if net := getattr(head, "token_graph", None):
        for node in net.plan["nodes"]:
            key = node["id"]
            modules = [] if "share" in node else [net.stacks[net.indices[key]]]
            result[f"network.{key}"] = {
                **stage(
                    modules, [net.widths[i] for i in node["from"]], net.widths[key]
                ),
                "repeat": net.repeats[net.indices[key]],
            }
    for i, module in enumerate(getattr(head, "projector", ())):
        result[f"projector.{i}"] = stage(
            [module], head.projector_inputs[i], widths[i + 1]
        )
    if getattr(head, "task_scorers", None):
        for key, scorer in head.task_scorers.items():
            result[f"heads.{key}"] = stage(
                [scorer.module], widths[-1], scorer.output_rows
            )
    else:
        result["head"] = stage(
            [head.head if hasattr(head, "widths") else head], widths[-1], output
        )
    if hasattr(head, "decoder"):
        result["decoder"] = stage([head.decoder], output, output)
    return result


def gather_bytes(backbone, training, total):
    """Conservative FSDP2 working set for the root and two prefetched blocks."""
    names = set(getattr(backbone, "_no_split_modules", ()) or ())
    hybrid = set(getattr(backbone.config, "layer_types", None) or ()) - {
        "full_attention"
    }
    if training["choice_consistency_weight"] or (
        training["shared_prefix_training"] and hybrid
    ):
        return total * 4
    counts = []
    seen: set[int] = set()
    for layer in backbone.modules():
        if type(layer).__name__ not in names:
            continue
        params = {id(p): p.numel() for p in layer.parameters()}
        counts.append(sum(n for key, n in params.items() if key not in seen))
        seen.update(params)
    # Embeddings, final norms and the scoring graph belong to the root group.
    return 4 * (total - sum(counts) + sum(sorted(counts, reverse=True)[:2]))


def geometry(plan, training, *, sharded=False):
    import torch
    from .core.backbones import backbone_adapter
    from .core.heads import build_head, head_config

    adapter = backbone_adapter(plan.profile["model_type"])
    config = plan.backbone_config
    with torch.random.fork_rng(devices=[]), torch.device("meta"):
        backbone = adapter.meta_model(config)
        from .core.tuning import Lifecycle

        tuner = Lifecycle(training["backbone_tuning"])
        backbone = tuner.call("configure", backbone, training, plan.profile)
        injected = [
            name for name, m in backbone.named_modules() if hasattr(m, "lora_A")
        ]
        scorer = build_head(
            head_config(plan.spec),
            config.hidden_size,
            len(plan.template.row_ids),
            "meta",
        )
        head = scorer.module
        head.requires_grad_(training["trainable"] != "backbone")
        if rules := training.get("parameter_groups"):
            from .training.optimization import component_groups

            decider = torch.nn.ModuleDict({"backbone": backbone, "head": head})
            component_groups(
                [
                    {
                        "name": "model",
                        "lr": 0.0,
                        "params": [p for p in decider.parameters() if p.requires_grad],
                    }
                ],
                decider,
                rules,
            )
        model = torch.nn.ModuleDict({"backbone": backbone, "decision": head})
        from .core.backbones import resolve_backbone
        from .core.ensemble import encoders

        extras = []
        for item in encoders(plan.spec):
            cfg, profile = resolve_backbone(item["path"], plan.spec["attention"])
            extras.append(
                backbone_adapter(profile["model_type"])
                .meta_model(cfg)
                .requires_grad_(False)
            )
        from .core.media import streams
        from .core.catalog import implementation

        for stream in streams(plan.spec):
            codec = implementation("encoders", stream["media"]["name"])
            if callable(getattr(codec, "build", None)):
                extras.append(codec.build(stream["profile"]).requires_grad_(False))
        if extras:
            model["auxiliaries"] = torch.nn.ModuleList(extras)
    tree = module_tree(model)
    total = tree[0]["parameters"]
    trainable = tree[0]["trainable"]
    optimizer, options = plugin("optimizers", "adamw")
    state_bytes = getattr(optimizer, "state_bytes_per_parameter", None)
    full_precision = (
        sharded
        or getattr(tuner, "full_precision", False)
        or getattr(config, "puzuo_backbone_dtype", None) == "float32"
    )
    frozen_bytes = getattr(tuner, "frozen_parameter_bytes", 4 if full_precision else 2)
    auxiliary = sum(p.numel() for extra in extras for p in extra.parameters())
    auxiliary_bytes = sum(
        sum(p.numel() for p in extra.parameters())
        * (4 if getattr(extra.config, "puzuo_backbone_dtype", None) == "float32" else 2)
        for extra in extras
    )
    dense = 0
    if frozen_bytes < 1:
        # 4-bit loaders quantize linear kernels, leaving embeddings and norms dense.
        packed = {
            id(m.weight) for m in backbone.modules() if isinstance(m, torch.nn.Linear)
        }
        dense = sum(
            p.numel()
            for p in backbone.parameters()
            if not p.requires_grad and id(p) not in packed
        )
    return {
        "frozen_parameter_bytes": frozen_bytes,
        "frozen_bytes": ceil((total - trainable - auxiliary - dense) * frozen_bytes)
        + 4 * dense,
        "auxiliary_bytes": auxiliary_bytes,
        "gather_bytes": gather_bytes(backbone, training, total - auxiliary)
        if sharded
        else 0,
        "auxiliary_parameters": auxiliary,
        "optimizer_state_bytes": state_bytes(options) if state_bytes else 8,
        "parameters": total,
        "trainable": trainable,
        "frozen": total - trainable,
        "trainable_fraction": trainable / total,
        "injections": injected,
        "tree": tree,
        "stages": stages(
            backbone, head, extras, config.hidden_size, scorer.output_rows
        ),
        "head_parameters": sum(p.numel() for p in head.parameters()),
    }


def lengths(plan, path):
    from .data.prepare import training_records
    from .data.splits import split_data_options

    options = split_data_options(plan.data, plan.spec["deployment"], training=True)
    histogram: Counter[int] = Counter()
    stream_maxima = [0] * len(plan.template.network_inputs or ())
    records = views = 0
    tasks: Counter[str] = Counter()
    for _, rows in training_records(path, plan.template, options):
        records += 1
        views += len(rows)
        seen = set()
        for row in rows:
            for i, length in enumerate(row.get("stream_lengths", ())):
                stream_maxima[i] = max(stream_maxima[i], length)
            tasks[row["type"]] += 1
            if "joint_chunk" in row:
                if row["joint_chunk"] in seen:
                    continue
                seen.add(row["joint_chunk"])
            histogram[len(row["input_ids"]) + plan.template.media_tokens] += 1
    if not views:
        raise ValueError("data.train produced no questions")
    return {
        "inputs": sum(histogram.values()),
        "views": views,
        "records": records,
        "tasks": dict(tasks),
        **({"stream_maxima": stream_maxima} if stream_maxima else {}),
        **distribution(histogram),
    }


def distribution(histogram):
    count = sum(histogram.values())
    total = sum(n * k for k, n in histogram.items())
    result = {
        "total": total,
        "mean": total / max(1, count),
        "maximum": max(histogram, default=0),
    }
    seen = 0
    for length, frequency in sorted(histogram.items()):
        seen += frequency
        for pct in (50, 90, 95, 99):
            if seen * 100 >= count * pct:
                result.setdefault(f"p{pct}", length)
    return result


def graph_activation_bytes(network, lengths, stages, batch):
    """Estimate retained FP32 block outputs, including repeated and tied calls."""
    sizes = {}
    for entry, length in zip(network["inputs"], lengths, strict=True):
        sizes[entry["id"]] = length + entry.get("profile", {}).get("tokens", 0)
    elements = 0
    owners: dict[str, str] = {}
    for node in network["nodes"]:
        key = node["id"]
        block = owners[node["share"]] if "share" in node else node["block"]["name"]
        owners[key] = block
        inputs = [sizes[name] for name in node["from"]]
        length = (
            1 if block == "pool" else sum(inputs) if block == "stack" else inputs[0]
        )
        sizes[key] = length
        stage = stages["network." + key]
        elements += length * stage["output"] * stage["repeat"]
    return batch * elements * 4


def rank_memory(info, training, activations, world, strategy):
    sharded = strategy == "fsdp"
    offload = training.get("cpu_offload", False)
    zero = training.get("zero_stage", 2) if strategy == "deepspeed" else 0
    sharded = sharded or zero == 3
    weights = info["frozen_bytes"] + info["trainable"] * 4
    states = info["trainable"] * info["optimizer_state_bytes"]
    gradients = info["trainable"] * 4
    memory = {
        "weights": (0 if offload else ceil(weights / (world if sharded else 1)))
        + info["auxiliary_bytes"],
        "gradients": 0
        if offload
        else ceil(gradients / (world if sharded or zero == 2 else 1)),
        "optimizer": 0 if offload else ceil(states / (world if sharded or zero else 1)),
        "activations": activations,
    }
    if sharded:
        memory["gather"] = info["gather_bytes"]
    memory["estimated_peak"] = sum(memory.values())
    if offload:
        memory["cpu_shards"] = ceil((weights + states + gradients) / world)
    return memory


def analyze(recipe, *, device=None, settings=None, tflops=None, content=None):
    import torch
    from .core.backbones import runtime_device

    model, base = load_model_inputs(recipe, changes=settings, content=content)
    exp = model.experiment
    plan = require_assembly(
        compile_recipe(exp, base, inspect_model=True, device=device)
    )
    from .recipe.distributed import gpu_indices
    from .training.sharding import use_fsdp

    dev = runtime_device(device)
    selected = model.distributed.get("devices")
    if selected is None:
        devices = [dev.index or 0] if dev.type == "cuda" else []
    elif selected == "auto":
        devices = list(range(torch.cuda.device_count()))
    else:
        devices = gpu_indices(selected)
    world = max(1, len(devices))
    with using_components(exp.component_code):
        strategy = exp.training.get("parallelism", "auto")
        if strategy == "auto":
            strategy = (
                "fsdp"
                if use_fsdp(exp.training, world)
                else ("ddp" if world > 1 else "single")
            )
        info = geometry(
            plan,
            exp.training,
            sharded=strategy == "fsdp" or exp.training.get("zero_stage") == 3,
        )
        tokens = lengths(plan, exp.data_files["train"])
        from .recipe.quality import quality

        diagnostics = quality(
            exp.data_files, plan.data.get("readers", {}), template=plan.template
        )
    config = plan.backbone_config
    training = exp.training
    batch, accum = training["batch_size"], training["gradient_accumulation"]
    steps = ceil(tokens["inputs"] / batch / accum / world) * training["epochs"]
    steps = min(steps, training.get("max_steps") or steps)
    seq = tokens["maximum"]
    hidden = config.hidden_size
    layers = config.num_hidden_layers
    frozen = training["trainable"] == "head"
    activations = (
        2
        * batch
        * seq
        * hidden
        * (
            12
            if frozen
            else (layers + 12 if training["gradient_checkpointing"] else 12 * layers)
        )
    )
    memory = rank_memory(info, training, activations, world, strategy)
    warnings = list(diagnostics["suggestions"])
    if plan.template.network_inputs:
        extra = graph_activation_bytes(
            plan.spec["components"]["head"]["graph"]["network"],
            tokens["stream_maxima"],
            info["stages"],
            batch,
        )
        memory["graph_outputs"] = extra
        memory["estimated_peak"] += extra
        warnings.append(
            "Graph estimate counts block outputs at observed maximum stream lengths. "
            "Internal workspaces and saved tensors vary by block. Profile the intended batch."
        )
    if devices and dev.type == "cuda":
        available = [
            torch.cuda.mem_get_info(i) for i in devices if i < torch.cuda.device_count()
        ]
        if len(available) < world:
            warnings.append(
                "Some selected GPUs are unavailable. Capacity estimates cover visible devices only."
            )
        if available:
            free, total = min(available)
            memory.update(free=free, capacity=total)
            if memory["estimated_peak"] > free * training.get(
                "memory_utilization", 0.85
            ):
                warnings.append(
                    "High OOM risk. Reduce batch size or token budget, enable checkpointing or freeze the backbone."
                )
    if strategy == "fsdp" and world == 1:
        warnings.append(
            "FSDP needs at least two GPUs. Set distributed.devices to estimate a sharded launch."
        )
    token_work = tokens["total"] * (1 if frozen else training["epochs"])
    token_work = (
        min(token_work, steps * batch * accum * world * tokens["mean"])
        if not frozen
        else token_work
    )
    flops = int(
        (2 if frozen else 6)
        * token_work
        * (info["parameters"] + 2 * layers * hidden * tokens["mean"])
    )
    rate = tflops if tflops is not None else (30 if dev.type == "cuda" else 0.1)
    if not 0 < rate < float("inf"):
        raise ValueError("tflops must be positive")
    from .recipe.execution import execution

    return {
        "execution": execution(model, plan),
        "recipe": str(model.sources["model"]),
        "model_type": plan.profile["model_type"],
        "device": str(dev),
        "architecture": info,
        "tokens": tokens,
        "quality": diagnostics,
        "steps": steps,
        "parallelism": {
            "strategy": strategy,
            "devices": devices,
            "world_size": world,
            "effective_batch": batch * accum * world,
        },
        "memory_bytes": memory,
        "shapes": {
            "input": [batch, seq],
            "hidden": [batch, seq, hidden],
            "logits": [batch, len(plan.template.row_ids)],
        },
        "estimated_flops": flops,
        "assumed_tflops": rate,
        "estimated_compute_seconds": flops / (world * rate * 1e12),
        "assumptions": "Per-rank steady-state estimate using FP32 updates and the selected precision and optimizer state size (8 bytes per parameter if unspecified). CPU shards are per rank and excluded from the GPU estimate. Excludes initialization, communication buffers, teacher models, allocator overhead and I/O. Use profile for measured performance.",
        "warnings": warnings,
    }
