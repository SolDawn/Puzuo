"""Compile named token streams to a deterministic, portable DAG. No tensor allocation."""

import re
from ..core.contracts import Conflict, DiagnosticError
from ..core.registry import parameters

NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")


def invalid(field, message):
    raise DiagnosticError(
        Conflict("network.invalid", "network", f"{field}: {message}", fields=(field,))
    )


def check_embedding_source(network, initialization=None):
    if (
        not isinstance(network, dict)
        or not isinstance(network.get("inputs"), list)
        or any(
            not isinstance(item, dict) or item.get("encoder") != "embedding"
            for item in network["inputs"]
        )
    ):
        invalid(
            "network.inputs",
            "this checkpoint contains only token embeddings. Set every encoder to embedding",
        )
    if initialization == "token":
        invalid("head.initialization", "an embedding table has no LM output weights")


def check_streams(inputs, attention, packed, frozen):
    if packed:
        invalid(
            "training.shared_prefix_training",
            "network streams must be batched independently without prefix packing",
        )
    if attention not in ("causal", "bidirectional", None):
        invalid(
            "backbone.attention", "network requires causal or bidirectional attention"
        )
    if (
        not any(i["encoder"] == "main" or i.get("context") for i in inputs)
        and not frozen
    ):
        invalid(
            "tuner",
            "embedding-only graphs bypass backbone blocks and require tuner: frozen",
        )


def network_plan(raw, resolve):
    """Use the same compiler for declared catalog metadata and selected implementations."""
    net = raw.get("network")
    if not isinstance(net, dict) or net.keys() - {"inputs", "nodes", "output"}:
        invalid("network", "expected inputs, nodes and output")
    features = raw.get("features", {})
    if not isinstance(features, dict) or features.keys() - {"backbones"}:
        invalid(
            "features",
            "network consumes token streams directly. Only features.backbones may accompany network",
        )
    if (
        raw.get("question_layout", "independent") != "independent"
        or "decoder" in raw
        or raw.get("readout") in ("candidate-last", "question-anchor")
    ):
        invalid("network", "token graphs require an independent per-question readout")
    inputs, nodes = net.get("inputs"), net.get("nodes")
    if not isinstance(inputs, list) or not inputs:
        invalid("network.inputs", "expected at least one named input")
    if not isinstance(nodes, list) or not nodes:
        invalid("network.nodes", "expected at least one operation")
    declared = declarations(inputs, nodes)
    streams = input_streams(inputs, features, declared, resolve)
    output = net.get("output")
    pending = {item["id"]: item for item in nodes}
    if not isinstance(output, str) or output not in pending:
        invalid("network.output", "select a named operation")
    return schedule(streams, declared, pending, output, resolve)


def declared_network(raw, rows):
    from .model_directory import reference

    def resolve(value, field, index, group="blocks"):
        name, options = reference(value, field)
        row = next((r for r in rows if r["group"] == group and r["name"] == name), None)
        if not row or row.get("error") or row.get("unresolved"):
            raise ValueError(f"unknown or unavailable {group.rstrip('s')} {name}")
        return {
            "name": name,
            "options": parameters(row["parameters"], options, field),
        }, row.get("arity", 1) if group == "blocks" else row

    return network_plan(raw, resolve)


def selected_network(raw, selection):
    from ..core.catalog import instantiate
    from .structure import select_part

    def resolve(value, field, index, group="blocks"):
        part = select_part(selection, value, group, field, index)
        factory = instantiate(selection.code[group, part["name"]])
        return part, getattr(factory, "arity", 1) if group == "blocks" else {
            key: getattr(factory, key, None)
            for key in ("modality", "native_backbone", "size_multiple")
        }

    return network_plan(raw, resolve)


def geometry(plan, width, auxiliary, declaration):
    """Propagate widths and token axes. None denotes unknown local model metadata."""
    shapes = {}
    for entry in plan["inputs"]:
        encoder = entry["encoder"]
        size = auxiliary[int(encoder[4:])] if encoder.startswith("aux.") else width
        axis = entry["source"]
        if "media" in entry:
            size = (
                width if entry.get("context") else entry.get("profile", {}).get("width")
            )
            axis = "media:" + entry["id"]
        shapes[entry["id"]] = (size, axis)
    inputs = {}
    by_name = {}
    for node in plan["nodes"]:
        name, field = node["id"], node["field"]
        sizes, axes = zip(*(shapes[key] for key in node["from"]), strict=True)
        inputs[name] = sizes
        owner = by_name[node["share"]] if "share" in node else node
        by_name[name] = owner
        if "share" in node:
            expected = inputs[owner["id"]]
            if len(expected) != len(sizes) or any(
                a and b and a != b for a, b in zip(sizes, expected)
            ):
                invalid(
                    field + ".share",
                    f"{name} has input widths {sizes}, shared stack expects {expected}",
                )
        part = owner["block"]
        options = part["options"]
        rule = declaration(part["name"])
        out, axis = output_shape(name, field, sizes, axes, options, rule)
        if owner["tie"] and out and sizes[0] and out != sizes[0]:
            invalid(
                field + ".tie",
                "tied repetitions require the same input and output width",
            )
        shapes[name] = (out, axis)
    return {k: v[0] for k, v in shapes.items()}


def declarations(inputs, nodes):
    declared = {}
    for group, entries, fields in (
        (
            "inputs",
            inputs,
            {"id", "source", "encoder", "transform", "checkpoint", "context"},
        ),
        ("nodes", nodes, {"id", "from", "block", "repeat", "tie", "share"}),
    ):
        for index, item in enumerate(entries):
            field = f"network.{group}.{index}"
            if not isinstance(item, dict) or item.keys() - fields:
                invalid(field, f"expected a mapping with fields {sorted(fields)}")
            name = item.get("id")
            if (
                not isinstance(name, str)
                or not NAME.fullmatch(name)
                or name in declared
            ):
                invalid(field + ".id", f"expected a distinct identifier, got {name!r}")
            declared[name] = field
    return declared


def media_input(item, field, resolve, index):
    if not item["source"].startswith("state."):
        invalid(field + ".source", "use a separate state.<field> for each media input")
    if "transform" not in item:
        invalid(
            field + ".transform", "a modality encoder requires a transform such as rgb"
        )
    if "checkpoint" in item and (
        not isinstance(item["checkpoint"], str) or not item["checkpoint"].strip()
    ):
        invalid(field + ".checkpoint", "expected a local checkpoint directory")
    try:
        codec, meta = resolve(item["encoder"], field + ".encoder", index, "encoders")
        processor, inputs = resolve(
            item["transform"], field + ".transform", index, "transforms"
        )
    except ValueError as exc:
        invalid(field, str(exc))
    if not meta.get("modality") or meta["modality"] != inputs.get("modality"):
        invalid(
            field + ".transform", "transform and encoder must declare the same modality"
        )
    size = processor["options"].get("size")
    if size and meta.get("size_multiple") and size % meta["size_multiple"]:
        invalid(
            field + ".transform.size",
            f"image size must be divisible by {meta['size_multiple']} for {codec['name']}",
        )
    if "context" in item and (
        item["context"] != "prompt"
        or not meta.get("native_backbone")
        or "checkpoint" in item
    ):
        invalid(
            field + ".context",
            "native context requires prompt and the main multimodal checkpoint",
        )
    return {
        **item,
        "encoder": "media",
        "media": codec,
        "transform": processor,
        "modality": meta["modality"],
    }


def input_streams(inputs, features, declared, resolve):
    aux = features.get("backbones", [])
    if not isinstance(aux, list):
        invalid("features.backbones", "expected a list of checkpoints")
    encoders = {"main", "embedding", *(f"aux.{i}" for i in range(len(aux)))}
    streams = []
    for item in inputs:
        field = declared[item["id"]]
        src = item.get("source")
        if not isinstance(src, str) or (
            src not in ("prompt", "state", "question", "instructions")
            and not re.fullmatch(r"state\.[^.\s]+", src)
        ):
            invalid(
                field + ".source",
                "expected prompt, state, state.<key>, question or instructions",
            )
        encoder = item.get("encoder", "main")
        if isinstance(encoder, str) and encoder in encoders:
            if set(item) & {"transform", "checkpoint", "context"}:
                invalid(
                    field,
                    "transform, checkpoint and context require a modality encoder",
                )
            streams.append({**item, "encoder": encoder})
        else:
            streams.append(media_input(item, field, resolve, len(streams)))
    if any(f"aux.{i}" not in [s["encoder"] for s in streams] for i in range(len(aux))):
        invalid("features.backbones", "each auxiliary checkpoint needs an input stream")
    media_sources = {s["source"] for s in streams if "media" in s}
    if any(s["source"] in media_sources and "media" not in s for s in streams):
        invalid("network.inputs", "a media field cannot also be read as text")
    if not any(
        s["encoder"] in ("main", "embedding") or s.get("context") for s in streams
    ):
        invalid("network.inputs", "at least one stream must use main or embedding")
    return streams


def references(name, item, declared):
    field = declared[name]
    refs = item.get("from")
    refs = [refs] if isinstance(refs, str) else refs
    if (
        not isinstance(refs, list)
        or not refs
        or any(not isinstance(k, str) or k not in declared for k in refs)
    ):
        invalid(
            field + ".from",
            f"{name} references an unknown or missing input {refs!r}",
        )
    repeat = item.get("repeat", 1)
    if (
        type(repeat) is not int
        or not 1 <= repeat <= 128
        or type(item.get("tie", False)) is not bool
    ):
        invalid(field + ".repeat", "repeat must be 1..128 and tie must be boolean")
    if (repeat > 1 and len(refs) != 1) or (item.get("tie") and repeat == 1):
        invalid(
            field + ".repeat",
            "repeat requires a unary block and tie requires multiple repetitions",
        )
    if "share" in item:
        other = item["share"]
        if (
            not isinstance(other, str)
            or not declared.get(other, "").startswith("network.nodes.")
            or item.keys() - {"id", "from", "share"}
        ):
            invalid(
                field + ".share",
                "share names a node and reuses its entire stack without new options",
            )
    return refs, repeat


def schedule(streams, declared, pending, output, resolve):
    # Resolve references independently of declaration order. Sharing is a parameter
    # dependency, not a data edge, so it cannot hide a disconnected operation.
    ordered = []
    ready = {s["id"] for s in streams}
    used = {output}
    while pending:
        for name, item in list(pending.items()):
            field = declared[name]
            refs, repeat = references(name, item, declared)
            if "share" in item:
                other = item["share"]
                if other not in ready:
                    continue
            if not ready.issuperset(refs):
                continue
            if "share" in item:
                entry = {"share": other}
            else:
                try:
                    part, arity = resolve(
                        item.get("block"), field + ".block", len(ordered)
                    )
                except ValueError as exc:
                    invalid(field + ".block", str(exc))
                if len(refs) != arity:
                    invalid(
                        field + ".from",
                        f"{part['name']} expects {arity} inputs, got {len(refs)}",
                    )
                entry = {"block": part, "repeat": repeat, "tie": item.get("tie", False)}
            ordered.append({"id": name, "from": refs, "field": field, **entry})
            ready.add(name)
            used.update(refs)
            del pending[name]
            break
        else:
            invalid(
                declared[next(iter(pending))] + ".from",
                f"cycle involving {', '.join(pending)}",
            )
    for name in sorted(declared.keys() - used):
        invalid(declared[name], f"{name} is disconnected from output {output}")
    return {"inputs": streams, "nodes": ordered, "output": output}


def output_shape(name, field, sizes, axes, options, rule):
    axis = axes[0]
    out = sizes[0]
    if rule == "moe" and options["top_k"] > options["experts"]:
        invalid(field + ".block", "top_k cannot exceed the number of experts")
    if rule == "pool":
        axis = "pooled"
    elif rule == "project":
        out = options["width"]
    elif rule in ("concat", "add", "cosine", "product"):
        if len(set(axes)) != 1:
            invalid(
                field + ".from",
                f"{name} needs aligned sequences, got {axes}. Pool each branch first",
            )
        if rule == "concat":
            out = sum(sizes) if all(sizes) else None
        else:
            if all(sizes) and len(set(sizes)) != 1:
                invalid(field + ".from", f"{name} requires equal widths, got {sizes}")
            if rule == "cosine":
                out = 1
    elif rule == "stack":
        if all(sizes) and len(set(sizes)) != 1:
            invalid(field + ".from", f"{name} requires equal widths, got {sizes}")
        axis = "stack:" + name
    elif rule == "rotary" and out and out % 2:
        invalid(field + ".block", f"{name}: RoPE requires an even width, got {out}")
    elif rule in ("attention", "grouped-attention"):
        check_attention(name, field, out, options, rule)
    return out, axis


def check_attention(name, field, out, options, rule):
    if out and out % options["heads"]:
        invalid(
            field + ".block",
            f"{name}: width {out} must be divisible by {options['heads']} heads",
        )
    if rule == "grouped-attention":
        if options["heads"] % options["kv_heads"]:
            invalid(
                field + ".block.kv_heads",
                f"{name}: kv_heads must divide heads ({options['heads']})",
            )
        if options["rope"] and out and (out // options["heads"]) % 2:
            invalid(
                field + ".block",
                f"{name}: RoPE needs an even width per head. Change heads or set rope to false",
            )


def tower_inputs(plan, target):
    names = {entry["id"] for group in ("inputs", "nodes") for entry in plan[group]}
    if target not in names:
        raise ValueError(f"unknown network node {target!r}")
    required = {target}
    for node in reversed(plan["nodes"]):
        if node["id"] in required:
            required.update(node["from"])
    inputs = [i for i in plan["inputs"] if i["id"] in required]
    if (
        len(inputs) != 1
        or inputs[0].get("context")
        or inputs[0]["source"] in ("prompt", "question")
    ):
        raise ValueError(
            "embed_tower requires a single raw text stream before any interaction"
        )
    return inputs[0], required


def check_retrieval(plan, widths, types, batch_size, opts, field, batch_negatives):
    if set(types) != {"matching"}:
        invalid(
            "types", f"{field} requires types: [matching] with boolean relevance labels"
        )
    if not plan:
        invalid(
            "network",
            f"{field} requires two independent towers. See recipes/siamese-retrieval",
        )
    if batch_negatives and batch_size == 1:
        invalid(
            "training.batch_size",
            f"{field} needs in-batch negatives. Use a microbatch of at least 2",
        )
    sources = []
    names = []
    for key, default in (("query", "q"), ("document", "d")):
        name = opts.get(key, default)
        names.append(name)
        try:
            stream, _ = tower_inputs(plan, name)
        except ValueError as exc:
            invalid(
                f"{field}.{key}",
                f"{exc}. Select an independent tower node before fusion",
            )
        sources.append(stream["source"])
    if sources[0] == sources[1]:
        invalid(field, "query and document must read distinct raw text sources")
    sizes = [widths.get(name) for name in names]
    if all(sizes) and sizes[0] != sizes[1]:
        invalid(
            field,
            f"Towers {names} must have equal widths, got {sizes}. Add a project block before scoring",
        )
