"""Compile ordered feature transforms and task-specific branches into portable settings."""

from ..core import catalog
from ..core.contracts import Conflict, DiagnosticError
from ..core.registry import parameters, recipe_parameters
from ..core.heads import resolve_head
from ..core.tasks import resolve_task


def select_part(selection, value, group, field, index=0):
    reference = selection.python(value, group, field, order=index, reuse=True)
    name = reference.pop("type")
    factory = catalog.instantiate(selection.code[group, name])
    options = parameters(getattr(factory, "parameters", {}), reference, field)
    return {"name": name, "options": options}


def feature_graph(raw, selection):
    graph = {}
    if "network" in raw:
        from .network import selected_network

        graph["network"] = selected_network(raw, selection)
        if "backbones" in raw.get("features", {}):
            graph["backbones"] = raw["features"]["backbones"]
    elif "features" in raw:
        settings = raw["features"]
        if not isinstance(settings, dict) or settings.keys() - {
            "layers",
            "fusion",
            "backbones",
        }:
            raise ValueError("features expects layers, backbones and fusion")
        if "backbones" in settings:
            graph["backbones"] = settings["backbones"]
        layers = settings.get("layers", [-1])
        if (
            not isinstance(layers, list)
            or not layers
            or any(type(i) is not int for i in layers)
        ):
            raise ValueError(
                "features.layers must list one or more integer layer indices"
            )
        graph["layers"] = layers
        graph["fusion"] = select_part(
            selection, settings.get("fusion", "mean"), "fusions", "features.fusion"
        )
    if "projector" in raw:
        sequence = raw["projector"]
        if not isinstance(sequence, list) or not sequence:
            raise ValueError("projector must be a nonempty ordered list")
        from .connections import connections

        sequence, links = connections(sequence)
        if any(links):
            graph["connections"] = links
        graph["projector"] = [
            select_part(selection, item, "projectors", f"projector.{i}", i)
            for i, item in enumerate(sequence)
        ]
    return graph


def branches(raw, selection, labels):
    from .compatibility import task_capabilities, check_scoring_head

    heads = raw["heads"]
    if not isinstance(heads, dict) or heads.keys() != labels.keys():
        raise DiagnosticError(
            Conflict(
                "heads.tasks",
                "head",
                f"heads must provide exactly one head for each enabled type: {', '.join(labels)}",
                fields=("heads", "types"),
            )
        )
    result = {}
    for i, (kind, codes) in enumerate(labels.items()):
        field = f"heads.{kind}"
        entry = selection.python(heads[kind], "heads", field, order=i, reuse=True)
        if entry.get("initialization", "random") != "random" or "graph" in entry:
            raise DiagnosticError(
                Conflict(
                    "head.initialization",
                    "head",
                    f"{field} requires random initialization without a nested graph",
                    fields=(field,),
                )
            )
        factory, _ = resolve_head(entry)
        task = resolve_task(kind)
        missing = {
            v for v in getattr(factory, "requires", ()) if v.startswith("task.")
        } - task_capabilities({kind: task})
        if missing:
            raise DiagnosticError(
                Conflict.rule(
                    "head.score_only"
                    if missing == {"task.score_only"}
                    else "head.task",
                    "head",
                    f"{field}: {entry['type']} cannot score this task. Choose a head compatible with {kind}.",
                    fields=(field, "types"),
                    missing=sorted(missing),
                )
            )
        for conflict in check_scoring_head(False, factory, field=field):
            raise DiagnosticError(conflict)
        if validate := getattr(factory, "validate_rows", None):
            try:
                validate({kind: list(range(len(codes)))})
            except ValueError as exc:
                raise DiagnosticError(
                    Conflict(
                        "head.row_layout", "head", str(exc), fields=(field, "labels")
                    )
                ) from exc
        result[kind] = {"head": entry, "size": len(codes)}
    return result


def structure(raw, selection, labels, reader):
    from ..core.readouts import reads_candidates

    if "heads" in raw and "head" in raw:
        raise ValueError(
            "use head for shared scoring or heads for independent task branches"
        )
    head = selection.python(raw.get("head", "linear"), "heads", "head")
    if "graph" in head:
        raise ValueError("configure features, projector and heads at the recipe root")
    graph = feature_graph(raw, selection)
    validate_routes(graph, labels, raw)
    if "network" in graph and (
        reads_candidates(reader)
        or hasattr(reader, "read_questions")
        or hasattr(reader, "pool_from_inputs")
    ):
        from .network import invalid

        invalid(
            "readout",
            "network requires a per-question pooling readout independent of input IDs",
        )
    if "decoder" in raw:
        if (
            list(labels) != ["sequence"]
            or "heads" in raw
            or raw.get("question_layout", "joint") != "joint"
            or not callable(getattr(reader, "read_questions", None))
        ):
            raise ValueError(
                "decoder requires types: [sequence], joint layout, question-anchor readout and a shared head"
            )
        if "prompt" in raw or raw.get("template", "joint") != "joint":
            raise ValueError(
                "decoder uses word positions directly. Remove custom prompt and template settings."
            )
        decoder = select_part(selection, raw["decoder"], "decoders", "decoder")
        tags = decoder["options"].get("tags")
        if (
            not tags
            or not all(isinstance(tag, str) and tag.strip() for tag in tags)
            or len(tags) > len(labels["sequence"])
        ):
            raise ValueError(
                "decoder.tags needs nonempty tag names within the sequence label capacity"
            )
        factory = catalog.instantiate(selection.code["decoders", decoder["name"]])
        if getattr(factory, "structured", False) and (
            "task_losses" in raw
            or any(
                group == "losses" and name != "nll" for group, name in selection.code
            )
        ):
            raise ValueError(
                "structured decoder requires loss: nll without task_losses"
            )
        labels["sequence"] = labels["sequence"][: len(tags)]
        graph["decoder"] = decoder
    if "heads" in raw:
        if reads_candidates(reader):
            raise DiagnosticError(
                Conflict(
                    "heads.readout",
                    "head",
                    "heads requires a question readout. Use head with candidate scoring.",
                    fields=("heads", "readout"),
                )
            )
        graph["branches"] = branches(raw, selection, labels)
    if graph:
        if head.get("initialization") == "token":
            raise ValueError(
                "token initialization requires a direct scoring head without feature transforms"
            )
        head["graph"] = graph
    return head


def route_losses(raw, selection, labels):
    from .model_directory import reference

    by_task = raw.get("task_losses", {})
    if not isinstance(by_task, dict) or by_task.keys() - labels.keys():
        raise DiagnosticError(
            Conflict(
                "task_losses.tasks",
                "loss",
                "task_losses must map enabled tasks to losses",
                fields=("task_losses", "types"),
            )
        )
    result = {}
    for kind, terms in by_task.items():
        result[kind] = []
        if not isinstance(terms, list):
            terms = [terms]
        path = f"task_losses.{kind}"
        if not terms:
            raise DiagnosticError(
                Conflict(
                    "loss.empty",
                    "loss",
                    f"{path} needs a per-question loss",
                    fields=(path,),
                )
            )
        for i, term in enumerate(terms):
            field = f"{path}.{i}"
            name, opts = reference(term, field)
            weight = parameters(
                recipe_parameters("losses"), {"weight": opts.pop("weight", 1)}, field
            )
            key = ("losses", name)
            new = key not in selection.code
            part = select_part(
                selection, {"name": name, **opts}, "losses", field, len(selection.code)
            )
            code = selection.code[key]
            if getattr(catalog.instantiate(code), "scope", "question") != "question":
                raise DiagnosticError(
                    Conflict(
                        "loss.scope",
                        "loss",
                        f"{path} requires a per-question loss. Put auxiliary objectives in loss.",
                        fields=(path, "loss"),
                    )
                )
            if new:
                from dataclasses import replace

                selection.code[key] = replace(
                    code, options={**(code.options or {}), "_task_only": True}
                )
            result[kind].append({**part, **weight})
    extras = [
        name
        for (group, name), code in selection.code.items()
        if group == "losses"
        and getattr(catalog.instantiate(code), "scope", None)
        in ("embedding", "retrieval")
    ]
    if extras:
        from ..core.readouts import reads_candidates, resolve_readout

        if reads_candidates(resolve_readout(raw.get("readout", "question-mean"))):
            raise ValueError(
                "embedding losses require a question readout such as question-mean"
            )
    for kind in labels:
        selected = (
            [part["name"] for part in result[kind]]
            if kind in result
            else [
                name
                for (group, name), code in selection.code.items()
                if group == "losses" and not (code.options or {}).get("_task_only")
            ]
        )
        selected = list(dict.fromkeys([*selected, *extras]))
        target = getattr(resolve_task(kind), "output_kind", "categorical")
        for name in selected:
            factory = catalog.instantiate(selection.code["losses", name])
            if target not in getattr(factory, "target_kinds", (target,)):
                field = (
                    f"task_losses.{kind}"
                    if kind in result and name not in extras
                    else "loss"
                )
                raise DiagnosticError(
                    Conflict(
                        "loss.targets",
                        "loss",
                        f"loss {name} is incompatible with {kind} ({target}). "
                        f"Choose a loss for {target} targets in {field}.",
                        fields=(field, "types"),
                    )
                )
    return result


def normalize_layers(graph, depth):
    layers = graph.get("layers")
    if layers is None:
        return
    indices = [v if v >= 0 else depth + v for v in layers]
    if len(indices) != len(set(indices)) or not all(0 <= i < depth for i in indices):
        raise ValueError(
            f"features.layers must select distinct Transformer blocks in [-{depth}, {depth - 1}]"
        )
    graph["layers"] = indices


def validate_routes(graph, labels, raw):
    for i, link in enumerate(graph.get("connections", [])):
        if "when" in link and ("heads" not in raw or set(link["when"]) - labels.keys()):
            raise ValueError(
                f"projector.{i}.when requires per-task heads and names from {list(labels)}"
            )
