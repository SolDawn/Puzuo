"""Static checks for the editable feature chain and per-task connections."""

from ..core.contracts import WidthMismatch
from ..core.registry import parameters
from ..recipe.discovery import ASSEMBLY_STEPS, discover, layer_options
from ..recipe.model_directory import reference, merge_recipe
from ..recipe.structure import normalize_layers


def edit_recipe(raw, changes):
    result = merge_recipe(raw, changes)
    for key, value in changes.items():
        if value is None:
            result.pop(key, None)
        elif key in ("network", "projector", "decoder", "head", "heads", "task_losses"):
            # The canvas sends complete routes. Merging would resurrect removed tasks.
            result[key] = value
    for section in ("training", "data", "backbone", "features", "export"):
        if isinstance(changes.get(section), dict):
            for key, value in changes[section].items():
                if value is None:
                    result[section].pop(key, None)
            if not result[section] and section in ("features", "export"):
                result.pop(section)
    if (changes.get("training") or {}).get("best_model"):
        result["training"]["best_model"] = changes["training"]["best_model"]
    return result


def check_part(rows, group, value, field):
    name, options = reference(value, field)
    part = next((r for r in rows if r["group"] == group and r["name"] == name), None)
    if not part:
        raise ValueError(f"{field}: unknown {group}/{name}")
    issue = part.get("unresolved") or part.get("error")
    if issue:
        raise ValueError(f"{field}: {issue}")
    parameters(part.get("parameters", {}), options, field)
    return part


def source_rows(rows, sources):
    """Match a recipe's explicit wheel source instead of the first same-named part."""
    if not isinstance(sources, dict):
        raise ValueError("sources must map group/name to a component source")
    for row in rows:
        group = "tasks" if row["group"] == "types" else row["group"]
        key = f"{group}/{row['name']}"
        pin = sources.get(key)
        if not pin or pin in ("project", "bundled"):
            if not row.get("pack"):
                yield row
            continue
        if not isinstance(pin, str):
            raise ValueError(f"sources.{key} must select a source")
        source, sep, version = pin.partition("==")
        if source == row["source"]:
            installed = row.get("pack", {}).get("version")
            if sep and version != installed:
                raise ValueError(
                    f"sources.{key}: requires {pin}, installed {installed}"
                )
            yield row


def check_chain(rows, raw, depth):
    if "features" in raw:
        features = raw["features"]
        if not isinstance(features, dict):
            raise ValueError("features expects layers, backbones and fusion")
        layers = features.get("layers", [-1])
        if (
            not isinstance(layers, list)
            or not layers
            or any(type(n) is not int for n in layers)
        ):
            raise ValueError(
                "features.layers: select one or more integer layer indices"
            )
        if depth:
            normalize_layers({"layers": layers}, depth)
        elif len(set(layers)) != len(layers):
            raise ValueError("features.layers: select distinct layers")
        check_part(rows, "fusions", features.get("fusion", "mean"), "features.fusion")
    chain = raw.get("projector", [])
    if not isinstance(chain, list) or ("projector" in raw and not chain):
        raise ValueError("projector must be a nonempty ordered list")
    from ..recipe.connections import connections

    chain, links = connections(chain)
    from ..recipe.structure import validate_routes

    validate_routes({"connections": links}, raw.get("heads", {}), raw)
    for i, item in enumerate(chain):
        check_part(rows, "projectors", item, f"projector.{i}")
    if "decoder" in raw:
        decoder = check_part(rows, "decoders", raw["decoder"], "decoder")
        if "heads" in raw:
            raise ValueError("decoder needs a shared head. Choose Share head.")
        if decoder.get("structured") and raw.get("task_losses"):
            raise ValueError("decoder needs loss: nll. Remove task_losses.")
    if "head" in raw and "heads" in raw:
        raise ValueError("Use head or heads, not both.")
    if "head" in raw:
        check_part(rows, "heads", raw["head"], "head")
        _, options = reference(raw["head"], "head")
        if (chain or "features" in raw) and options.get("initialization") == "token":
            raise ValueError(
                "head.initialization: token requires a direct head without feature transforms"
            )


def branch_selection(rows, selected, heads, losses, task):
    current = {**selected, "types": [task]}
    if task in heads:
        head = check_part(rows, "heads", heads[task], f"heads.{task}")
        entry = heads[task]
        if (
            isinstance(entry, dict)
            and entry.get("options", entry).get("initialization") == "token"
        ):
            raise ValueError(f"heads.{task}: use random initialization")
        current["heads"] = head["name"]
    if task in losses:
        terms = losses[task]
        names = []
        for index, term in enumerate(terms if isinstance(terms, list) else [terms]):
            field = f"task_losses.{task}.{index}"
            part = check_part(rows, "losses", term, field)
            if part.get("scope", "question") != "question":
                raise ValueError(f"{field}: use a per-question loss")
            names.append(part["name"])
        if not names:
            raise ValueError(f"task_losses.{task}: choose at least one loss")
        current["losses"] = names
    return current


def preview_widths(rows, raw, width, diagnostics):
    """Infer widths only for known bundled stages. Plugins use meta analysis."""
    features = raw.get("features", {})
    fusion = features.get("fusion", "mean")
    part = check_part(rows, "fusions", fusion, "features.fusion")
    count = len(features.get("layers", [-1])) + len(features.get("backbones", []))
    width = width if part["source"] == "bundled" else None
    if "network" not in raw and width and part["name"] == "concat":
        width *= count
    widths = [width]
    from ..recipe.connections import connections

    parts, links = connections(raw.get("projector", []))
    inputs = []
    for i, (item, link) in enumerate(zip(parts, links, strict=True)):
        source = widths[link.get("from", i - 1) + 1]
        inputs.append(source)
        width = source
        field = f"projector.{i}"
        part = check_part(rows, "projectors", item, field)
        name, opts = reference(item, field)

        def check(key, expected, actual):
            if expected is not None and actual is not None and expected != actual:
                diagnostics.append(WidthMismatch(expected, actual).at(i, key).as_dict())

        if "share" in link:
            check("share", inputs[link["share"]], source)
            width = widths[link["share"] + 1]
        elif part["source"] != "bundled":
            width = None
        elif name == "linear":
            check("input_size", opts.get("input_size"), source)
            width = opts.get(
                "output_size", part["parameters"]["output_size"]["default"]
            )
        if "add" in link:
            check("add", widths[link["add"] + 1], width)
        if "when" in link:
            check("when", source, width)
        widths.append(width)
    return widths


# A downstream value left over from a previous edit must not lock an earlier
# step. Check the actual draft separately, keeping all those values intact.
def palette_options(catalog, base, raw):
    choices, blocked = {}, {}
    upstream = {k: base[k] for k in ("backbones", "shared_prefix") if k in base}
    for group in ASSEMBLY_STEPS:
        if group == "types":
            upstream[group] = base.get(group, [])
        choices[group], blocked[group] = layer_options(catalog, upstream, group)
        if group in base and (group == "types" or base[group] not in blocked[group]):
            upstream[group] = base[group]
        if group == "templates" and "layout" in base:
            upstream["layout"] = base["layout"]
    # Restrict dependent menus only by valid upstream choices. The original
    # selection is checked in full and is never replaced by this menu context.
    context = {**{k: v for k, v in base.items() if k not in ASSEMBLY_STEPS}, **upstream}
    for group in (
        "tuners",
        "fusions",
        "projectors",
        "decoders",
        "losses",
        "processors",
    ):
        choices[group], blocked[group] = layer_options(catalog, context, group)
    if "heads" in raw:
        for row in catalog:
            if (
                row["group"] == "readouts"
                and "readout.candidate_features" in row.get("provides", ())
                and row["name"] in choices["readouts"]
            ):
                choices["readouts"].remove(row["name"])
                blocked["readouts"][row["name"]] = (
                    "Task routes require one vector per question."
                )
        for name in choices["decoders"]:
            blocked["decoders"][name] = "Sequence decoders require a shared head."
        choices["decoders"] = []
    if not raw.get("network"):
        for row in catalog:
            name = row["name"]
            if row.get("scope") == "retrieval" and name in choices["losses"]:
                choices["losses"].remove(name)
                blocked["losses"][name] = (
                    "Add independent query and document towers in network first."
                )
    return choices, blocked


def route_options(catalog, branch):
    context = {k: v for k, v in branch.items() if k not in ("heads", "losses")}
    heads, unavailable = layer_options(catalog, context, "heads")
    if branch.get("heads") in heads:
        context["heads"] = branch["heads"]
    _, excluded = layer_options(catalog, context, "losses")
    for row in catalog:
        if row["group"] == "losses" and row.get("scope", "question") != "question":
            excluded[row["name"]] = "Task routes require a per-question loss."
        if row["group"] == "heads" and "head.question_scores" not in row.get(
            "provides", ()
        ):
            unavailable.setdefault(
                row["name"], "Task routes require a question scoring head."
            )
    return [name for name in heads if name not in unavailable], {
        "heads": unavailable,
        "losses": excluded,
    }


def route_diagnostics(checked, task, heads, losses, common):
    for issue in checked["diagnostics"]:
        if issue["message"] in common:
            continue
        fields = list(issue.get("fields", []))
        if task in heads and "head" in fields:
            fields[fields.index("head")] = f"heads.{task}"
        if task in losses and "loss" in fields:
            fields[fields.index("loss")] = f"task_losses.{task}"
        yield {
            **issue,
            "task": task,
            "fields": fields,
            "message": f"{task} · {issue['message']}",
        }


def assembly_matches(
    catalog, selected, raw, depth=None, width=None, auxiliary=(), *, media=None
):
    # Offer compatible installed packs before selection. Only pinned sources can
    # satisfy the current recipe, just as in the training registry.
    rows = list(source_rows(catalog, raw.get("sources", {})))
    heads = raw.get("heads", {})
    losses = raw.get("task_losses", {})
    tasks = selected.get("types", [])
    if not isinstance(tasks, list) or not all(isinstance(task, str) for task in tasks):
        raise ValueError("types must be a list of task names")
    if not isinstance(heads, dict) or not isinstance(losses, dict):
        raise ValueError("heads and task_losses must map task names to components")
    base = dict(selected)
    if losses:
        # A routed loss replaces the global objective only for that task.
        base.pop("losses", None)
    result = discover(rows, base)
    result["choices"], result["unavailable"] = palette_options(catalog, base, raw)
    result["steps"] = list(ASSEMBLY_STEPS)
    diagnostics = result["diagnostics"]

    def problem(code, message, *fields):
        diagnostics.append({"code": code, "fields": list(fields), "message": message})

    if any(
        row.get("embedding_only")
        and row["group"] == "backbones"
        and row["name"] == selected.get("backbones")
        for row in rows
    ):
        from ..recipe.network import check_embedding_source
        from ..core.contracts import DiagnosticError

        try:
            check_embedding_source(raw.get("network"))
        except DiagnosticError as exc:
            diagnostics.append(exc.conflict.as_dict())
    if "network" in raw:
        width = preview_network(
            rows, raw, result, selected, width, auxiliary, diagnostics, media or {}
        )
    try:
        preview_retrieval(rows, raw, result, tasks, diagnostics)
        check_chain(rows, raw, depth)
        result["widths"] = preview_widths(rows, raw, width, diagnostics)
    except ValueError as exc:
        problem("recipe.invalid", str(exc), str(exc).partition(":")[0])
    if "heads" in raw and heads.keys() != set(tasks):
        problem(
            "heads.tasks",
            f"heads: expected one head per task ({', '.join(tasks)})",
            *(f"heads.{k}" for k in sorted(heads.keys() ^ set(tasks))),
        )
    if heads and selected.get("readouts") == "candidate-last":
        problem(
            "heads.readout",
            "heads: independent heads require a question readout",
            "heads",
            "readout",
        )
    if losses.keys() - set(tasks):
        problem(
            "task_losses.tasks",
            f"task_losses: unknown tasks {sorted(losses.keys() - set(tasks))}",
            "task_losses",
            "types",
        )
    result["routes"] = {}
    result["route_unavailable"] = {}
    for task in tasks:
        try:
            branch = branch_selection(rows, selected, heads, losses, task)
            result["routes"][task], result["route_unavailable"][task] = route_options(
                catalog, branch
            )
            if heads or losses:
                checked = discover(rows, branch)
                diagnostics.extend(
                    route_diagnostics(checked, task, heads, losses, result["conflicts"])
                )
        except ValueError as exc:
            problem("recipe.invalid", str(exc), str(exc).partition(":")[0])
    result["conflicts"] = [item["message"] for item in diagnostics]
    result["ok"] = not diagnostics
    return result


def preview_retrieval(rows, raw, result, tasks, diagnostics):
    from ..core.contracts import DiagnosticError
    from ..recipe.network import check_retrieval

    losses = raw.get("loss", raw.get("losses", []))
    terms = losses if isinstance(losses, list) else [losses]
    retrieval = {
        r["name"]: r
        for r in rows
        if r["group"] == "losses" and r.get("scope") == "retrieval"
    }
    for i, term in enumerate(terms):
        field = f"loss.{i}"
        name, options = reference(term, field)
        if name not in retrieval:
            continue
        check_part(rows, "losses", term, field)
        try:
            check_retrieval(
                result.get("network"),
                result.get("network_widths", {}),
                tasks,
                raw.get("training", {}).get("batch_size", 1),
                options,
                field,
                retrieval[name].get("batch_negatives", False),
            )
        except DiagnosticError as exc:
            diagnostics.append(exc.conflict.as_dict())


def preview_media(rows, plan, metadata, selected):
    from ..recipe.network import invalid

    encoders = {r["name"]: r for r in rows if r["group"] == "encoders"}
    for i, entry in enumerate(plan["inputs"]):
        if "media" not in entry:
            continue
        field = f"network.inputs.{i}"
        info = metadata.get(entry["id"], {})
        family = encoders[entry["media"]["name"]].get("checkpoint_family")
        if family:
            actual = info.get("model_type")
            if not actual and "checkpoint" not in entry:
                actual = selected.get("backbones")
            if actual and actual != family:
                invalid(
                    field + ".checkpoint"
                    if not entry.get("context")
                    else "backbone.path",
                    f"{entry['media']['name']} requires {family} weights, got {actual}",
                )
        if entry.get("context") and selected.get("attention") not in (None, "causal"):
            invalid("backbone.attention", f"{field}.context requires causal attention")
        if vision := info.get("vision_config"):
            entry["profile"] = {"width": vision.get("out_hidden_size")}


def preview_network(rows, raw, result, selected, width, auxiliary, diagnostics, media):
    from ..core.contracts import DiagnosticError
    from ..recipe.network import check_streams, declared_network, geometry

    try:
        plan = declared_network(raw, rows)
        result["network"] = plan
        rules = {
            row["name"]: row.get("shape", "same")
            for row in rows
            if row["group"] == "blocks"
        }
        preview_media(rows, plan, media, selected)
        widths = geometry(plan, width, auxiliary, rules.get)
        result["network_widths"] = widths
        width = widths[plan["output"]]
        training = raw.get("training", {})
        tuner = selected.get("tuners") or (
            "frozen" if training.get("trainable") == "head" else "lora"
        )
        check_streams(
            plan["inputs"],
            selected.get("attention"),
            training.get("shared_prefix_training"),
            tuner == "frozen",
        )
    except DiagnosticError as exc:
        diagnostics.append(exc.conflict.as_dict())
        width = None
    for group, options in (
        ("readouts", ["candidate-last", "question-anchor"]),
        ("attention", ["prefix", "blocks"]),
        ("fusions", list(result["choices"].get("fusions", []))),
        ("decoders", list(result["choices"].get("decoders", []))),
    ):
        for option in options:
            result["unavailable"].setdefault(group, {}).setdefault(
                option,
                "Token graphs require independent streams and per-question pooling.",
            )
            if option in result["choices"].get(group, []):
                result["choices"][group].remove(option)
    return width
