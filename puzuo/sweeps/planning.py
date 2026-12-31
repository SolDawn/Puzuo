"""Resolve an experiment into checked, independent, portable recipes."""

from copy import deepcopy
from itertools import product
import json
import os
from pathlib import Path
from random import Random
import re

from ..check import check_recipe
from ..data.prepared import tokenizer_fingerprints
from ..core.catalog import project_root
from ..core.kinds import SLOTS
from ..recipe.formatting import recipe_yaml
from ..recipe.configuration import DATA_SPLITS, definition, file_sha256
from ..recipe.fingerprints import training_runtime
from ..runs.selection import objective
from ..runs.comparison import digest
from ..runs.snapshot import weight_stats

OPTIONS = {
    "name",
    "base",
    "combinations",
    "search",
    "trials",
    "seed",
    "objective",
    "split",
    "retries",
    "devices",
    "export_best",
}
COMPONENT_FIELDS = {s.field.split(".")[-1] for s in SLOTS}
AXES = {s.field.split(".")[0] for s in SLOTS} | {
    "heads",
    "task_losses",
    "tasks",
    "losses",
    "question_layout",
    "training",
    "prompt",
    "deployment",
}


def device_names(devices):
    if isinstance(devices, str):
        devices = devices.split(",")
    if not isinstance(devices, list) or not devices:
        raise ValueError("devices must list one or more CPU or CUDA devices")
    names = []
    for item in devices:
        key = str(item).strip()
        if key.isdecimal():
            key = "cuda:" + key
        if key == "cuda":
            key = "cuda:0"
        if not re.fullmatch("cpu|cuda:(0|[1-9][0-9]*)", key) or key in names:
            raise ValueError(f"invalid or duplicate device {key!r}")
        names.append(key)
    return names


def validate_experiment(options):
    if not isinstance(options, dict) or options.keys() - OPTIONS:
        raise ValueError(f"expected experiment with fields from {sorted(OPTIONS)}")
    if not isinstance(options.get("base"), str) or not options["base"].strip():
        raise ValueError("experiment.base must point to a recipe YAML")
    if options.get("search", "grid") not in ("grid", "random"):
        raise ValueError("experiment.search must be grid or random")
    for key, minimum in (("trials", 1), ("retries", 0), ("seed", 0)):
        if key in options and (type(options[key]) is not int or options[key] < minimum):
            raise ValueError(f"experiment.{key} must be an integer >= {minimum}")
    if type(options.get("export_best", False)) is not bool:
        raise ValueError("experiment.export_best must be boolean")
    if "devices" in options:
        device_names(options["devices"])
    if options.get("split", "validation") not in DATA_SPLITS:
        raise ValueError("experiment.split must name a recorded split")
    axes = options.get("combinations")
    if not isinstance(axes, dict) or not axes:
        raise ValueError("experiment.combinations requires at least one search axis")
    for key, values in axes.items():
        if (
            not isinstance(key, str)
            or key.split(".")[0] not in AXES
            or not all(key.split("."))
        ):
            raise ValueError(f"invalid recipe field {key!r}")
        if not isinstance(values, list) or not values:
            raise ValueError(f"provide choices for {key} as a nonempty list")
        if key == "data" or any(
            key in {f"data.{s}", f"data.{s}.path"} for s in DATA_SPLITS
        ):
            raise ValueError("all trials must use the same data files")
        if any(other.startswith(key + ".") for other in axes if isinstance(other, str)):
            raise ValueError(f"overlapping search axes under {key}")


def configure(base, changes):
    raw = deepcopy(base)
    for key, value in changes.items():
        if key == "losses":
            key = "loss"
        *parts, field = key.split(".")
        dest = raw
        for part in parts:
            if not isinstance(dest.get(part), dict):
                dest[part] = (
                    {"name": dest[part]}
                    if part in COMPONENT_FIELDS and isinstance(dest.get(part), str)
                    else {}
                )
            dest = dest[part]
        dest[field] = deepcopy(value)
    raw.pop("output", None)
    return raw


def relocate(raw, source, target):
    recipe = deepcopy(raw)
    for key, fields in (("backbone", ("path",)), ("data", DATA_SPLITS)):
        section = recipe.get(key)
        if isinstance(section, dict):
            for name in fields:
                if key == "data" and isinstance(section.get(name), list):
                    from ..data.sources import map_paths

                    section[name] = map_paths(
                        section[name],
                        lambda p: Path(
                            os.path.relpath(
                                (source / Path(p).expanduser()).resolve(), target
                            )
                        ).as_posix(),
                    )
                    continue
                target_section, field = section, name
                if key == "data" and isinstance(section.get(name), dict):
                    target_section, field = section[name], "path"
                if isinstance(target_section.get(field), str):
                    path = (source / Path(target_section[field]).expanduser()).resolve()
                    target_section[field] = Path(
                        os.path.relpath(path, target)
                    ).as_posix()
    return recipe


def recipe_bytes(raw):
    return recipe_yaml(raw).encode("utf-8")


def check_combination(path, recipe, split, settings):
    result = check_recipe(
        path,
        None,
        scope="train",
        device=None,
        split=None,
        line=None,
        changes=None,
        content=recipe_bytes(recipe),
    )
    if not result["ok"]:
        raise ValueError(" ".join(c["message"] for c in result["conflicts"]))
    if split not in result["data_files"]:
        raise ValueError(f"missing data.{split} for ranking")
    if result["resolved"]["training"].get("save_total_limit") == 0:
        raise ValueError("sweep recovery requires training.save_total_limit >= 1")
    from ..core.catalog import using_components
    from ..recipe.model_directory import load_model

    with using_components(
        load_model(path, content=recipe_bytes(recipe)).experiment.component_code
    ):
        result["objective"] = objective(settings, result["resolved"]["tasks"])
    return result


def component_digest(result):
    """Use the versioned manifest and hashes, independent of installation location."""
    extensions = {
        name: {k: v for k, v in entry.items() if k != "path"}
        for name, entry in result["extensions"].items()
    }
    return digest([extensions, result["resolved"]["data_components"]])


def ranking_conditions(resolved, settings):
    """Only compare like-for-like objectives, even when the task axis varies."""
    tasks = resolved["tasks"]
    task, _, field = settings.get("metric", "accuracy").rpartition(".")
    if field == "expected_level_mae":
        task = "score"
    selected = [task] if task else sorted(settings.get("weights") or tasks)
    data = resolved["data"]
    return (
        selected,
        resolved["deployment"]["choice_strategy"] if "choice" in selected else None,
        data.get("evaluation_pair_fraction") if "choice" in selected else None,
    )


def candidates(options, base, source, root, name):
    axes = options["combinations"]
    seen = set()
    split = options.get("split", "validation")
    fingerprints = {}
    rejected = []
    valid: list[dict] = []
    conditions = None
    for values in product(*axes.values()):
        changes = dict(zip(axes, values))
        recipe = configure(base, changes)
        key = digest(recipe)
        if key in seen:
            continue
        seen.add(key)
        number = f"{len(valid) + 1:04d}"
        directory = root / "trials" / number
        raw = relocate(recipe, source, directory)
        raw.update(name=f"{name}-{number}", output="runs")
        try:
            result = check_combination(
                directory / "model.yaml", raw, split, options.get("objective", {})
            )
            current = ranking_conditions(
                result["resolved"], options.get("objective", {})
            )
            if conditions is not None and current != conditions:
                raise ValueError(
                    "ranking tasks or evaluation policy differ from the first valid trial. Set an explicit task metric and a common evaluation policy."
                )
            conditions = current
        except (ValueError, OSError) as exc:
            rejected.append({"changes": changes, "reason": str(exc)})
            continue
        model = Path(result["resolved"]["base"])
        if str(model) not in fingerprints:
            fingerprints[str(model)] = digest(
                [
                    weight_stats(model),
                    file_sha256(model / "config.json"),
                    tokenizer_fingerprints(model),
                ]
            )
        valid.append(
            {
                "id": number,
                "changes": changes,
                "recipe": raw,
                "components": component_digest(result),
                "objective": result["objective"],
            }
        )
    if options.get("search") == "random":
        Random(options.get("seed", 42)).shuffle(valid)
    chosen = valid[: options.get("trials")]
    return chosen, rejected, len(valid), fingerprints


def plan_sweep(path, *, content=None):
    path = Path(path).expanduser().resolve()
    spec = definition(path, content=content)
    if set(spec) != {"experiment"}:
        raise ValueError("expected a top-level experiment section")
    options = spec["experiment"]
    validate_experiment(options)
    name = options.get(
        "name", path.parent.name if path.stem == "experiment" else path.stem
    )
    if not isinstance(name, str) or not re.fullmatch(r"[\w][\w.-]*", name):
        raise ValueError("experiment.name must be a single identifier")
    base = (path.parent / Path(options["base"]).expanduser()).resolve()
    if base.is_dir():
        base = base / "model.yaml"
    from ..recipe.pipeline import read_recipe

    raw = read_recipe(base)
    root = project_root(base.parent) / "outputs" / "sweeps" / name
    trials, rejected, valid, models = candidates(options, raw, base.parent, root, name)
    data = {
        k: file_sha256((base.parent / Path(v).expanduser()).resolve())
        for k, v in raw.get("data", {}).items()
        if k in DATA_SPLITS and v
    }
    plan = {
        "schema_version": 1,
        "name": name,
        "source": str(path),
        "base": str(base),
        "directory": str(root),
        "options": options,
        "trials": trials,
        "rejected": rejected,
        "valid": valid,
        "total": valid + len(rejected),
        "data": data,
        "models": models,
        "runtime": training_runtime(),
    }
    plan["fingerprint"] = digest(plan)
    return json.loads(json.dumps(plan, allow_nan=False))
