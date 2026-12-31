"""Verify a component in a separate project, including snapshot-only resume."""

import ast
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

import yaml

from ..core import catalog
from ..core.registry import Registry, validate_contract


def starter(group, name, cls):
    if group == "backbones":
        body = f'''from puzuo.plugins import TransformersBackbone

class {cls}(TransformersBackbone):
    """Adapt a local Transformers checkpoint. Set model_types to its config.json model_type."""
    interface_version = 1
    model_types = ("{name}",)
    lora_target_modules = ("q_proj", "k_proj", "v_proj", "o_proj")
'''
    elif group == "tuners":
        body = f'''from puzuo.plugins import ParameterTuner

class {cls}(ParameterTuner):
    """Select normalization parameters for fine-tuning."""
    interface_version = 1
    mode = "partial"
    parameters = {{"lr": {{"type": "number", "exclusiveMinimum": 0}}}}

    def select(self, name, parameter, options):
        return "norm" in name.lower() and parameter.ndim == 1
'''
    elif group == "tasks":
        body = f'''from puzuo.plugins import CategoricalTask

class {cls}(CategoricalTask):
    """Named options with one or more accepted answers."""
    interface_version = 1
    requires = ["head.option_scores"]
'''
    elif group == "metrics":
        body = f'''class {cls}:
    """Average probability assigned to acceptable answers."""
    interface_version = 1
    direction = "max"

    def compute(self, probabilities, counts, targets, summary, options):
        return (probabilities * targets).sum(-1).mean().item()
'''
    else:
        files = catalog.component_files(catalog.BUNDLED_COMPONENTS, group)
        # Generate standalone examples even when a new, specialized implementation
        # is declared first or inherits behavior from a local class.
        examples = {
            "samplers": "random",
            "processors": "normalize",
            "losses": "nll",
            "optimizers": "adamw",
            "schedulers": "constant",
            "blocks": "project",
            "projectors": "linear",
            "fusions": "mean",
        }
        name_hint = examples.get(group)
        file = next((f for f in files if name_hint in f.declarations), files[0])
        first = (
            file.declarations.get(name_hint) or next(iter(file.declarations.values()))
        ).id
        nodes = [
            n
            for n in file.body
            if isinstance(n, (ast.Import, ast.ImportFrom))
            or (isinstance(n, ast.ClassDef) and n.name == first)
        ]
        body = "\n\n".join(ast.unparse(node) for node in nodes).replace(
            f"class {first}", f"class {cls}"
        )
    return f'{body}\n\nCOMPONENTS = {{"{name}": {cls}}}\n'


def smoke(group, name, weights=None, recipe=None, device="cpu"):
    from ..workflow import train, export, load_model
    from ..recipe.model_directory import load_model as parse

    directory = catalog.active_component_dir(recipe.parent if recipe else None)
    from ..recipe.pipeline import read_recipe

    path = recipe / "model.yaml" if recipe and recipe.is_dir() else recipe
    origins = read_recipe(path).get("sources", {}) if path else {}
    _, file = Registry(directory, sources=origins).resolve(group, name)
    if group in catalog.PYTHON_GROUPS:
        item = catalog.python_code(group, file.path, name=name)
        validate_contract(group, name, catalog.instantiate(item))
    result = {"group": group, "name": name, "contract": "passed"}
    if weights and recipe:
        raise ValueError("choose --weights or --recipe")
    if not weights and not recipe:
        return result
    if weights and group == "backbones":
        model_type = json.loads((weights / "config.json").read_bytes()).get(
            "model_type"
        )
        if model_type not in getattr(catalog.instantiate(item), "model_types", (name,)):
            raise ValueError(
                f"backbones/{name} does not declare {model_type!r} in model_types. Choose matching weights or update the adapter."
            )
    with TemporaryDirectory(prefix="puzuo-test-") as folder:
        root = Path(folder)
        (root / "pyproject.toml").touch()
        if directory != catalog.BUNDLED_COMPONENTS:
            copytree(directory, root / "components")
        if not recipe:
            if group != "backbones":
                raise ValueError("use --recipe to test the chosen combination")
            recipe = example(root, name, weights)
        parsed = parse(recipe)
        if not selected(group, name, parsed.experiment):
            raise ValueError(f"{recipe} does not select {group}/{name}")
        from ..data.sources import processed_records

        with catalog.using_components(parsed.experiment.component_code):
            example_record = next(
                processed_records(
                    parsed.experiment.data_files["train"],
                    parsed.experiment.data.get("readers", {}).get("train"),
                ),
                None,
            )
        if not example_record:
            raise ValueError("no training samples remain after preprocessing")
        sample = {key: example_record[1][key] for key in ("state", "questions")}
        settings = {
            "output": str(root / "runs"),
            "training.epochs": 2,
            "training.gradient_accumulation": 1,
            # A batch of one removes every negative from a retrieval smoke test.
            "training.batch_size": smoke_batch_size(parsed.experiment),
            "training.save_total_limit": 2,
            "training.export_on_finish": False,
        }
        if "cosine_warmup_ratio" in parsed.experiment.training:
            settings["training.cosine_schedule_steps"] = 2
        run = train(recipe, device=device, max_steps=1, save_steps=1, settings=settings)
        resumed = train(resume=run, device=device, max_steps=2, save_steps=1)
        full = train(
            recipe, device=device, max_steps=2, save_steps=1, settings=settings
        )

        def predict(run):
            path = export(run, device=device, include_component_code=True)
            return load_model(path, device=device, trust_export_code=True).predict(
                sample
            )["answers"]

        verify(predict(resumed), predict(full))
        result.update(
            training="passed",
            checkpoint="passed",
            resume="passed",
            export="passed",
            prediction="consistent",
        )
        return result


def smoke_batch_size(experiment):
    for (group, _), code in experiment.component_code.items():
        if group == "losses" and getattr(
            catalog.instantiate(code), "batch_negatives", False
        ):
            return experiment.training["batch_size"]
    return 1


def selected(group, name, experiment):
    if group in catalog.PYTHON_GROUPS:
        return (group, name) in experiment.component_code
    return f"{group}/{name}" in experiment.data_components


def verify(left, right):
    import math

    if isinstance(left, dict) and left.keys() == right.keys():
        for k, v in left.items():
            verify(v, right[k])
    elif isinstance(left, list) and len(left) == len(right):
        for a, b in zip(left, right, strict=True):
            verify(a, b)
    elif isinstance(left, float) and math.isclose(
        left, right, abs_tol=1e-5, rel_tol=1e-4
    ):
        return
    elif left != right:
        raise ValueError(
            f"resumed prediction differs from uninterrupted training: {left} vs {right}"
        )


def example(root, name, weights):
    row = {
        "state": "A complete application.",
        "questions": {
            "check": {
                "type": "noul",
                "instructions": "Is the application complete?",
                "criteria": {"false": "Incomplete", "true": "Complete"},
            }
        },
        "targets": {"check": True},
    }
    (root / "train.jsonl").write_text(json.dumps(row) + "\n")
    path = root / "model.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "tasks": ["noul"],
                "backbone": {"path": str(weights.resolve()), "adapter": name},
                "data": {"train": "train.jsonl"},
            }
        )
    )
    return path
