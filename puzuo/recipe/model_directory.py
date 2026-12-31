"""Read model.yaml and resolve the component files it explicitly references."""

from dataclasses import dataclass, field as dataclass_field, replace
import hashlib
import re
from pathlib import Path
from shlex import quote

from ..core import catalog
from ..core.registry import Registry, validate_contract, dependency_versions, parameters
from .pipeline import read_recipe, pipeline
from ..core.contracts import Conflict, DiagnosticError
from ..core.readouts import default_types, resolve_readout
from ..core.settings import DEFAULT_READOUT, QUESTION_LAYOUTS
from ..core.tasks import active_labels, read_task_labels
from ..core.templates import recipe_prompt
from .configuration import experiment_settings, model_config
from ..formats import DEFINITION_FORMAT, RUN_FILE

MODEL_FILE = "model.yaml"


@dataclass(frozen=True)
class ModelDirectory:
    root: Path
    name: str
    experiment: object
    sources: dict[str, Path]
    source_digests: dict[str, str]
    component_dir: Path
    explicit_fields: frozenset[str]
    origins: dict[str, str]
    distributed: dict = dataclass_field(default_factory=dict)


def reference(value, field):
    if isinstance(value, dict) and "name" in value:
        params = dict(value)
        name = catalog.component_name(params.pop("name"))
        if "options" not in params:
            return name, params
        if len(params) == 1 and isinstance(params["options"], dict):
            return name, dict(params["options"])
    if isinstance(value, str):
        return catalog.component_name(value), {}
    raise ValueError(
        f"{field}: select a public component name or use a mapping with name and options"
    )


@dataclass
class Selection:
    component_dir: Path
    sources: dict
    code: dict
    digests: dict

    data_components: dict = dataclass_field(default_factory=dict)

    origins: dict = dataclass_field(default_factory=dict)
    readers: dict = dataclass_field(default_factory=dict)
    distributed: dict = dataclass_field(default_factory=dict)
    selected_origins: dict = dataclass_field(default_factory=dict)
    registry: Registry = dataclass_field(init=False)

    def __post_init__(self):
        self.registry = Registry(self.component_dir, self.origins)

    def locate(self, group, name, field):
        origin, file = self.registry.resolve(group, name, field)
        if pin := self.registry.packs.get(origin, {}).get("version"):
            origin += f"=={pin}"
        self.selected_origins[f"{group}/{name}"] = origin
        return file.path

    def file(self, value, group, field):
        path = self.locate(group, value, field)
        content = path.read_bytes()
        name = catalog.data_component_name(group, path, content=content)
        if name != value:
            raise ValueError(f"{path}: component name changed while selecting {field}")
        digest = hashlib.sha256(content).hexdigest()
        self.sources[field] = path
        self.digests[field] = digest
        self.data_components[f"{group}/{name}"] = {"sha256": digest}
        return path, content

    def python(self, value, group, field, *, order=0, reuse=False):
        name, overrides = reference(value, field)
        reserved = {"type", "name", "path", "interface_version", "members"}
        if reserved & overrides.keys():
            raise ValueError(f"{field}: invalid component options")
        path = self.locate(group, name, field)
        item = catalog.python_code(group, path, name=name)
        key = (group, name)
        if key in self.code and not reuse:
            raise ValueError(f"{field}: duplicate component {group}/{name}")
        component = catalog.instantiate(item)
        validate_contract(group, name, component)
        options = {}
        if group not in ("heads", "backbones", "tasks", "readouts"):
            options = parameters(getattr(component, "parameters", {}), overrides, field)
            if hasattr(component, "validate"):
                component.validate(options)
        elif group != "heads" and overrides:
            raise ValueError(f"{field}: does not accept options")
        if key in self.code:
            return {"type": item.name, **overrides}
        deps = dependency_versions(getattr(component, "dependencies", ()))
        self.code[key] = replace(
            item,
            options=options,
            dependencies=deps,
            order=order,
            origin=self.selected_origins[f"{group}/{name}"]
            if f"{group}/{name}" in self.origins
            else None,
        )
        self.sources[field] = item.entry
        self.digests[field] = item.manifest()["files"]["__init__.py"]
        return {"type": item.name, **overrides}

    def template(self, name, layout, settings):
        path, content = self.file(name, "templates", "template")
        if path.parent.name != layout:
            raise DiagnosticError(
                Conflict.rule(
                    "template.layout",
                    "template",
                    f"template {name!r} is for question_layout {path.parent.name!r}, but the recipe selects {layout!r}",
                    fields=("template", "question_layout"),
                )
            )
        body = content.decode("utf-8")
        return {
            "name": name,
            "body": body,
            "prompt": recipe_prompt(body, layout, settings),
        }

    def labels(self, labels_name, types):
        path, content = self.file(labels_name, "labels", "labels")
        return active_labels(types, read_task_labels(path, content=content))


def merge_recipe(raw, changes):
    """Merge explicit user overrides while retaining siblings in recipe sections."""
    result = dict(raw)
    for key, value in changes.items():
        previous = raw.get(key)
        result[key] = (
            merge_recipe(previous, value)
            if isinstance(previous, dict)
            and isinstance(value, dict)
            and ("name" not in value or value["name"] == previous.get("name"))
            else value
        )
    return result


def load_model(config, *, require_train=True, changes=None, content=None):
    path = Path(config).expanduser().resolve()
    directory = path.is_dir()
    manifest = path / MODEL_FILE if directory else path
    if manifest.suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError(f"expected a model YAML file: {manifest}")
    root = manifest.parent
    if directory and not manifest.exists() and (root / RUN_FILE).is_file():
        raise ValueError(
            f"{root} is a training run. Use the original model recipe or resume with puzuo train --resume {quote(str(root))}."
        )
    manifest_content = manifest.read_bytes() if content is None else content
    raw = read_recipe(manifest, manifest_content, changes=changes)
    if raw.get("format") == DEFINITION_FORMAT:
        raise ValueError(
            f"{manifest} is a run snapshot. Use the original model recipe or resume with puzuo train --resume {quote(str(root))}."
        )
    if "components" in raw:
        raise ValueError(
            f"{manifest}: remove components from model.yaml; "
            "put project components in the project root's components/ directory"
        )
    component_dir = catalog.active_component_dir(root)
    origins = raw.pop("sources", {})
    if not isinstance(origins, dict) or not all(
        isinstance(k, str)
        and isinstance(v, str)
        and k.count("/") == 1
        and k.partition("/")[0] in catalog.SUFFIXES
        and v
        for k, v in origins.items()
    ):
        raise ValueError("sources must map group/name to a component source")
    selection = Selection(
        component_dir,
        {"model": manifest},
        {},
        {"model": hashlib.sha256(manifest_content).hexdigest()},
        origins=origins,
    )
    with catalog.using_components(selection.code):
        pipeline(raw, selection, root)
        return assemble(raw, root, manifest, selection, require_train)


def assemble(raw, root, manifest, selection, require_train):
    component_dir = selection.component_dir
    unknown = raw.keys() - {
        "name",
        "backbone",
        "types",
        "labels",
        "template",
        "readout",
        "head",
        "features",
        "network",
        "projector",
        "decoder",
        "heads",
        "task_losses",
        "data",
        "training",
        "output",
        "deployment",
        "question_layout",
        "prompt",
    }
    if unknown:
        raise ValueError(
            f"{manifest}: unknown fields: {', '.join(sorted(map(str, unknown)))}"
        )
    name = raw.get("name", root.name if manifest.name == MODEL_FILE else manifest.stem)
    if (
        not isinstance(name, str)
        or not name.strip()
        or name in {".", ".."}
        or re.search(r"[/\\\x00-\x1f]", name)
    ):
        raise DiagnosticError(
            Conflict(
                "recipe.invalid",
                "recipe",
                "name must be a single directory name",
                fields=("name",),
            )
        )

    backbone = raw.get("backbone", {})
    layout = raw.get("question_layout", "joint" if "decoder" in raw else "independent")
    if layout not in QUESTION_LAYOUTS:
        raise ValueError("question_layout must be independent or joint")
    readout = raw.get(
        "readout", "question-anchor" if layout == "joint" else DEFAULT_READOUT
    )
    try:
        selection.python(readout, "readouts", "readout")
        reader = resolve_readout(readout)
    except ValueError as exc:
        raise DiagnosticError(
            Conflict("readout.invalid", "readout", str(exc), fields=("readout",))
        ) from exc
    types = raw.get("types", default_types(reader))
    if isinstance(types, list):
        if not all(isinstance(t, str) for t in types) or len(set(types)) != len(types):
            raise ValueError("types must list distinct question types")
        for index, kind in enumerate(types):
            try:
                selection.python(kind, "tasks", f"tasks.{index}", order=index)
            except DiagnosticError as exc:
                raise ValueError(
                    f"types must list registered question types. {exc}"
                ) from exc
    template = selection.template(
        raw.get("template", layout), layout, raw.get("prompt", {})
    )
    labels = selection.labels(raw.get("labels", "standard"), types)
    from .structure import structure, route_losses

    head = structure(raw, selection, labels, reader)
    task_losses = route_losses(raw, selection, labels)
    components = model_config(
        {
            "question_layout": layout,
            "backbone": backbone,
            "types": types,
            "labels": labels,
            "template": template,
            "readout": {"type": readout},
            "head": head,
            **({"task_losses": task_losses} if task_losses else {}),
        },
        root,
    )

    data = raw.get("data", {})
    if not isinstance(data, dict) or (require_train and not data.get("train")):
        raise DiagnosticError(
            Conflict(
                "data.missing",
                "data",
                "data.train must point to a training JSONL file",
                fields=("data.train",),
            )
        )
    recipes_dir = next(
        (parent for parent in (root, *root.parents) if parent.name == "recipes"), None
    )
    output_root = recipes_dir.parent if recipes_dir is not None else root.parent
    experiment = experiment_settings(
        raw, root, components, default_output=output_root / "outputs" / name
    )
    if experiment.output_dir is None or experiment.output_dir == root:
        raise ValueError("output must be a separate directory from the model directory")
    if selection.readers:
        experiment.data["readers"] = selection.readers
    experiment.component_code = selection.code
    experiment.data_components = selection.data_components
    return ModelDirectory(
        root,
        name,
        experiment,
        selection.sources,
        selection.digests,
        component_dir,
        frozenset(raw),
        selection.selected_origins,
        selection.distributed,
    )
