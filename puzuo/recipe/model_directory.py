"""Read model.yaml and resolve the component files it explicitly references."""

from dataclasses import dataclass, field as dataclass_field
import hashlib
import re
from pathlib import Path
from shlex import quote

from ..core import catalog
from ..core.readouts import default_types, resolve_readout
from ..core.settings import DEFAULT_READOUT, QUESTION_LAYOUTS
from ..core.tasks import active_labels, read_task_labels
from ..core.templates import template_settings
from .configuration import definition, experiment_settings, local_path, model_config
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


def reference(value, field):
    if (
        isinstance(value, dict)
        and "name" in value
        and not value.keys() - {"name", "options"}
    ):
        options = value.get("options", {})
        if isinstance(options, dict):
            return catalog.component_name(value["name"]), options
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

    overlay: bool = False

    def locate(self, group, name, field):
        name = catalog.component_name(name)
        inspected = []
        for root in catalog.component_roots(self.component_dir, self.overlay):
            files = catalog.component_files(root, group)
            inspected.extend(files)
            path = catalog.component_source(root, group, name, files=files)
            if path is not None:
                return path
        if (
            group in catalog.PYTHON_GROUPS
            and catalog.load_extension(group, name) is not None
        ):
            return None
        raise catalog.missing_component(
            self.component_dir, group, name, field, inspected
        )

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

    def python(self, value, group, field):
        name, overrides = reference(value, field)
        reserved = {"type", "name", "path", "interface_version", "members"}
        if reserved & overrides.keys():
            raise ValueError(f"{field}: invalid component options")
        path = self.locate(group, name, field)
        if path is None:
            return {"type": name, **overrides}
        item = catalog.python_code(group, path, name=name)
        key = (group, name)
        self.code[key] = item
        self.sources[field] = item.entry
        self.digests[field] = item.manifest()["files"]["__init__.py"]
        return {"type": item.name, **overrides}

    def template(self, name, layout):
        path, content = self.file(name, "templates", "template")
        if path.parent.name != layout:
            raise ValueError(
                f"template {name!r} is for question_layout {path.parent.name!r}, but the recipe selects {layout!r}"
            )
        body = content.decode("utf-8")
        template_settings(body)
        return {"name": name, "body": body}

    def labels(self, labels_name, types):
        path, content = self.file(labels_name, "labels", "labels")
        return active_labels(types, read_task_labels(path, content=content))


def merge_recipe(raw, changes):
    """Apply a suggested YAML fragment while retaining siblings in recipe sections."""
    result = dict(raw)
    for key, value in changes.items():
        previous = raw.get(key)
        result[key] = (
            merge_recipe(previous, value)
            if isinstance(previous, dict) and isinstance(value, dict)
            else value
        )
    return result


def load_model(config, *, require_train=True, changes=None):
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
    manifest_content = manifest.read_bytes()
    raw = definition(manifest, content=manifest_content)
    if changes:
        raw = merge_recipe(raw, changes)
    if raw.get("format") == DEFINITION_FORMAT:
        raise ValueError(
            f"{manifest} is a run snapshot. Use the original model recipe or resume with puzuo train --resume {quote(str(root))}."
        )
    unknown = raw.keys() - {
        "name",
        "backbone",
        "types",
        "labels",
        "template",
        "readout",
        "head",
        "data",
        "training",
        "output",
        "components",
        "deployment",
        "question_layout",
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
        raise ValueError("name must be a single directory name")

    components_setting = (
        raw["components"]
        if "components" in raw
        else str(catalog.default_component_dir(root))
    )
    mode = None
    if isinstance(components_setting, dict):
        if components_setting.keys() != {"path", "mode"} or components_setting[
            "mode"
        ] not in ("overlay", "standalone"):
            raise ValueError(
                "components requires path and mode (overlay or standalone)"
            )
        mode, components_setting = (
            components_setting["mode"],
            components_setting["path"],
        )
    component_dir = local_path(components_setting, root, "components")
    if component_dir is None or not component_dir.is_dir():
        raise ValueError(f"components must name a directory: {component_dir}")
    selection = Selection(
        component_dir,
        {"model": manifest},
        {},
        {"model": hashlib.sha256(manifest_content).hexdigest()},
        overlay=catalog.overlay_enabled(component_dir, mode),
    )
    backbone = raw.get("backbone", {})
    layout = raw.get("question_layout", "independent")
    if layout not in QUESTION_LAYOUTS:
        raise ValueError("question_layout must be independent or joint")
    readout = selection.python(
        raw.get("readout", "question-anchor" if layout == "joint" else DEFAULT_READOUT),
        "readouts",
        "readout",
    )
    if "types" in raw:
        types = raw["types"]
    else:
        with catalog.using_components(selection.code):
            options = {key: value for key, value in readout.items() if key != "type"}
            reader = resolve_readout(readout["type"], options=options)
        types = default_types(reader)
    template = selection.template(raw.get("template", layout), layout)
    labels = selection.labels(raw.get("labels", "standard"), types)
    head = selection.python(raw.get("head", "linear"), "heads", "head")
    components = model_config(
        {
            "question_layout": layout,
            "backbone": backbone,
            "types": types,
            "labels": labels,
            "template": template,
            "readout": readout,
            "head": head,
        },
        root,
    )

    data = raw.get("data", {})
    if not isinstance(data, dict) or (require_train and not data.get("train")):
        raise ValueError("data.train must point to a training JSONL file")
    recipes_dir = next(
        (parent for parent in (root, *root.parents) if parent.name == "recipes"), None
    )
    output_root = recipes_dir.parent if recipes_dir is not None else root.parent
    experiment = experiment_settings(
        raw, root, components, default_output=output_root / "outputs" / name
    )
    if experiment.output_dir is None or experiment.output_dir == root:
        raise ValueError("output must be a separate directory from the model directory")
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
    )
