"""Resolve export components from the training snapshot or an explicit override."""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ..core import catalog
from ..core.registry import parameters, validate_contract


@dataclass(frozen=True)
class ExportContext:
    """Paths live only during conversion. Write the target under output."""

    name: str
    output: Path
    native: Path | None
    checkpoint: Path
    base: Path
    definition: dict
    components: dict

    def classifier(self):
        """Build a CPU tensor classifier for exporters declaring classifier=True."""
        from .portable import build_classifier

        return build_classifier(self)[0]


@dataclass(frozen=True)
class Format:
    name: str
    plugin: Any
    options: dict

    @property
    def kind(self):
        return getattr(self.plugin, "export_kind", "native")

    def check(self, definition, verify=False):
        spec = definition["decision"]
        training = definition["training"]
        if (
            self.kind == "portable"
            and verify
            and not callable(getattr(self.plugin, "load_logits", None))
        ):
            raise ValueError(
                f"exporters/{self.name} requires load_logits for verification"
            )
        if getattr(self.plugin, "classifier", False):
            check_classifier(
                spec, spec["components"]["backbone"]["profile"]["model_type"], self.name
            )
        if self.kind == "checkpoint" and (verify or training.get("export_average")):
            raise ValueError(
                f"exporters/{self.name} needs unaveraged checkpoints without verification"
            )
        if validate := getattr(self.plugin, "validate_plan", None):
            validate(spec, training, self.options)


def selected_format(code, training, requested=None, overrides=None):
    """A pinned exporter wins unless the caller explicitly selects another one."""
    from ..recipe.model_directory import Selection

    code = dict(code)
    existing = next((c for (g, _), c in code.items() if g == "exporters"), None)
    name = catalog.component_name(
        requested
        if requested is not None
        else training.get("export_target", existing.name if existing else "merged")
    )
    if overrides is not None and not isinstance(overrides, dict):
        raise ValueError("--format-options expects a JSON object")
    if not existing or existing.name != name:
        if existing:
            del code["exporters", existing.name]
        # Old snapshots stored a built-in conversion target alongside 'merged'.
        directory = (
            catalog.active_component_dir()
            if requested is not None
            else catalog.BUNDLED_COMPONENTS
        )
        Selection(directory, {}, code, {}).python(
            {"name": name, "options": overrides or {}}, "exporters", "export.format"
        )
    elif overrides:
        factory = catalog.instantiate(existing)
        opts = parameters(
            getattr(factory, "parameters", {}),
            {**(existing.options or {}), **overrides},
            "export.format",
        )
        if hasattr(factory, "validate"):
            factory.validate(opts)
        code["exporters", name] = replace(existing, options=opts)
    entry = code["exporters", name]
    plugin = catalog.instantiate(entry)
    validate_contract("exporters", name, plugin)
    return Format(name, plugin, entry.options or {}), code


def export_directory(target, quantization):
    from ..core.quantization import export_folder

    if target is not None and target != "merged":
        return "export-" + catalog.component_name(target)
    return export_folder(quantization)


FAMILIES = (
    "bert",
    "distilbert",
    "electra",
    "roberta",
    "xlm-roberta",
    "qwen2",
    "qwen3",
    "llama",
)
READOUTS = ("question-mean", "question-last", "question-anchor")
HEADS = ("linear", "mlp")
PROJECTORS = ("linear", "layernorm", "rmsnorm", "dropout")


def classifier_limit(selection):
    for group, allowed in (
        ("backbones", FAMILIES),
        ("readouts", READOUTS),
        ("heads", HEADS),
        ("projectors", PROJECTORS),
    ):
        value = selection.get(group)
        if value and any(
            x not in allowed for x in (value if isinstance(value, list) else [value])
        ):
            return f"Unsupported {group}: {value}. Choose from {', '.join(allowed)} or use merged."
    if any(
        selection.get(k)
        for k in ("encoders", "transforms", "blocks", "fusions", "decoders")
    ):
        return "Export requires a single stream with sequential projections. Use merged for custom graphs."
    return None


def check_classifier(spec, family, name):
    head = spec["components"]["head"]
    graph = head.get("graph") or {}
    if reason := classifier_limit(
        {
            "backbones": family,
            "readouts": spec["readout"],
            "heads": head["type"],
            "projectors": [p["name"] for p in graph.get("projector", ())],
        }
    ):
        raise ValueError(f"export.format {name}: {reason}")
    if any(
        graph.get(k)
        for k in ("layers", "backbones", "network", "branches", "decoder", "fusion")
    ) or any(link for link in graph.get("connections", ())):
        raise ValueError(
            f"export.format {name} needs a single stream with sequential projections. Use merged for custom graphs."
        )


def format_choices(rows, definition):
    """Static decisions only. Browsing a run must never execute exporter code."""
    training = definition.get("training", {})
    spec = definition.get("decision", {})
    records = spec.get("component_code", {})
    result = []
    for row in rows:
        if row["group"] != "exporters":
            continue
        name = row["name"]
        reason = row.get("error") or row.get("unresolved")
        if not reason and spec:
            try:
                if row.get("classifier"):
                    check_classifier(
                        spec,
                        spec["components"]["backbone"]["profile"]["model_type"],
                        name,
                    )
                if name == "adapter":
                    if training.get("lora_init", "").startswith("pissa"):
                        raise ValueError("PiSSA needs merged weights.")
                    if (
                        training.get("backbone_tuning") in ("full", "frozen")
                        or training.get("trainable") == "head"
                    ):
                        raise ValueError("This run has no PEFT adapter.")
                if row.get("export_kind", "native") != "native" and any(
                    k.startswith("quantizers/") for k in records
                ):
                    raise ValueError("This run selects a native quantizer.")
            except ValueError as exc:
                reason = str(exc)
        result.append(
            {
                "name": name,
                "label": row.get("label", name),
                "description": row.get("description", ""),
                "parameters": row.get("parameters", {}),
                "options": records.get("exporters/" + name, {}).get("options", {}),
                "kind": row.get("export_kind", "native"),
                "reason": str(reason) if reason else None,
            }
        )
    return result
