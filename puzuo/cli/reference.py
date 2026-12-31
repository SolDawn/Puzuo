"""Generate recipe contracts and Markdown without importing project implementations."""

from ..core.kinds import SLOTS
from ..core.discovery import available_components
from ..core.catalog import BUNDLED_COMPONENTS
from ..core.component_manifest import DEFAULT_COMPONENT_FILES
from pathlib import Path


def parameter_schema(parameters):
    required = [
        k for k, v in parameters.items() if v.get("required") and "default" not in v
    ]
    return {
        "type": "object",
        "additionalProperties": False,
        "required": required,
        "properties": {
            k: {attr: v for attr, v in rule.items() if attr != "required"}
            for k, rule in parameters.items()
        },
    }


def reference_schema(rows):
    """Refine the generic component schema when the implementation is known."""
    variants = []
    for row in rows:
        if "error" in row or "unresolved" in row:
            continue
        name = {"const": row["name"]}
        options = parameter_schema(row["parameters"])
        if (
            row["group"] == "heads"
            and row["source"] != "bundled"
            and not row["parameters"].keys() - {"initialization"}
        ):
            # Version-one heads may declare their options only through validate().
            options["additionalProperties"] = True
        variants.append(
            {
                "anyOf": [
                    *([name] if not options["required"] else []),
                    {
                        **options,
                        "properties": {"name": name, **options["properties"]},
                        "required": ["name", *options["required"]],
                    },
                    {
                        "type": "object",
                        "properties": {"name": name, "options": options},
                        "required": ["name", "options"],
                        "additionalProperties": False,
                    },
                ]
            }
        )
    return {"anyOf": variants} if variants else {"$ref": "#/$defs/component"}


def refine_schema(document, rows):
    for slot in SLOTS:
        if not slot.extension and slot.group != "heads":
            continue
        choices = reference_schema([r for r in rows if r["group"] == slot.public])
        if slot.group in ("encoders", "transforms"):
            fields = document["properties"]["network"]["properties"]["inputs"]["items"][
                "properties"
            ]
            fields[slot.kind] = (
                {
                    "anyOf": [
                        {
                            "type": "string",
                            "pattern": r"^(main|embedding|aux\.[0-9]+)$",
                        },
                        choices,
                    ]
                }
                if slot.group == "encoders"
                else choices
            )
            continue
        if slot.group == "blocks":
            document["properties"]["network"]["properties"]["nodes"]["items"][
                "properties"
            ]["block"] = choices
            continue
        if slot.group == "projectors":
            choices = projector_routes(choices)
        fields = document["properties"]
        *parents, key = slot.field.split(".")
        for parent in parents:
            fields = fields[parent]["properties"]
        if slot.multiple and slot.group != "losses":
            fields[key]["items"] = choices
        else:
            fields[key] = choices
        if slot.group == "losses":
            many = {"type": "array", "items": choices, "minItems": 1}
            fields["loss"] = {"anyOf": [choices, many]}
            fields["losses"] = many
        if slot.group == "heads":
            fields["heads"]["additionalProperties"] = choices
        if slot.group == "losses":
            fields["task_losses"]["additionalProperties"] = fields["loss"]
        if slot.group == "sources":
            document["$defs"]["dataInput"]["oneOf"][1]["properties"]["source"] = choices


def shipped(row):
    if row["source"] != "bundled":
        return False
    path = Path(row["path"])
    if path.is_dir():
        path /= "__init__.py"
    return path.relative_to(BUNDLED_COMPONENTS).as_posix() in DEFAULT_COMPONENT_FILES


def documentation(directory, language="en", *, bundled=False):
    zh = language == "zh"
    rows = [
        row
        for row in available_components(BUNDLED_COMPONENTS if bundled else directory)
        if row.get("name") and (not bundled or shipped(row))
    ]
    lines = [
        "# 配方零件索引" if zh else "# Recipe component index",
        "",
        "由 `puzuo components docs` 根据声明生成。参数以 `字段 (类型)` 展示，星号表示必填。"
        if zh
        else "Generated from declarations by `puzuo components docs`. An asterisk marks required parameters.",
        "",
    ]
    for slot in SLOTS:
        lines.extend([f"## {slot.zh if zh else slot.en} · `{slot.field}`", ""])
        methods = ", ".join(f"`{key}()`" for key in slot.methods) or slot.suffix
        if slot.group == "exporters":
            methods = "`save()` / `convert()` / `save_checkpoint()`"
        lines.extend(
            [
                f"`components/{slot.group}/` · v{slot.interface_version} · {methods}",
                "",
                "| 名称 | 来源 | 参数 | 依赖能力 |"
                if zh
                else "| Name | Source | Parameters | Requires |",
                "| --- | --- | --- | --- |",
            ]
        )
        for row in sorted(
            (r for r in rows if r["group"] == slot.public),
            key=lambda r: (r["name"], r["source"]),
        ):
            params = (
                ", ".join(
                    f"`{key}` ({rule.get('type', '?')})"
                    + ("*" if rule.get("required") and "default" not in rule else "")
                    for key, rule in row.get("parameters", {}).items()
                )
                or "—"
            )
            needs = (
                ", ".join(
                    sorted([*row.get("requires", []), *row.get("dependencies", [])])
                )
                or "—"
            )
            lines.append(f"| `{row['name']}` | {row['source']} | {params} | {needs} |")
        lines.append("")
    return "\n".join(lines)


def projector_routes(choices):
    link = {"anyOf": [{"const": "input"}, {"type": "integer", "minimum": 0}]}
    fields = {
        "from": link,
        "add": link,
        "when": {"type": "array", "items": {"type": "string"}, "minItems": 1},
    }
    for entry in choices.get("anyOf", []):
        for variant in entry.get("anyOf", []):
            if variant.get("type") == "object":
                variant["properties"].update(fields)
    return {
        "anyOf": [
            choices,
            {
                "type": "object",
                "required": ["share"],
                "additionalProperties": False,
                "properties": {"share": {"type": "integer", "minimum": 0}, **fields},
            },
        ]
    }
