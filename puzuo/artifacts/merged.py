"""Write a deployment directory and its adjacent provenance record."""

from pathlib import Path
from tempfile import TemporaryDirectory

from ..core.catalog import component_manifest, save_components
from ..recipe.configuration import file_sha256
from .deployment import (
    CONFIG_FILE,
    INTEGRITY_FILE,
    PROMPT_FILE,
    check_destination,
    provenance_path,
    publish_export,
    write_integrity,
    write_json,
)
from .head import save_head


def save_merged(
    output,
    backbone,
    tokenizer,
    head,
    config,
    body,
    code,
    dependencies,
    provenance,
    *,
    sample=None,
    device=None,
    max_shard_size="4GB",
):
    check_destination(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".export-") as temp:
        staging = Path(temp)
        out = staging / "model"
        backbone.config.puzuo_backbone_dtype = str(
            next(backbone.parameters()).dtype
        ).removeprefix("torch.")
        backbone.save_pretrained(out, max_shard_size=max_shard_size)
        from ..core.ensemble import save_auxiliaries

        save_auxiliaries(backbone, out, max_shard_size)
        tokenizer.save_pretrained(out)
        save_head(out, head)
        if code:
            save_components(out / "components", code)
            config["python_components"] = component_manifest(code)
        if dependencies:
            config["extensions"] = {
                name: {key: info[key] for key in ("entry_point", "package", "version")}
                for name, info in dependencies.items()
            }
        (out / PROMPT_FILE).write_text(body, encoding="utf-8")
        write_json(out / CONFIG_FILE, config)
        write_integrity(out)
        if sample is not None:
            from ..data.records import load_record_json
            from ..inference import DecisionModel

            request = load_record_json(sample.read_text(encoding="utf-8"))
            DecisionModel(out, device=device, trust_export_code=bool(code)).predict(
                request
            )
        pending = provenance_path(out)
        pending.parent.mkdir()
        write_json(
            pending,
            {**provenance, "deployment_sha256": file_sha256(out / INTEGRITY_FILE)},
        )
        publish_export(out, output)
