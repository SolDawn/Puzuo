"""Write a deployment directory and its adjacent provenance record."""

from pathlib import Path
from tempfile import TemporaryDirectory

from ..core.catalog import component_manifest, save_components
from ..recipe.configuration import file_sha256
from .deployment import (
    CONFIG_FILE,
    INTEGRITY_FILE,
    PROMPT_FILE,
    provenance_path,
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
):
    output.parent.mkdir(parents=True, exist_ok=True)
    record = provenance_path(output)
    if output.name.casefold() == record.parent.name:
        raise ValueError("the export directory cannot be named provenance")
    if output.exists() or output.is_symlink() or record.exists() or record.is_symlink():
        raise FileExistsError(f"export or provenance already exists for {output}")
    with TemporaryDirectory(dir=output.parent, prefix=".export-") as temp:
        staging = Path(temp)
        out = staging / "model"
        backbone.config.puzuo_backbone_dtype = str(
            next(backbone.parameters()).dtype
        ).removeprefix("torch.")
        backbone.save_pretrained(out, max_shard_size="4GB")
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
        pending = staging / "provenance.json"
        write_json(
            pending,
            {**provenance, "deployment_sha256": file_sha256(out / INTEGRITY_FILE)},
        )
        record.parent.mkdir(exist_ok=True)
        stream = record.open("xb")
        try:
            with stream:
                stream.write(pending.read_bytes())
            if output.exists() or output.is_symlink():
                raise FileExistsError(f"output already exists: {output}")
            out.rename(output)
        except BaseException:
            record.unlink(missing_ok=True)
            raise
