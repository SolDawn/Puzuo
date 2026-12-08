"""Write a self-contained decision model directory."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..core.catalog import save_components
from .head import save_head


def save_merged(
    output, backbone, tokenizer, head, spec, component_code, *, sample=None, device=None
):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".export-") as temp:
        out = Path(temp) / "checkpoint"
        backbone.config.puzuo_backbone_dtype = str(
            next(backbone.parameters()).dtype
        ).removeprefix("torch.")
        backbone.save_pretrained(out, max_shard_size="4GB")
        tokenizer.save_pretrained(out)
        save_head(out, head)
        save_components(out / "components", component_code)
        (out / "decision_config.json").write_text(
            json.dumps(spec, ensure_ascii=False, indent=2) + "\n"
        )
        if sample is not None:
            from ..data.records import load_record_json
            from ..inference import DecisionModel

            request = load_record_json(sample.read_text(encoding="utf-8"))
            DecisionModel(out, device=device).predict(request)
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"output already exists: {output}")
        out.rename(output)
