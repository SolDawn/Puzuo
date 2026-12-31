"""Stage optional delivery files and publish them together with the verified model."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..recipe.configuration import file_sha256
from ..recipe.controls import (
    average_kind,
    verification,
)
from .deployment import (
    check_destination,
    provenance_path,
    publish_export,
    write_json,
    staged_hashes,
    staged_sha256,
)
from .verification import verify_artifact
from .formats import ExportContext, selected_format


def document(output, definition, checkpoint, temps, sample, device, fmt):
    target = fmt.name
    versions = definition["software"]
    packages = [
        "puzuo",
        "torch",
        "transformers",
        "safetensors",
        "peft",
        "tokenizers",
        "Jinja2",
        "torchao",
    ]
    requirements = [f"{k}=={versions[k]}" for k in packages if versions.get(k)]
    requirements.extend(getattr(fmt.plugin, "requirements", ()))
    card = {
        "name": definition["name"],
        "run_id": definition["run_id"],
        "checkpoint": checkpoint.name,
        "format": target,
        "tasks": definition["decision"]["types"],
        "temperature": temps,
        "data_sha256": {k: v["sha256"] for k, v in definition["data"].items()},
        "software": versions,
    }
    write_json(output / "model_card.json", card)
    (output / "requirements.txt").write_text("\n".join(requirements) + "\n")
    readme = f"# {card['name']}\n\nTasks: {', '.join(card['tasks'])}\n\n"
    if fmt.kind != "checkpoint":
        readme += "Import the API with `from puzuo import api`. Load this directory with `model = api.load_model(path)` and call `model.predict(request)`.\n"
    if instructions := getattr(fmt.plugin, "instructions", None):
        readme += instructions + "\n"
    if sample and fmt.kind != "checkpoint":
        from ..inference import DecisionModel
        from ..data.records import load_record_json

        request = load_record_json(sample.read_text(encoding="utf-8"))
        response = DecisionModel(output, device=device, trust_export_code=True).predict(
            request
        )
        write_json(output / "request.json", request)
        write_json(output / "response.json", response)
        readme += (
            "\nRun the included example from this directory and compare with `response.json`.\n\n"
            "```bash\npuzuo infer --model . --request request.json\n```\n"
        )
    (output / "README.md").write_text(readme)


def prepare_format(definition, target, precision, quantized, fmt=None, *, verify=False):
    """Check the requested conversion before loading or copying any weights."""
    config = definition["training"]
    if fmt is None:
        fmt, _ = selected_format({}, config, target)
    if fmt.kind != "native" and quantized:
        raise ValueError(
            "This export format needs unquantized native weights. For ONNX use export.precision."
        )
    config = {**config, "export_target": target}
    if precision:
        if target != "onnx":
            raise ValueError(
                "--precision requires ONNX format. For native export use --quantization."
            )
        config["export_precision"] = precision
    definition = {**definition, "training": config}
    fmt.check(definition, verify)
    if preflight := getattr(fmt.plugin, "preflight", None):
        preflight(definition, fmt.options)
    return definition


def deliver(
    save,
    checkpoint,
    base,
    output,
    device,
    definition,
    code,
    *,
    precision=None,
    verify=None,
    bundle=None,
    average=None,
    target=None,
    format_options=None,
    **options,
):
    check_destination(output)
    config = definition["training"]
    checks = verification(config.get("export_verify", False))
    if verify is not None:
        checks["enabled"] = verify
    average = average or config.get("export_average")
    if average:
        average_kind(average)
    fmt, code = selected_format(code, config, target, format_options)
    target = fmt.name

    quantized = options.get("quantization") or any(g == "quantizers" for g, _ in code)
    definition = prepare_format(
        definition, target, precision, quantized, fmt, verify=checks["enabled"]
    )
    bundle = config.get("export_bundle", False) if bundle is None else bundle
    if checks["enabled"] and checks["split"] not in definition["data"]:
        raise ValueError(
            f"export.verify needs data.{checks['split']}. Supply a labeled split before training."
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory(dir=output.parent, prefix=".delivery-") as tmp,
        staged_hashes(),
    ):
        staged = Path(tmp) / "model"
        sample = None
        if fmt.kind == "checkpoint":
            if (
                checks["enabled"]
                or average
                or quantized
                or options.get("sample") is not None
                or options.get("report") is not None
            ):
                raise ValueError(
                    f"{target} export requires original weights without verification, samples, calibration report or quantization"
                )
            fmt.plugin.save_checkpoint(
                ExportContext(target, staged, None, checkpoint, base, definition, code),
                fmt.options,
            )
            if not staged.is_dir() or not any(staged.iterdir()):
                raise ValueError(
                    f"exporters/{target} did not write a checkpoint package"
                )
            record = provenance_path(staged)
            record.parent.mkdir(exist_ok=True)
            write_json(
                record, {"run_id": definition["run_id"], "checkpoint": checkpoint.name}
            )
            method, temps = target, {}
        else:
            # A bundled example is run by document() after the original
            # model has been released. Avoid reloading it during save too.
            sample = options.pop("sample", None) if bundle else None
            method, temps = save(
                checkpoint,
                base,
                staged,
                device,
                definition,
                code,
                average=average,
                **options,
            )
            if fmt.kind == "portable":
                folder = staged / target
                folder.mkdir()
                fmt.plugin.convert(
                    ExportContext(
                        target, folder, staged, checkpoint, base, definition, code
                    ),
                    fmt.options,
                )
                if not any(p.is_file() for p in folder.rglob("*")):
                    raise ValueError(f"exporters/{target} did not write an artifact")
            if checks["enabled"]:
                verify_artifact(
                    checkpoint,
                    base,
                    staged,
                    device,
                    definition,
                    code,
                    temps,
                    checks,
                    average,
                    fmt,
                )
        if bundle or fmt.kind == "checkpoint":
            document(
                staged,
                definition,
                checkpoint,
                temps,
                sample,
                device,
                fmt,
            )
        if staged.is_symlink() or any(p.is_symlink() for p in staged.rglob("*")):
            raise ValueError("export package may not contain symlinks")
        if not provenance_path(staged).is_file():
            raise ValueError(
                f"exporters/{target} must save a native package or declare export_kind"
            )
        manifest = {
            str(p.relative_to(staged)): staged_sha256(p)
            for p in staged.rglob("*")
            if p.is_file()
        }
        write_json(staged / "manifest.json", manifest)
        record = provenance_path(staged)
        write_json(
            record,
            {
                **json.loads(record.read_text()),
                "format": target,
                "exporter": code["exporters", target].manifest(),
                "manifest_sha256": file_sha256(staged / "manifest.json"),
            },
        )
        publish_export(staged, output)
        return method, temps


def adapter_only(checkpoint, staged, definition):
    from shutil import copyfile
    from . import HEAD_FILE
    from ..runs.checkpoints import verify_files

    verify_files(checkpoint, weights_only=True)
    if definition["training"].get("lora_init", "").startswith("pissa"):
        raise ValueError("PiSSA requires the initial projection. Use merged export.")
    staged.mkdir()
    for name in ("adapter_config.json", "adapter_model.safetensors", HEAD_FILE):
        if not (checkpoint / name).is_file():
            raise ValueError("adapter format needs a non-sharded PEFT checkpoint")
        copyfile(checkpoint / name, staged / name)
    write_json(staged / "decision.json", definition["decision"])
    write_json(
        staged / "base.json",
        {k: definition["base"][k] for k in ("weights", "config_sha256", "tokenizer")},
    )
