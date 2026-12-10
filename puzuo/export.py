"""Export a trained run into a self-contained Puzuo checkpoint."""

import argparse
import json
import math
import sys

from transformers import AutoTokenizer

from .artifacts.adapter import checkpoint_id, load_checkpoint_model
from .artifacts.deployment import deployment_config
from .artifacts.merged import save_merged
from .cache import cache_session
from .core.backbones import runtime_device
from .core.catalog import using_components
from .core.quantization import int8_config, quantize_backbone
from .core.templates import DecisionPrompt
from .runs.checkpoints import run_checkpoint
from .runs.snapshot import (
    registered_dependencies,
    run_split,
    read_definition,
    run_base,
    run_components,
)


def main(argv=None, *, prog=None):
    from .cli.main import export_arguments

    parser = export_arguments(prog)
    args = parser.parse_args(argv) if not isinstance(argv, argparse.Namespace) else argv
    try:
        directory, checkpoint = run_checkpoint(args.directory)
        definition = read_definition(directory)
        args.output = args.output or directory / (
            "export-int8" if args.quantization else "export"
        )
        args.base = run_base(definition, args.base, verify_weights=args.verify_weights)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    if args.evaluation is not None and not args.evaluation.is_file():
        parser.error(f"evaluation report does not exist: {args.evaluation}")
    try:
        component_code = run_components(directory, definition)
        report = json.loads(args.evaluation.read_text()) if args.evaluation else None
        device = runtime_device(args.device)
        print(f"Exporting on {device}", file=sys.stderr)
        export_checkpoint(
            checkpoint,
            args.base,
            args.output,
            device,
            definition,
            component_code,
            report=report,
            uncalibrated=args.uncalibrated,
            sample=args.sample,
            quantization=args.quantization,
            include_component_code=getattr(args, "include_component_code", False),
        )
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))


def report_temperatures(report, source_checkpoint, choice_strategy, digest, types):
    if report is None:
        return {"default": 1.0}
    if "model" in report:
        raise ValueError("--evaluation requires a report from the training checkpoint")
    if report.get("artifact_id") != source_checkpoint:
        raise ValueError("--evaluation belongs to a different checkpoint")
    if (
        report.get("choice_strategy") != choice_strategy
        or report.get("calibration_sha256") != digest
    ):
        raise ValueError(
            "--evaluation uses a different choice policy or calibration dataset"
        )
    temps = report["temperature"]
    if (
        not isinstance(temps, dict)
        or temps.get("default") != 1.0
        or temps.keys() - {"default", *types}
        or any(
            type(value) not in (int, float) or not math.isfinite(value) or value <= 0
            for value in temps.values()
        )
    ):
        raise ValueError("temperatures must be finite positive numbers")
    return temps


@cache_session()
def export_checkpoint(
    checkpoint,
    base,
    output,
    device,
    definition,
    component_code,
    *,
    report=None,
    uncalibrated=False,
    sample=None,
    quantization=None,
    include_component_code=False,
):
    if type(include_component_code) is not bool:
        raise ValueError("include_component_code must be boolean")
    if quantization not in (None, "int8"):
        raise ValueError(f"unsupported export quantization: {quantization}")
    quantization_config = int8_config() if quantization == "int8" else None
    spec = dict(definition["decision"])
    calibration = definition["data"].get("calibration")
    digest = calibration["sha256"] if calibration and not uncalibrated else None
    source_checkpoint = checkpoint_id(checkpoint, definition)
    temps = report_temperatures(
        report,
        source_checkpoint,
        spec["deployment"]["choice_strategy"],
        digest,
        spec["types"],
    )

    if spec.get("attention", "causal") != definition["prepared_header"]["attention"]:
        raise ValueError(
            "the deployment template must use the attention mode used during training"
        )
    dependencies = registered_dependencies(definition)
    spec["deployment"] = dict(spec["deployment"])
    method = (
        "evaluation_report" if report is not None else "fitted" if digest else "unit"
    )
    provenance = {
        "run_id": definition["run_id"],
        "decision_sha256": definition["decision_sha256"],
        "checkpoint": source_checkpoint,
        "calibration": {"method": method, "source_sha256": digest},
        "training": definition["training"],
        "training_components": spec["components"],
        "component_sha256": spec.get("data_components", {}),
        "python_components": spec.get("component_code", {}),
        "data_sha256": {
            split: info["sha256"] for split, info in definition["data"].items()
        },
        "base": {
            key: definition["base"][key]
            for key in ("weights", "config_sha256", "tokenizer")
        },
        "dependencies": dependencies,
        "software": definition["software"],
    }
    # Merging weights performs no model forward and works without the training-time kernels.
    with using_components(component_code):
        # The quantizer takes a CPU state dict. Restore full shards there directly
        # so exporting on a GPU never needs space for the entire FP32 backbone.
        sharded_int8 = (
            quantization_config is not None
            and definition["training"]["backbone_tuning"] == "full"
            and (checkpoint / "shards").is_dir()
        )
        restore_device = runtime_device("cpu") if sharded_int8 else device
        model, head, profile = load_checkpoint_model(
            checkpoint,
            definition,
            restore_device,
            base,
            attention_backend="sdpa",
            cpu_shard_restore=sharded_int8,
        )
        if sharded_int8:
            head.module.to(device)
        tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
        if quantization_config is not None:
            if definition["training"]["backbone_tuning"] == "lora":
                model = model.merge_and_unload(safe_merge=True)
            model = quantize_backbone(model, device, quantization_config)
            spec["deployment"]["quantization"] = quantization
        if digest and report is None:
            from .evaluate import calibration_temperatures
            from .core.tasks import resolve_tasks

            path = run_split(
                checkpoint.parent.parent,
                definition,
                "calibration",
                evaluation=True,
                base=base,
            )
            header = definition["prepared_header"]
            tasks = resolve_tasks(header["head_rows"])
            temps = calibration_temperatures(
                path,
                model,
                head,
                tokenizer,
                device,
                definition["training"]["eval_batch_size"],
                header,
                tasks,
                spec["deployment"]["choice_strategy"],
            )
        spec["temperature"] = temps
        prompt = DecisionPrompt(tokenizer, spec)
        config, body = deployment_config(
            spec, definition["name"], prompt, candidate_only=head.candidate_only
        )
        if code := component_code.get(("heads", config["head"]["type"])):
            config["head"]["implementation_sha256"] = code.fingerprint()
        merged = model
        if not quantization and definition["training"]["backbone_tuning"] == "lora":
            merged = model.merge_and_unload(safe_merge=True).eval()
    if (
        merged.config.model_type != profile["model_type"]
        or merged.get_output_embeddings() is not None
    ):
        raise ValueError(
            f"expected a headless {profile['model_type']} decoder after merging"
        )
    save_merged(
        output,
        merged,
        tokenizer,
        head.module,
        config,
        body,
        component_code if include_component_code else {},
        dependencies,
        provenance,
        sample=sample,
        device=device,
    )
    print(f"Exported {output}")


if __name__ == "__main__":
    main()
