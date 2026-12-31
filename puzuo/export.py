"""Export a trained run into a self-contained Puzuo checkpoint."""

import argparse
from contextlib import redirect_stdout
import json
import math
import sys


from .artifacts.adapter import checkpoint_id, load_checkpoint_model
from .artifacts.deployment import check_destination, deployment_config
from .artifacts.merged import save_merged
from .cache import cache_session
from .cli.terminal import fields, heading, location, quiet_progress, section
from .core.kinds import RUNTIME_GROUPS
from .core.backbones import local_tokenizer, runtime_device
from .core.catalog import using_components
from .core.quantization import for_export
from .artifacts.formats import export_directory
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
        directory, checkpoint = run_checkpoint(
            args.directory, best=getattr(args, "best", False)
        )
        definition = read_definition(directory)
        requested = getattr(args, "format", None)
        folder = export_directory(requested, args.quantization)
        overrides = getattr(args, "format_options", None)
        if overrides is not None:
            overrides = json.loads(overrides)
            if not isinstance(overrides, dict):
                raise ValueError("--format-options expects a JSON object")
        args.output = args.output or directory / folder
        check_destination(args.output)
        args.base = run_base(definition, args.base, verify_weights=args.verify_weights)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    if args.evaluation is not None and not args.evaluation.is_file():
        parser.error(f"evaluation report does not exist: {args.evaluation}")
    try:
        component_code = run_components(directory, definition)
        report = json.loads(args.evaluation.read_text()) if args.evaluation else None
        device = runtime_device(args.device)
        if sys.stdout.isatty():
            print(heading("Export", definition["name"]))
            print(fields("Checkpoint", location(checkpoint)))
            print(
                fields(
                    "Runtime",
                    device,
                    args.quantization
                    or next(
                        (n for g, n in component_code if g == "quantizers"),
                        "unquantized",
                    ),
                ),
                flush=True,
            )
        with redirect_stdout(sys.stderr), quiet_progress():
            method, temperatures = export_checkpoint(
                checkpoint,
                args.base,
                args.output,
                device,
                definition,
                component_code,
                precision=getattr(args, "precision", None),
                verify=getattr(args, "verify", None),
                bundle=getattr(args, "bundle", None),
                average=getattr(args, "average", None),
                target=requested,
                format_options=overrides,
                report=report,
                uncalibrated=args.uncalibrated,
                sample=args.sample,
                quantization=args.quantization,
                include_component_code=getattr(args, "include_component_code", False),
            )
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))
    if sys.stdout.isatty():
        print(fields("Tasks", ", ".join(definition["decision"]["types"])))
        print(fields("Calibration", method.replace("_", " ")))
        print(fields("Temperature", *(f"{k} {v:.4g}" for k, v in temperatures.items())))
        if args.sample:
            print(fields("Sample", "passed", location(args.sample)))
        verification = args.output / "reports" / "verification.json"
        if verification.is_file():
            print(fields("Verification", "passed", location(verification)))
        print(section("Export complete"))
        print(fields("Model", location(args.output)))
    else:
        print(f"Exported {args.output}")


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
    checkpoint, base, output, device, definition, component_code, **options
):
    from .artifacts.delivery import deliver

    return deliver(
        _export_checkpoint,
        checkpoint,
        base,
        output,
        device,
        definition,
        component_code,
        **options,
    )


def _export_checkpoint(
    checkpoint,
    base,
    output,
    device,
    definition,
    component_code,
    *,
    average=None,
    report=None,
    uncalibrated=False,
    sample=None,
    quantization=None,
    include_component_code=False,
):
    if average and report is not None:
        raise ValueError(
            "averaged weights require fresh calibration without --evaluation"
        )
    if type(include_component_code) is not bool:
        raise ValueError("include_component_code must be boolean")
    from .core.catalog import plugin

    component_code, quantization, quantizer, quantizer_options = for_export(
        component_code, quantization
    )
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
        "average": average,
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
    from .core.tuning import Lifecycle

    with using_components(component_code):
        tuner = Lifecycle(definition["training"]["backbone_tuning"])
        conditioned = getattr(tuner, "runtime_required", False)
        if conditioned and quantization:
            raise ValueError(
                "export this runtime adapter without post-training quantization"
            )
        # The quantizer takes a CPU state dict. Restore full shards there directly
        # so exporting on a GPU never needs space for the entire FP32 backbone.
        restore_cpu = (
            getattr(quantizer, "cpu_shard_restore", False)
            and tuner.mode == "full"
            and (checkpoint / "shards").is_dir()
        )
        restore_device = runtime_device("cpu") if restore_cpu else device
        model, head, profile = load_checkpoint_model(
            checkpoint,
            definition,
            restore_device,
            base,
            attention_backend="sdpa",
            cpu_shard_restore=restore_cpu,
            for_export=True,
        )
        from .artifacts.verification import apply_average

        apply_average(model, head, checkpoint, average, definition, base)
        auxiliaries = getattr(model, "puzuo_auxiliaries", ())
        media = getattr(model, "puzuo_media", {})
        if restore_cpu:
            head.module.to(device)
        tokenizer = local_tokenizer(base)
        if quantizer is not None:
            model = tuner.call("merge", model).eval()
            model = quantizer.quantize(model, device, quantizer_options)
            if media:
                model.puzuo_media = media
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
        if not quantization:
            merged = tuner.call("merge", model).eval()
        if auxiliaries:
            merged.puzuo_auxiliaries = auxiliaries
        if media:
            merged.puzuo_media = media
    if (
        merged.config.model_type != profile["model_type"]
        or merged.get_output_embeddings() is not None
    ):
        raise ValueError(
            f"expected a headless {profile['model_type']} decoder after merging"
        )
    runtime = {
        k: c
        for k, c in component_code.items()
        if k[0] in RUNTIME_GROUPS or (conditioned and k[0] == "tuners")
    }
    config["implementations"] = {
        f"{g}/{n}": {
            "sha256": code.fingerprint(),
            **({"origin": code.origin} if code.origin else {}),
            "options": code.options or {},
            "order": code.order,
            "dependencies": code.dependencies or {},
        }
        for (g, n), code in runtime.items()
    }
    with using_components(component_code):
        exporter, options = plugin("exporters", "merged")
        if getattr(exporter, "export_kind", "native") == "portable":
            from .core.catalog import default_plugin

            exporter, options = default_plugin("exporters", "merged"), {}
        exporter.save(
            save_merged,
            dict(
                output=output,
                backbone=merged,
                tokenizer=tokenizer,
                head=head.module,
                config=config,
                body=body,
                code=runtime if include_component_code else {},
                dependencies=dependencies,
                provenance=provenance,
                sample=sample,
                device=device,
            ),
            options,
        )
    return method, temps


if __name__ == "__main__":
    main()
