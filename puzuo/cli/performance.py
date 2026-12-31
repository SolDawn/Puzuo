"""Measure a recipe and compare local training configurations."""

import argparse
import json
from pathlib import Path

from .terminal import fields, heading, section
from ..recipe.pipeline import overrides
from ..analysis import analyze
from ..profiling import profile, tune


def show_architecture(report):
    info = report["architecture"]
    print(heading(f"Puzuo  /  Analyze  /  {report['model_type']}"))
    for key in ("parameters", "trainable", "frozen"):
        print(fields(key.title(), f"{info[key]:,}"))
    print(fields("LoRA", len(info["injections"]), "injected modules"))
    print(section("Model structure"))
    for row in info["tree"]:
        if row["depth"] < 9:
            print(
                "  "
                + "  " * row["depth"]
                + f"{row['name']} · {row['class']}  {row['parameters']:,}  "
                + " ".join(map(str, row["shapes"].values()))
            )
    print(section("Shapes and estimates"))
    for name, shape in report["shapes"].items():
        print(fields(name, " × ".join(map(str, shape))))
    layout = report["parallelism"]
    print(
        fields(
            "Per rank",
            layout["strategy"],
            f"{layout['world_size']} ranks",
            f"effective batch {layout['effective_batch']}",
        )
    )
    for name, size in report["memory_bytes"].items():
        print(fields(name, f"{size / 2**30:.3f} GiB"))
    print(
        fields(
            "Work",
            f"{report['estimated_flops']:.3g} FLOP",
            f"{report['steps']} steps",
            f"{report['estimated_compute_seconds']:.2f} s at {report['assumed_tflops']} TFLOP/s",
        )
    )
    print(fields("Tokens", report["tokens"]["total"], "p95", report["tokens"]["p95"]))
    print(report["assumptions"])
    for warning in report["warnings"]:
        print(fields("Warning", warning))


def main(argv=None, *, prog):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--device")
    parser.add_argument("--set", action="append", dest="settings", default=[])
    action = prog.split()[-1]
    if action == "analyze":
        parser.add_argument("--tflops", type=float)
    else:
        parser.add_argument("--steps", type=int, default=3)
    if action == "tune":
        parser.add_argument("--lr-find", choices=["head_lr", "lora_lr", "backbone_lr"])
        parser.add_argument(
            "--objective",
            choices=["speed", "memory", "stable", "quality", "balanced"],
            default="speed",
        )
        parser.add_argument("--trials", type=int, default=4)
        parser.add_argument("--margin", type=float, default=0.15)
    args = parser.parse_args(argv)
    try:
        if action == "analyze":
            report = analyze(
                args.recipe,
                device=args.device,
                settings=overrides(args.settings),
                tflops=args.tflops,
            )
            if not args.json:
                show_architecture(report)
                return
        else:
            settings = overrides(args.settings, flat=True)
            if action == "profile":
                report = profile(
                    args.recipe, device=args.device, steps=args.steps, settings=settings
                )
            else:
                report = tune(
                    args.recipe,
                    device=args.device,
                    steps=args.steps,
                    settings=settings,
                    margin=args.margin,
                    trials=args.trials,
                    lr_find=args.lr_find,
                    objective=args.objective,
                )
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            show_measurements(action, report)
        if action == "tune" and not report["best"]:
            parser.exit(2)
    except (OSError, RuntimeError, ValueError, ImportError) as exc:
        parser.error(str(exc))


def show_measurements(action, report):
    print(heading(f"Puzuo  /  {action.title()}"))
    for i, row in enumerate(report.get("trials", [report]), 1):
        print(section(f"Trial {i}"))
        if "error" in row:
            print(row["error"])
            continue
        print(
            fields(
                "Throughput",
                f"{row['questions_per_second']:.2f} q/s",
                f"{row['tokens_per_second']:.1f} tokens/s",
                f"{row['peak_bytes'] / 2**30:.2f} GiB",
            )
        )
        if row.get("last_loss") is not None:
            print(fields("Last loss", row["last_loss"], json.dumps(row["settings"])))
        for key, value in row["seconds"].items():
            print(fields(key, f"{value:.4f} s"))
        for suggestion in row["suggestions"]:
            print(fields("Suggestion", suggestion))
    if action == "tune":
        print(
            fields(
                "Recommended",
                json.dumps(report["recommended"])
                if report["best"]
                else "No trial met the memory margin",
            )
        )
