"""Puzuo 铺作 · 模型组装与训练框架
A Framework for Model Assembly and Training

Compose backbones, layers and task heads in YAML.
Train, evaluate and export models for text and multimodal tasks."""

import argparse
from importlib import import_module
from pathlib import Path
import sys


COMMANDS = {
    "extract-embeddings": (
        "cli.embeddings",
        "Extract a frozen embedding table and tokenizer from local safetensors.",
    ),
    "models": ("models", "Register and inspect versioned local deployment copies."),
    "serve": ("serving", "Serve a local model with bounded dynamic batching."),
    "data": ("cli.data", "Inspect, render, split and convert datasets."),
    "errors": ("cli.errors", "Filter predictions and compare errors across models."),
    "plan": (
        "cli.plan",
        "Show resolved components, execution paths and resource settings.",
    ),
    "analyze": (
        "cli.performance",
        "Inspect module shapes, trainable parameters and estimated GPU memory.",
    ),
    "profile": (
        "cli.performance",
        "Measure real forward, backward and optimizer time.",
    ),
    "tune": (
        "cli.performance",
        "Benchmark isolated training trials and recommend settings.",
    ),
    "config": ("cli.config", "Resolve, compare or inspect recipe schemas."),
    "doctor": ("cli.config", "Inspect environment, devices, components and storage."),
    "dashboard": (
        "dashboard.server",
        "Open the workbench locally or on a trusted LAN.",
    ),
    "init": ("cli.init", "Build and check a model.yaml interactively."),
    "check": ("check", "Validate a recipe and preview scoring positions."),
    "train": ("training.runner", "Train a model and print its run directory."),
    "evaluate": ("evaluate", "Evaluate a saved checkpoint on labeled data."),
    "export": ("export", "Export a trained model for inference."),
    "infer": ("inference", "Answer a JSON request with an exported model."),
    "inspect": (
        "data.inspect",
        "Inspect label distributions and overlap in raw datasets.",
    ),
    "components": (
        "cli.components",
        "Browse framework support and manage project components.",
    ),
    "runs": ("runs.inspect", "Search, annotate, compare and report training runs."),
    "sweep": ("cli.sweep", "Search component combinations and rank trials."),
    "cache": ("cache", "Measure and prune the local cache."),
}


def train_arguments(prog):
    parser = argparse.ArgumentParser(prog=prog, description=COMMANDS["train"][1])
    parser.add_argument(
        "model",
        type=Path,
        nargs="?",
        help="recipe YAML or directory containing model.yaml (omit for snapshot resume)",
    )
    parser.add_argument("--set", action="append", dest="settings", metavar="KEY=VALUE")
    parser.add_argument("--base", type=Path, help="relocated base for snapshot resume")
    parser.add_argument(
        "--gpus", help="visible CUDA indices, e.g. 0,2 or auto for all visible GPUs"
    )
    parser.add_argument("--nodes", type=int, default=1, help="number of training hosts")
    parser.add_argument("--node-rank", type=int, default=0, help="zero-based host rank")
    parser.add_argument(
        "--master-addr", help="address of rank zero for a multi-node job"
    )
    parser.add_argument("--master-port", type=int, default=29500)
    parser.add_argument(
        "--run-id", help="unique shared launch ID for multi-node restart"
    )
    parser.add_argument(
        "--max-restarts",
        type=int,
        default=0,
        help="restart failed workers and resume the last complete checkpoint",
    )
    parser.add_argument(
        "--save-steps", type=int, help="save training state every N optimizer steps"
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help="resume from a run directory or a specific checkpoint",
    )
    parser.add_argument(
        "--eval-steps", type=int, help="validate every N optimizer steps"
    )
    parser.add_argument(
        "--device", help="torch device (default: CUDA when available, otherwise CPU)"
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        help="total optimizer steps, including steps already completed",
    )
    parser.add_argument(
        "--best",
        action="store_true",
        help="select the best validation checkpoint from --resume RUN",
    )
    return parser


def evaluate_arguments(prog):
    parser = argparse.ArgumentParser(prog=prog, description=COMMANDS["evaluate"][1])
    parser.add_argument(
        "directory", type=Path, help="training run, checkpoint, or export directory"
    )
    dataset = parser.add_mutually_exclusive_group()
    dataset.add_argument(
        "--split", help="recorded split(s), e.g. validation,test (default: validation)"
    )
    dataset.add_argument("--data", type=Path, help="new labeled evaluation JSONL file")
    parser.add_argument(
        "--compare",
        type=Path,
        metavar="EXPORT",
        help="compare a second export on the same --data (when evaluating an export)",
    )
    parser.add_argument(
        "--base", type=Path, help="location of the same base weights on this machine"
    )
    parser.add_argument(
        "--verify-weights",
        action="store_true",
        help="recompute SHA-256 for every base weight file",
    )
    parser.add_argument(
        "--attention-backend",
        help="evaluation attention implementation (default: sdpa)",
    )
    parser.add_argument("--output", type=Path, help="save the complete JSON report")
    parser.add_argument("--html", type=Path, help="save a standalone visual report")
    parser.add_argument(
        "--json",
        action="store_true",
        help="print the complete JSON report (automatic when piped)",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        help="new JSONL file with question scores; use {split} for multiple splits",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--device", help="torch device (default: CUDA when available, otherwise CPU)"
    )
    parser.add_argument(
        "--trust-export-code",
        action="store_true",
        help="allow Python components bundled in an export you trust",
    )
    parser.add_argument(
        "--best",
        action="store_true",
        help="select the best validation checkpoint in the run",
    )
    return parser


def export_arguments(prog):
    parser = argparse.ArgumentParser(prog=prog, description=COMMANDS["export"][1])
    parser.add_argument(
        "directory", type=Path, help="run directory or specific checkpoint"
    )
    parser.add_argument(
        "--base", type=Path, help="location of the same base weights on this machine"
    )
    parser.add_argument(
        "--verify-weights",
        action="store_true",
        help="recompute SHA-256 for every base weight file",
    )
    parser.add_argument(
        "--output", type=Path, help="merged model directory, defaults to <run>/export"
    )
    parser.add_argument(
        "--quantization",
        metavar="NAME",
        help="override the recipe quantizer (default output: export-NAME)",
    )
    parser.add_argument(
        "--verify",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Compare reloaded model with checkpoint on labeled validation data before publishing",
    )
    parser.add_argument(
        "--bundle",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Include a model card, usage, dependency versions and checksums",
    )
    parser.add_argument(
        "--precision",
        choices=("fp32", "fp16", "int8", "int4", "awq", "gptq"),
        help="ONNX weight precision",
    )
    parser.add_argument(
        "--average",
        metavar="ema|swa|last:N",
        help="Select EMA, SWA or average the last N saved checkpoints",
    )
    parser.add_argument(
        "--format",
        metavar="EXPORTER",
        help="Registered exporter name (puzuo components list)",
    )
    parser.add_argument(
        "--format-options",
        metavar="JSON",
        help="Override exporter parameters with a JSON object",
    )
    calibration = parser.add_mutually_exclusive_group()
    calibration.add_argument(
        "--uncalibrated",
        action="store_true",
        help="explicitly export unit temperatures",
    )
    calibration.add_argument(
        "--evaluation",
        type=Path,
        help="reuse a saved evaluation report for this checkpoint",
    )
    parser.add_argument(
        "--sample",
        type=Path,
        help="test one JSON request against the staged export before publication",
    )
    parser.add_argument(
        "--device", help="torch device (default: CUDA when available, otherwise CPU)"
    )
    parser.add_argument(
        "--include-component-code",
        action="store_true",
        help="copy the selected head implementation into the export",
    )
    parser.add_argument(
        "--best",
        action="store_true",
        help="select the best validation checkpoint in the run",
    )
    return parser


def infer_arguments(prog):
    parser = argparse.ArgumentParser(prog=prog, description=COMMANDS["infer"][1])
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="exported model directory (default export location: RUN/export)",
    )
    parser.add_argument(
        "--request", type=Path, required=True, help="JSON file with state and questions"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--embeddings",
        action="store_true",
        help="emit normalized pre-head vectors for each question",
    )
    mode.add_argument(
        "--sequence",
        action="store_true",
        help="label an ordered JSON sequence with tokens and labels",
    )
    parser.add_argument("--device", help="torch device, such as cuda:0 or cpu")
    parser.add_argument(
        "--attention-backend",
        help="deployment attention implementation (default: sdpa)",
    )
    parser.add_argument(
        "--trust-export-code",
        action="store_true",
        help="allow Python components bundled in an export you trust",
    )
    return parser


def main(argv=None):
    from .terminal import cli_diagnostics

    with cli_diagnostics():
        return _dispatch(argv)


def _dispatch(argv):
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="puzuo",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subcommands = parser.add_subparsers(dest="command", metavar="COMMAND")
    for name, (_, description) in COMMANDS.items():
        subcommands.add_parser(name, help=description)
    if not args:
        parser.print_help()
        return
    if args[0] not in COMMANDS:
        parser.parse_args(args)
        return
    command = args.pop(0)
    module_name, _ = COMMANDS[command]
    prog = f"puzuo {command}"
    runtime_commands = {
        "train": train_arguments,
        "evaluate": evaluate_arguments,
        "export": export_arguments,
        "infer": infer_arguments,
    }
    if command in runtime_commands:
        parser = runtime_commands[command](prog)
        argv = args
        args = parser.parse_args(args)
        if command == "train":
            from .launch import launch

            try:
                if launch(args, argv):
                    return
            except (ValueError, RuntimeError, OSError) as exc:
                parser.error(str(exc))
    try:
        module = import_module(f"puzuo.{module_name}")
        module.main(args, prog=prog)
    except ModuleNotFoundError as exc:
        parser.error(
            f"{exc}. Install Puzuo and its dependencies from the repository root with: pip install -e ."
        )
