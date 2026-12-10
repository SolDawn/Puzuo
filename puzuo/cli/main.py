"""Command line for Puzuo (铺作)."""

import argparse
from importlib import import_module
from pathlib import Path
import sys


COMMANDS = {
    "check": ("check", "Validate a recipe and preview scoring positions."),
    "train": ("training.runner", "Train a model and print its run directory."),
    "evaluate": ("evaluate", "Evaluate a saved checkpoint on labeled data."),
    "export": ("export", "Export a checkpoint as a standalone decision model."),
    "infer": ("inference", "Answer a JSON request with an exported model."),
    "inspect": (
        "data.inspect",
        "Inspect label distributions and overlap in raw datasets.",
    ),
    "components": (
        "cli.components",
        "Browse framework support and manage project components.",
    ),
    "runs": ("runs.inspect", "List training runs and inspect saved artifacts."),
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
    parser.add_argument("--base", type=Path, help="relocated base for snapshot resume")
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
    parser.add_argument("--output", type=Path)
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
        choices=("int8",),
        help="store backbone linear weights in INT8 (default output: export-int8)",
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
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="puzuo", description=__doc__)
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
        args = parser.parse_args(args)
    try:
        module = import_module(f"puzuo.{module_name}")
        module.main(args, prog=prog)
    except ModuleNotFoundError as exc:
        parser.error(
            f"{exc}. Install Puzuo and its dependencies from the repository root with: pip install -e ."
        )
