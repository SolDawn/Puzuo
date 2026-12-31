"""Build a checked model.yaml from local weights, labeled data and components."""

import argparse
from contextlib import redirect_stdout
import os
from pathlib import Path
from shlex import quote
import sys
from tempfile import NamedTemporaryFile

from ..core import catalog
from ..core.discovery import PURPOSE
from ..recipe.assembly import ASSEMBLY_ERRORS
from ..recipe.discovery import ASSEMBLY_STEPS, discover
from ..recipe.draft import (
    checkpoint_options,
    data_requirements,
    draft_components,
    recipe_content,
    type_choices,
)
from ..recipe.model_directory import MODEL_FILE
from .diagnostics import print_diagnostics
from .terminal import fields, heading, location, quiet_progress, styled
from .prompts import Back, Cancel, choose, prompt, warn, interactive


ATTENTION = {
    "causal": "Read the entire prompt from left to right.",
    "prefix": "Read material in both directions, then the question left to right.",
    "blocks": "Read material and each question bidirectionally in separate blocks.",
    "bidirectional": "Let all questions and material see each other.",
}
STEPS = {
    "inputs": "Local files",
    "types": "Question types",
    "templates": "Prompt template",
    "readouts": "Readout",
    "heads": "Scoring head",
    "attention": "Attention",
    "labels": "Answer codes",
    "review": "Review model.yaml",
}


def step(key, trail=""):
    index = list(STEPS).index(key) + 1
    bar = styled("━" * index, "1;36") + styled("─" * (len(STEPS) - index), "2")
    print(f"\n  {bar}  {index}/{len(STEPS)}  " + styled(STEPS[key], "1"))
    if trail:
        print(styled("  " + trail, "2"))


def destination(directory):
    directory = directory.expanduser()
    if directory.name == MODEL_FILE:
        directory = directory.parent
    directory = directory.resolve()
    target = directory / MODEL_FILE
    if directory.exists() and not directory.is_dir():
        raise ValueError(f"{directory}: expected a recipe directory.")
    if target.exists() or target.is_symlink():
        raise ValueError(
            f"{location(target)} already exists. Choose a new recipe directory."
        )
    return target


def local_checkpoint(directory=None):
    weights = catalog.project_root() / "weights"
    paths = sorted(path.parent for path in weights.glob("*/config.json"))
    if not paths:
        print(
            styled(
                "  Choose a local folder with config.json, tokenizer files and weights.",
                "2",
            )
        )
    for index, path in enumerate(paths, 1):
        print(fields(str(index), location(path)))
    default = location(paths[0]) if len(paths) == 1 else ""
    value = prompt(
        "Checkpoint directory" + (" or number" if paths else ""),
        default,
        directory=True,
    )
    if not value:
        raise ValueError(
            "Enter a local directory containing config.json, tokenizer files and weights."
        )
    base = (
        paths[int(value) - 1]
        if value in map(str, range(1, len(paths) + 1))
        else Path(value).expanduser()
    ).resolve()
    print(styled("  Reading checkpoint configuration and tokenizer…", "2"), flush=True)
    return base, checkpoint_options(base, directory)


def dataset(train=None, directory=None):
    if train is None:
        example = catalog.project_root() / "data/example/train.jsonl"
        value = prompt(
            "Training JSONL", location(example) if example.is_file() else "", file=True
        )
    else:
        value = prompt("Validation JSONL (Enter to skip)", file=True)
        if not value:
            return None, {}
    path = Path(value).expanduser().resolve()
    if path == train:
        raise ValueError("Choose a separate validation file or press Enter to skip.")
    print(styled(f"  Reading question types from {location(path)}…", "2"), flush=True)
    return path, data_requirements(path, directory)


def options_for(rows, report, key):
    names = report["compatible"][key]
    example = report["example"]
    if key == "attention":
        preferred = (
            "bidirectional"
            if example["question_layout"] == "joint"
            else example["backbone"]["attention"]
        )
        descriptions = ATTENTION
    else:
        preferred = example[
            {
                "templates": "template",
                "readouts": "readout",
                "heads": "head",
                "labels": "labels",
            }[key]
        ]
        descriptions = {
            r["name"]: r["description"]
            for r in rows
            if r["group"] == key and r.get("description")
        }
    return {
        name: descriptions.get(name, name)
        for name in sorted(names, key=lambda name: name != preferred)
    }


class Wizard:
    """Replay answered prompts on Back. Derived choices are always recomputed."""

    def __init__(self, target):
        self.target = target
        self.answers = {}

    def ask(self, key, read):
        if key not in self.answers:
            while True:
                try:
                    self.answers[key] = read()
                    break
                except ASSEMBLY_ERRORS as exc:
                    warn(exc)
        return self.answers[key]

    def select(self, key, options, trail, blocked):
        if key in self.answers:
            if self.answers[key] not in options:
                raise ValueError("Component choices have changed. Restart puzuo init.")
            return self.answers[key]
        step(key, trail)
        self.answers[key] = choose(options, blocked)
        return self.answers[key]

    def assemble(self):
        target = self.target or self.ask(
            "directory",
            lambda: destination(
                Path(prompt("Recipe directory", "recipes/my-model", directory=True))
            ),
        )
        directory = catalog.active_component_dir(target.parent)
        base, checkpoint = self.ask("base", lambda: local_checkpoint(directory))
        family = checkpoint.family
        if "train" not in self.answers:
            print(fields("Backbone", family, location(base)))
            for name, reason in checkpoint.limits.items():
                print(fields("Unavailable", name, reason))
        train, training = self.ask("train", lambda: dataset(directory=directory))
        validation, validating = self.ask(
            "validation", lambda: dataset(train, directory)
        )
        rows, required = draft_components(target, checkpoint, (training, validating))
        blocked = {}
        choices = type_choices(rows, family, required, blocked=blocked)
        types = {",".join(kinds): kinds for kinds in choices}
        descriptions = {
            name: "Match the labeled data."
            if len(kinds) == len(required)
            else " ".join(PURPOSE[kind] for kind in kinds if kind not in required)
            for name, kinds in types.items()
        }
        if "types" not in self.answers:
            print(
                fields(
                    "Data needs",
                    ", ".join(f"{k} (max {n})" for k, n in required.items()),
                )
            )
        selected = self.select(
            "types",
            descriptions,
            "Include every type in your data. Extra types are optional.",
            blocked,
        )
        selection = {"backbones": family, "types": types[selected]}
        trail = [family, selected]
        for key in ASSEMBLY_STEPS[1:]:
            report = discover(rows, selection, explain=(key,))
            options = options_for(rows, report, key)
            blocked = report["unavailable"].get(key, {})
            name = self.select(key, options, "  ›  ".join(trail), blocked)
            selection[key] = name
            trail.append(name)
        example = discover(rows, selection)["example"]
        files = {"train": train}
        if validation:
            files["validation"] = validation
        return target, recipe_content(target, example, base, files)

    def run(self):
        print(heading("Init", "New recipe"))
        if interactive():
            print(
                styled(
                    "  ↑ ↓  move    Enter  select    Tab  complete path    b  back    q  cancel",
                    "2",
                )
            )
        else:
            print(styled("  Enter  accept default    b  back    q  cancel", "2"))
        step("inputs", "Enter paths relative to your working directory.")
        while True:
            try:
                target, content = self.assemble()
                if review(target, content):
                    return target
                raise Back
            except Back:
                if self.answers:
                    self.answers.popitem()
                else:
                    warn("Already at the first step.")


def review(target, content):
    from ..check import preview

    step("review", location(target))
    for line in content.decode("utf-8").splitlines():
        key, sep, value = line.partition(":")
        print(
            "  " + styled("│ ", "36") + styled(key + sep, "1" if sep else "0") + value
        )
    components = catalog.active_component_dir(target.parent)
    print(fields("Components", location(components)))
    print("  Checking runs the selected Python components. Use trusted code only.")
    while True:
        answer = prompt("Check and write model.yaml? (y/N)").lower()
        if answer in ("", "n", "no"):
            raise Cancel
        if answer in ("y", "yes"):
            break
        warn("Enter y to save, b to go back, or q to cancel.")
    print(styled("  Checking model shapes and labeled data…", "2"), flush=True)
    if catalog.active_component_dir(target.parent) != components:
        raise ValueError("Component directory changed. Restart puzuo init.")
    with quiet_progress():
        report = preview(target, content=content)
    if not report["ok"]:
        print_diagnostics(report, target, command="Init", content=content)
        warn("Nothing written. Revise your choices or press q to cancel.")
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    # Publish the exact checked bytes without replacing a racing file or symlink.
    with NamedTemporaryFile(dir=target.parent) as temp:
        temp.write(content)
        temp.flush()
        os.link(temp.name, target)
    print(heading("Init", styled("Checked and saved", "1;32")))
    print(fields("Recipe", location(target)))
    print(fields("Next", "puzuo train " + quote(location(target))))
    return True


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(
        prog=prog,
        description=__doc__,
        epilog=(
            "Select a local checkpoint and training JSONL. Choose components with "
            "the arrow keys or type a number or name. Use b to go back and q to "
            "cancel. Review and confirm before running the training checks. "
            "Existing recipes are never overwritten."
        ),
    )
    parser.add_argument(
        "directory",
        type=Path,
        nargs="?",
        help="destination directory (prompt defaults to recipes/my-model)",
    )
    args = parser.parse_args(argv)
    try:
        target = destination(args.directory) if args.directory else None
        with redirect_stdout(sys.stderr):
            path = Wizard(target).run()
    except (Cancel, EOFError, KeyboardInterrupt) as exc:
        print("\n  Cancelled. No recipe written.", file=sys.stderr)
        raise SystemExit(130 if isinstance(exc, KeyboardInterrupt) else 1) from None
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))
    print(path)
