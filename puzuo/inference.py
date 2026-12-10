"""Run a merged Puzuo checkpoint locally with Transformers."""

import argparse
import json
import math
import sys
from pathlib import Path
from shlex import quote
from subprocess import list2cmdline

import torch
from transformers import AutoTokenizer

from .artifacts.deployment import CONFIG_FILE, load_deployment
from .artifacts.head import load_head
from .recipe.compatibility import check_scoring_layout
from .core.catalog import using_components
from .core.backbones import (
    backbone_adapter,
    load_backbone,
    resolve_backbone,
    runtime_device,
    serving_backend,
)
from .core.contracts import Plan, format_conflicts
from .core.heads import build_head, head_config, resolve_head
from .core.pointwise import deployment_views, restore_choices
from .core.templates import DecisionPrompt
from .core.scoring import option_logits, score_options
from .data.records import load_record_json
from .formats import RUN_FILE


def command_path(path):
    return list2cmdline([str(path)]) if sys.platform == "win32" else quote(str(path))


def answer_for(prompt, scores, task):
    if len(scores) != len(prompt.keys) or any(
        not math.isfinite(value) for value in scores
    ):
        raise ValueError("the task returned invalid option scores")
    return {
        **task.decode(prompt.keys, prompt.descriptions, scores),
        "type": prompt.kind,
    }


class DecisionModel:
    """Load a local export and score requests without an HTTP service."""

    def __init__(
        self, model, *, device=None, attention_backend=None, trust_export_code=False
    ):
        directory = Path(model).expanduser()
        config_path = directory / CONFIG_FILE
        if not config_path.is_file() and (directory / RUN_FILE).is_file():
            for name in ("export", "export-int8"):
                merged = directory / name
                if (merged / CONFIG_FILE).is_file():
                    raise ValueError(
                        f"{directory} is a training run. Pass --model {command_path(merged)} for inference."
                    )
            raise ValueError(
                f"{directory} is a training run. Run puzuo export {command_path(directory)} "
                f"and pass --model {command_path(directory / 'export')}, or supply an existing export."
            )
        self.device = runtime_device(device)
        spec, self._component_code = load_deployment(
            directory, trust_export_code=trust_export_code
        )
        self.name = spec.get("name")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("the exported model must have a name")
        self.choice_strategy = spec["deployment"]["choice_strategy"]
        with using_components(self._component_code):
            self._load(directory, spec, attention_backend)

    def _load(self, directory, spec, attention_backend):
        config, profile = resolve_backbone(
            directory,
            spec["attention"],
            quantization=spec["deployment"].get("quantization"),
        )
        if config.model_type != spec["components"]["backbone"]["profile"]["model_type"]:
            raise ValueError(
                "decision configuration does not match the backbone model type"
            )
        tokenizer = AutoTokenizer.from_pretrained(
            directory, local_files_only=True, trust_remote_code=False
        )
        self.prompt = DecisionPrompt(tokenizer, spec)
        head_settings = head_config(spec)
        factory, _ = resolve_head(head_settings)
        plan = Plan(conflicts=tuple(check_scoring_layout(self.prompt, factory)))
        if plan.conflicts:
            raise ValueError(format_conflicts(plan.report()))
        self.readout = self.prompt.readout_impl
        temperature = spec.get("temperature", 1.0)
        self.temperatures = {
            kind: float(
                temperature.get(kind, temperature.get("default", 1.0))
                if isinstance(temperature, dict)
                else temperature
            )
            for kind in self.prompt.labels
        }
        if any(
            not math.isfinite(value) or value <= 0
            for value in self.temperatures.values()
        ):
            raise ValueError("temperatures must be finite positive numbers")
        self.backbone = load_backbone(
            directory,
            self.device,
            config,
            attn_implementation=serving_backend(
                profile, self.prompt.attention, self.device, attention_backend
            ),
            attention=self.prompt.attention,
        ).eval()
        self.scorer = build_head(
            head_settings, config.hidden_size, len(self.prompt.row_of), self.device
        )
        layout = "per_candidate" if self.scorer.candidate_only else "label_rows"
        if spec["head_output_layout"] != layout:
            raise ValueError("head output layout does not match the selected head")
        self.head = load_head(directory, self.scorer.module).eval()

    @torch.inference_mode()
    def predict(self, request, *, choice_strategy=None):
        with using_components(self._component_code):
            return self._predict(
                request,
                self.choice_strategy if choice_strategy is None else choice_strategy,
            )

    def _predict(self, request, choice_strategy):
        tasks = self.prompt.tasks
        if choice_strategy != self.choice_strategy:
            raise ValueError(
                f"this export uses {self.choice_strategy} choice scoring; select the other strategy before exporting"
            )
        if self.prompt.joint and choice_strategy != "listwise":
            raise ValueError("joint layout requires listwise choice")
        native, choices = deployment_views(request, choice_strategy, self.prompt)
        temperatures = self.temperatures
        candidates = {wire for options in choices.values() for wire in options.values()}
        answers, token_count = {}, 0
        chunks = self.prompt.render_request(native.get("state"), native["questions"])
        adapter = backbone_adapter(self.backbone.config.model_type)
        supports_cache = getattr(adapter, "supports_joint_prefix_cache", None)
        if (
            self.prompt.joint
            and self.prompt.attention == "causal"
            and supports_cache
            and supports_cache(self.backbone.config)
        ):
            from .core.joint import causal_chunk_states

            chunks_with_states = causal_chunk_states(
                chunks, self.backbone, adapter, self.device
            )
        else:
            chunks_with_states = ((chunk, None) for chunk in chunks)
        for prompts, hidden in chunks_with_states:
            first = next(iter(prompts.values()))
            positions = rows = None
            if self.prompt.joint:
                positions = torch.tensor(
                    [[0, p.question_position] for p in prompts.values()],
                    device=self.device,
                )
                width = max(len(p.rows) for p in prompts.values())
                rows = torch.tensor(
                    [p.rows + [0] * (width - len(p.rows)) for p in prompts.values()],
                    device=self.device,
                )
            elif first.candidate_positions is not None:
                positions = torch.tensor(
                    [first.candidate_positions], device=self.device
                )
            else:
                rows = torch.tensor([first.rows], device=self.device)
            counts = None
            if self.scorer.uses_option_counts:
                counts = torch.tensor([len(p.keys) for p in prompts.values()])
            if hidden is None:
                ids = torch.tensor([first.input_ids], device=self.device)
                prefix = torch.tensor([first.prefix_length], device=self.device)
                lengths = torch.tensor([ids.shape[1]], device=self.device)
                logits = score_options(
                    self.backbone,
                    self.scorer,
                    ids,
                    torch.ones_like(ids, dtype=torch.bool),
                    lengths,
                    prefix,
                    self.device,
                    attention=self.prompt.attention,
                    readout=self.readout,
                    positions=positions,
                    rows=rows,
                    counts=counts,
                )
            else:
                features = self.readout.read_questions(hidden, positions)
                logits = option_logits(
                    self.scorer, features.float(), rows=rows, counts=counts
                )
            for i, (question_id, prompt) in enumerate(prompts.items()):
                scores = logits[i : i + 1, : len(prompt.keys)]
                if question_id not in candidates:
                    scores = scores / temperatures.get(prompt.kind, 1.0)
                count = torch.tensor([len(prompt.keys)], device=self.device)
                task = self.prompt.view_tasks[prompt.kind]
                probabilities = task.probabilities(scores, count)[0].tolist()
                answers[question_id] = answer_for(prompt, probabilities, task)
            token_count += len(first.input_ids)
        result = {
            "model": self.name,
            "answers": answers,
            "usage": {"input_tokens": token_count},
        }
        if choices:
            result = restore_choices(
                result,
                request["questions"],
                choices,
                tasks=tasks,
                spec=self.prompt.spec,
                temperatures=temperatures,
            )
        result["usage"]["answered_questions"] = len(result["answers"])
        return result


def main(argv=None, *, prog=None):
    from .cli.main import infer_arguments

    parser = infer_arguments(prog)
    args = parser.parse_args(argv) if not isinstance(argv, argparse.Namespace) else argv
    try:
        request = load_record_json(args.request.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        parser.error(f"{args.request}: {exc}")
    try:
        model = DecisionModel(
            args.model,
            device=args.device,
            attention_backend=args.attention_backend,
            trust_export_code=getattr(args, "trust_export_code", False),
        )
        print(f"Inference on {model.device}", file=sys.stderr)
        result = model.predict(request)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
