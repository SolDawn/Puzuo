"""Run a merged Puzuo checkpoint locally with Transformers."""

import argparse
import json
import math
import sys
from pathlib import Path
from shlex import quote
from subprocess import list2cmdline

import torch

from .artifacts.deployment import CONFIG_FILE, load_deployment
from .artifacts.head import load_head
from .recipe.compatibility import check_scoring_layout
from .core.catalog import using_components
from .core.backbones import (
    local_tokenizer,
    backbone_adapter,
    load_backbone,
    resolve_backbone,
    runtime_device,
    serving_backend,
)
from .core.attention import native_visibility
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
            for name in ("export", *sorted(p.name for p in directory.glob("export-*"))):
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
            from .core.catalog import plugin

            self.runtime, self.runtime_options = plugin("runtimes", "native")
            self.runtime.load(
                self, directory, spec, attention_backend, self.runtime_options
            )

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
        tokenizer = local_tokenizer(directory)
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
        from .core.catalog import plugins

        self.conditioned = False
        for _, factory, opts in plugins("tuners"):
            self.backbone = factory.restore_runtime(
                self.backbone, directory, opts
            ).eval()
            self.conditioned = True
        from .core.ensemble import attach

        attach(self.backbone, spec, self.device, directory=directory)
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
            return self.runtime.predict(
                self,
                request,
                self.choice_strategy if choice_strategy is None else choice_strategy,
                self.runtime_options,
            )

    @torch.inference_mode()
    def predict_batch(self, requests, *, max_batch_size=16, max_tokens=8192):
        """Fuse independent prompts. Joint and pointwise preserve request-specific routing."""
        if max_batch_size < 1 or max_tokens < 1:
            raise ValueError("batch and token limits must be positive")
        with using_components(self._component_code):
            return self.runtime.batch(
                self, requests, max_batch_size, max_tokens, self.runtime_options
            )

    def tag(
        self,
        tokens,
        labels=None,
        instructions="Assign a label to the specified token.",
        *,
        decoding="marginal",
    ):
        """Predict ordered tags for pre-tokenized input with a sequence head."""
        from .data.sequence import sequence_request

        if labels is None and self.prompt.word_tags:
            labels = {tag: tag for tag in self.prompt.word_tags}
        if decoding not in ("marginal", "viterbi") or (
            decoding == "viterbi"
            and not hasattr(getattr(self.head, "decoder", None), "best_path")
        ):
            raise ValueError(
                "use marginal decoding, or viterbi with a structured decoder"
            )
        result = self.predict(sequence_request(tokens, labels, instructions))
        items = [result["answers"][str(i)] for i in range(len(tokens))]
        return {
            "model": self.name,
            "tokens": tokens,
            "tags": result["best_path"]
            if decoding == "viterbi"
            else [item["tag"] for item in items],
            "probabilities": [item["probabilities"] for item in items],
            "usage": result["usage"],
        }

    @torch.inference_mode()
    def embed_tower(self, node, texts, *, normalize=True):
        """Encode one batch of raw texts with just the ancestors of a tower node."""
        from .core.attention import BackboneBatch
        from .core.templates import material

        graph = getattr(self.head, "token_graph", None)
        if graph is None or not isinstance(texts, (list, tuple)) or not texts:
            raise ValueError(
                "embed_tower needs a token graph and a nonempty list of texts"
            )
        if not all(isinstance(v, str) and v.strip() for v in texts):
            raise ValueError("each tower input must be nonempty text")
        with using_components(self._component_code):
            entry = graph.tower(node)[0][0]
            media = (
                [{entry["id"]: value} for value in texts] if "media" in entry else None
            )
            tokens = [
                []
                if media
                else self.prompt.tokenizer.encode(
                    material(text), add_special_tokens=False
                )
                for text in texts
            ]
            if not media and any(
                not row or len(row) > self.prompt.max_tokens for row in tokens
            ):
                raise ValueError(
                    "tower input length is outside the configured token budget"
                )
            lengths = torch.tensor([len(row) for row in tokens])
            width = int(lengths.max())
            ids = torch.tensor(
                [row + [0] * (width - len(row)) for row in tokens], dtype=torch.long
            )
            batch = BackboneBatch(
                ids,
                torch.arange(width) < lengths[:, None],
                lengths,
                torch.zeros_like(lengths),
                self.device,
                self.prompt.attention,
            )
            result = graph.encode(
                self.backbone,
                batch,
                lengths[:, None],
                self.readout,
                False,
                target=node,
                media=media,
            )
            if not torch.isfinite(result).all():
                raise ValueError("model produced nonfinite tower vectors")
            if normalize:
                result = torch.nn.functional.normalize(result, dim=-1)
            return result.tolist()

    @torch.inference_mode()
    def embed(self, request, *, normalize=True):
        """Return post-projection features indexed by question and optionally by candidate."""
        from .core.scoring import read_hidden
        from .core.structure import FeatureGraph

        with using_components(self._component_code):
            native, choices = deployment_views(
                request, self.choice_strategy, self.prompt
            )
            result = {}
            for prompts in self.prompt.render_request(
                native.get("state"), native["questions"]
            ):
                first = next(iter(prompts.values()))
                positions = None
                if self.prompt.joint:
                    positions = torch.tensor(
                        [[0, p.question_position] for p in prompts.values()]
                    )
                elif first.candidate_positions is not None:
                    positions = torch.tensor([first.candidate_positions])
                ids = torch.tensor([first.input_ids], device=self.device)
                vectors = read_hidden(
                    self.backbone,
                    ids,
                    torch.ones_like(ids, dtype=torch.bool),
                    torch.tensor([ids.size(1)], device=self.device),
                    torch.tensor([first.prefix_length], device=self.device),
                    self.device,
                    attention=self.prompt.attention,
                    readout=self.readout,
                    positions=positions,
                    layers=getattr(self.head, "feature_layers", ()),
                    network=getattr(self.head, "token_graph", None),
                    media=[first.media] if first.media else None,
                    stream_lengths=torch.tensor([first.stream_lengths])
                    if first.stream_lengths
                    else None,
                )
                if isinstance(self.head, FeatureGraph):
                    vectors = self.head.features(
                        vectors, [p.kind for p in prompts.values()]
                    )
                if normalize:
                    vectors = torch.nn.functional.normalize(vectors, dim=-1)
                if not torch.isfinite(vectors).all():
                    raise ValueError("model produced nonfinite embeddings")
                for key, vector in zip(prompts, vectors.tolist(), strict=True):
                    result[key] = (
                        dict(zip(prompts[key].keys, vector, strict=True))
                        if first.candidate_positions is not None
                        else vector
                    )
            for qid, options in choices.items():
                result[qid] = {key: result.pop(wire) for key, wire in options.items()}
            return result

    def _predict_batch(self, requests, max_batch_size, max_tokens):
        if self.prompt.joint or self.choice_strategy != "listwise":
            return [self.predict(item) for item in requests]
        with using_components(self._component_code):
            results = []
            pending = []
            width = 0
            for item in requests:
                native, _ = deployment_views(item, self.choice_strategy, self.prompt)
                result = {
                    "model": self.name,
                    "answers": {},
                    "usage": {
                        "input_tokens": 0,
                        "answered_questions": len(native["questions"]),
                    },
                }
                results.append(result)
                for prompts in self.prompt.render_request(
                    native.get("state"), native["questions"]
                ):
                    key, prompt = next(iter(prompts.items()))
                    length = len(prompt.input_ids) + self.prompt.media_tokens
                    if pending and (
                        len(pending) >= max_batch_size
                        or max(width, length) * (len(pending) + 1) > max_tokens
                    ):
                        self._batch(pending)
                        pending = []
                        width = 0
                    result["usage"]["input_tokens"] += length
                    width = max(width, length)
                    pending.append((key, prompt, result["answers"]))
            if pending:
                self._batch(pending)
            return results

    def _batch(self, pending):
        prompts = [p for _, p, _ in pending]

        def tensor(values):
            return torch.tensor(values, device=self.device, dtype=torch.long)

        def padded(values, pad=0):
            width = max(map(len, values))
            return tensor([list(v) + [pad] * (width - len(v)) for v in values])

        ids = padded(
            [p.input_ids for p in prompts], self.prompt.tokenizer.pad_token_id or 0
        )
        lengths = tensor([len(p.input_ids) for p in prompts])
        mask = (
            torch.arange(ids.shape[1], device=self.device)[None, :] < lengths[:, None]
        )
        candidate = prompts[0].candidate_positions is not None
        logits = score_options(
            self.backbone,
            self.scorer,
            ids,
            mask,
            lengths,
            tensor([p.prefix_length for p in prompts]),
            self.device,
            attention=self.prompt.attention,
            readout=self.readout,
            positions=padded([p.candidate_positions for p in prompts])
            if candidate
            else None,
            rows=None if candidate else padded([p.rows for p in prompts]),
            kinds=[p.kind for p in prompts],
            media=[p.media for p in prompts] if prompts[0].media else None,
            stream_lengths=tensor([p.stream_lengths for p in prompts])
            if prompts[0].stream_lengths
            else None,
            counts=torch.tensor([len(p.keys) for p in prompts])
            if self.scorer.uses_option_counts
            else None,
        )
        for i, (key, prompt, answers) in enumerate(pending):
            task = self.prompt.view_tasks[prompt.kind]
            n = len(prompt.keys)
            scores = logits[i : i + 1, :n] / self.temperatures.get(prompt.kind, 1.0)
            answers[key] = answer_for(
                prompt, task.probabilities(scores, tensor([n]))[0].tolist(), task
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
            and not self.prompt.word_tags
            and self.prompt.attention == "causal"
            and not self.conditioned
            and native_visibility()
            and not getattr(self.scorer.module, "feature_layers", ())
            and supports_cache
            and supports_cache(self.backbone.config)
        ):
            from .core.catalog import plugin

            strategy, params = plugin("caches", "auto")
            chunks_with_states = strategy.states(
                chunks, self.backbone, adapter, self.device, params
            )
        else:
            chunks_with_states = ((chunk, None) for chunk in chunks)
        best_path = None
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
                    kinds=[p.kind for p in prompts.values()],
                    media=[first.media] if first.media else None,
                    stream_lengths=torch.tensor([first.stream_lengths])
                    if first.stream_lengths
                    else None,
                )
            else:
                features = self.readout.read_questions(hidden, positions)
                logits = option_logits(
                    self.scorer,
                    features.float(),
                    rows=rows,
                    counts=counts,
                    kinds=[p.kind for p in prompts.values()],
                )
            if self.prompt.word_tags:
                decoder = self.head.decoder
                if hasattr(decoder, "best_path"):
                    best_path = [
                        self.prompt.word_tags[i] for i in decoder.best_path(logits)
                    ]
                logits = decoder(logits, (len(prompts),))
            for i, (question_id, prompt) in enumerate(prompts.items()):
                scores = logits[i : i + 1, : len(prompt.keys)]
                if question_id not in candidates:
                    scores = scores / temperatures.get(prompt.kind, 1.0)
                count = torch.tensor([len(prompt.keys)], device=self.device)
                task = self.prompt.view_tasks[prompt.kind]
                probabilities = task.probabilities(scores, count)[0].tolist()
                answers[question_id] = answer_for(prompt, probabilities, task)
            token_count += len(first.input_ids) + self.prompt.media_tokens
        result = {
            "model": self.name,
            "answers": answers,
            "usage": {"input_tokens": token_count},
        }
        if best_path is not None:
            result["best_path"] = best_path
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
        if getattr(args, "sequence", False):
            result = model.tag(**request)
        elif getattr(args, "embeddings", False):
            result = {"model": model.name, "embeddings": model.embed(request)}
        else:
            result = model.predict(request)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
