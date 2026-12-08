"""Run a small offline matrix of expected-compatible and incompatible recipes."""

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from shutil import copytree
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from puzuo.check import preview
from puzuo.core.catalog import (
    BUNDLED_COMPONENTS,
    SUFFIXES,
    component_file,
    instantiate,
    component_files,
    python_code,
)
from puzuo.core.extensions import load_extension
from puzuo.core.readouts import reads_candidates
from puzuo.core.tasks import CORE_TASKS, read_task_labels
from puzuo.data.records import jsonl_lines, load_record_json
from puzuo.recipe.model_directory import load_model


class MatrixCandidateReadout:
    interface_version = 1
    supports_packed = False
    requires = {"backbone.packed"}

    def read_candidates(self, hidden, positions):
        indices = positions.unsqueeze(-1).expand(-1, -1, hidden.shape[-1])
        return hidden.gather(1, indices)


class MatrixCandidateHead:
    interface_version = 1
    candidate_only = True

    def validate(self, options):
        if options:
            raise ValueError("the matrix candidate head takes no options")

    def output_rows(self, label_count):
        return 1

    def build(self, input_size, output_size, options):
        from torch import nn

        return nn.Sequential(
            nn.LayerNorm(input_size),
            nn.Linear(input_size, self.output_rows(output_size)),
        )

    def score_candidates(self, head, features):
        return head(features).squeeze(-1)


@dataclass(frozen=True)
class Case:
    name: str
    family: str = "qwen3"
    model: dict = field(default_factory=dict)
    data: dict = field(default_factory=dict)
    training: dict = field(default_factory=dict)
    conflicts: tuple[str, ...] = ()
    smoke: bool = False


def candidate_model(**overrides):
    return {
        "types": ["choice"],
        "template": "independent",
        "readout": "candidate-last",
        "head": "candidate-linear",
        **overrides,
    }


CASES = (
    Case(
        "qwen2-prefix-packed",
        "qwen2",
        {"backbone": {"attention": "prefix"}},
        training={"shared_prefix_training": True},
    ),
    Case(
        "qwen2-blocks-flash-packed",
        "qwen2",
        {"backbone": {"attention": "blocks"}},
        training={
            "attention_backend": "flash_attention_2",
            "shared_prefix_training": True,
        },
    ),
    Case(
        "qwen2-prefix-flash",
        "qwen2",
        {"backbone": {"attention": "prefix"}},
        training={"attention_backend": "flash_attention_2"},
        conflicts=("training.attention_backend",),
    ),
    *(
        Case(f"{family}-joint", family, {"question_layout": "joint"}, smoke=True)
        for family in ("qwen2", "qwen3", "llama")
    ),
    *(
        Case(f"{family}-{layout}", family, {"question_layout": layout}, smoke=True)
        for family in ("mistral", "phi3", "gemma3_text", "qwen3_moe", "bert")
        for layout in ("independent", "joint")
    ),
    Case(
        "bert-causal",
        "bert",
        {"backbone": {"attention": "causal"}},
        conflicts=("backbone.attention",),
    ),
    Case(
        "bert-token-init",
        "bert",
        {"head": {"name": "linear", "options": {"initialization": "token"}}},
        conflicts=("head.token_initialization",),
    ),
    Case(
        "mistral-sliding-pack",
        "mistral",
        training={"shared_prefix_training": True},
        conflicts=("backbone.packed",),
    ),
    Case(
        "llama-independent",
        "llama",
        training={"shared_prefix_training": True},
        smoke=True,
    ),
    Case(
        "qwen2-joint-pissa",
        "qwen2",
        {"question_layout": "joint"},
        training={"lora_init": "pissa"},
        smoke=True,
    ),
    Case(
        "qwen35-candidate-dora",
        "qwen35",
        candidate_model(),
        training={"lora_variant": "dora"},
        smoke=True,
    ),
    Case(
        "qwen3-packed-plus-rs",
        model={
            "backbone": {"attention": "blocks"},
            "readout": "question-mean",
            "head": "mlp",
        },
        training={
            "shared_prefix_training": True,
            "lora_plus_lr_ratio": 8,
            "lora_scaling": "rslora",
        },
        smoke=True,
    ),
    Case("qwen3-causal"),
    Case(
        "qwen3-unknown-backend",
        training={"attention_backend": "sdpaa"},
        conflicts=("training.attention_backend",),
    ),
    Case(
        "qwen3-blocks-packed",
        model={"backbone": {"attention": "blocks"}},
        training={"shared_prefix_training": True},
        smoke=True,
    ),
    Case(
        "qwen3-mean-packed",
        model={"readout": "question-mean"},
        training={"shared_prefix_training": True},
        smoke=True,
    ),
    Case("qwen35-causal", "qwen35"),
    Case(
        "qwen35-prefix",
        "qwen35",
        {"backbone": {"attention": "prefix"}, "readout": "question-mean"},
        smoke=True,
    ),
    Case(
        "qwen35-prefix-packed",
        "qwen35",
        {"backbone": {"attention": "prefix"}},
        training={"shared_prefix_training": True, "gradient_checkpointing": True},
        smoke=True,
    ),
    Case(
        "qwen35-blocks-packed",
        "qwen35",
        {"backbone": {"attention": "blocks"}},
        training={"shared_prefix_training": True},
        smoke=True,
    ),
    Case(
        "qwen35-mean-packed",
        "qwen35",
        {"backbone": {"attention": "blocks"}, "readout": "question-mean"},
        training={"shared_prefix_training": True},
        smoke=True,
    ),
    Case(
        "qwen35-causal-packed",
        "qwen35",
        training={"shared_prefix_training": True},
        conflicts=("backbone.packed",),
    ),
    Case(
        "choice-only-pointwise",
        model={"types": ["choice"], "readout": "question-mean"},
        data={"choice_strategy": "pointwise"},
        smoke=True,
    ),
    Case(
        "native-mean-mlp",
        model={
            "readout": "question-mean",
            "head": {"name": "mlp", "options": {"hidden_size": 8}},
        },
    ),
    Case(
        "question-linear-token-init",
        model={"head": {"name": "linear", "options": {"initialization": "token"}}},
        smoke=True,
    ),
    Case(
        "cosine-joint",
        "llama",
        {"head": "cosine", "question_layout": "joint"},
        smoke=True,
    ),
    Case(
        "ordinal-joint",
        "llama",
        {"head": "ordinal", "types": ["score"], "question_layout": "joint"},
        smoke=True,
    ),
    Case("ordinal-mixed", model={"head": "ordinal"}, conflicts=("head.score_only",)),
    Case(
        "candidate-set-cached",
        model=candidate_model(head="candidate-set"),
        training={"trainable": "head"},
        smoke=True,
    ),
    Case("candidate-shared-linear", model=candidate_model(), smoke=True),
    Case("candidate-position-linear", model=candidate_model(head="linear")),
    Case(
        "candidate-question-readout",
        model=candidate_model(readout="question-mean"),
        conflicts=("head.candidate_features",),
    ),
    Case(
        "candidate-question-head",
        model=candidate_model(head="mlp"),
        conflicts=("head.candidate_scores",),
    ),
    Case(
        "candidate-prefix",
        model=candidate_model(backbone={"attention": "prefix"}),
        conflicts=("readout.candidate_attention",),
    ),
    Case(
        "candidate-packed",
        model=candidate_model(),
        training={"shared_prefix_training": True},
        conflicts=("readout.packed",),
    ),
    Case(
        "candidate-multiple-tasks",
        model=candidate_model(types=list(CORE_TASKS)),
        conflicts=("readout.candidate_task",),
    ),
    Case(
        "candidate-no-template-anchors",
        model=candidate_model(template="plain"),
        conflicts=("readout.candidate_positions",),
    ),
    Case(
        "extension-candidate",
        model=candidate_model(
            readout="puzuo-matrix-candidate", head="puzuo-matrix-candidate"
        ),
        smoke=True,
    ),
    Case(
        "extension-candidate-needs-backbone",
        "qwen35",
        model=candidate_model(readout="puzuo-matrix-candidate"),
        conflicts=("component.readout.requirements",),
    ),
)


def bundled_component_cases():
    singular = {
        "templates": "template",
        "heads": "head",
        "readouts": "readout",
        "labels": "labels",
    }
    for group in sorted(SUFFIXES):
        field = singular[group]
        for file in component_files(BUNDLED_COMPONENTS, group):
            if file.error is not None:
                raise ValueError(f"{file.path}: {file.error}")
            path = file.path
            for name in file.declarations:
                model = {field: name}
                if (group, name) in {
                    ("templates", "joint"),
                    ("readouts", "question-anchor"),
                }:
                    model = {
                        "question_layout": "joint",
                        "template": "joint",
                        "readout": "question-anchor",
                        "backbone": {"attention": "causal"},
                    }
                elif group == "templates" and name == "independent":
                    model["readout"] = "question-mean"
                elif group == "heads" and name == "ordinal":
                    model["types"] = ["score"]
                elif group == "heads" and getattr(
                    instantiate(python_code(group, path, name=name)),
                    "candidate_only",
                    False,
                ):
                    model = candidate_model(head=name)
                elif group == "readouts" and reads_candidates(
                    instantiate(python_code(group, path, name=name))
                ):
                    model = candidate_model(readout=name)
                smoke = group == "templates" or (
                    group == "heads"
                    and name in {"candidate-mlp", "cosine", "ordinal", "gated-mixture"}
                )
                yield Case(f"components-{field}-{name}", model=model, smoke=smoke)


def make_new_backbone_fixtures(directory, tokenizer):
    """Exercise the new decoder types and the encoder with small offline models."""
    import torch
    from transformers import AutoConfig, AutoModel, BertTokenizer

    common = dict(
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_hidden_layers=1,
        pad_token_id=0,
        bos_token_id=0,
        eos_token_id=0,
    )
    families = {
        "mistral": dict(sliding_window=8, num_key_value_heads=2),
        "phi3": dict(sliding_window=8, num_key_value_heads=2),
        "gemma3_text": dict(
            num_key_value_heads=2,
            head_dim=8,
            layer_types=["sliding_attention"],
            sliding_window=8,
        ),
        "qwen3_moe": dict(
            num_key_value_heads=2,
            num_experts=2,
            num_experts_per_tok=1,
            moe_intermediate_size=32,
        ),
        "bert": {},
    }
    for name, extra in families.items():
        base = directory / name
        base.mkdir()
        text_tokenizer = tokenizer
        if name == "bert":
            vocab = {
                word: idx
                for idx, word in enumerate(
                    [
                        "[PAD]",
                        "[UNK]",
                        "[CLS]",
                        "[SEP]",
                        "[MASK]",
                        "the",
                        "item",
                        "send",
                        "ready",
                        "question",
                        "options",
                    ]
                )
            }
            text_tokenizer = BertTokenizer(vocab=vocab)
        config = AutoConfig.for_model(
            name, vocab_size=len(text_tokenizer), **{**common, **extra}
        )
        text_tokenizer.save_pretrained(base)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(73)
            AutoModel.from_config(config).save_pretrained(base)


def make_fixture_models(directory):
    from tokenizers.pre_tokenizers import ByteLevel
    from transformers import Qwen2Config, Qwen2Tokenizer, Qwen3Config, Qwen3_5TextConfig

    labels = read_task_labels(
        component_file(BUNDLED_COMPONENTS, "labels", "standard", "matrix labels")
    )["choice"]
    pairs = [label for label in labels if len(label) == 2]
    added = ["<|im_start|>", "<|fim_suffix|>", "</s>", "<eos>", "<|endoftext|>"]
    tokens = [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<|fim_suffix|>",
        "</s>",
        "<eos>",
        *sorted(ByteLevel.alphabet()),
        *pairs,
        "No",
        "Ye",
        "Yes",
    ]
    tokenizer = Qwen2Tokenizer(
        vocab={token: i for i, token in enumerate(tokens)},
        merges=[*(tuple(pair) for pair in pairs), ("N", "o"), ("Y", "e"), ("Ye", "s")],
        eos_token="<|im_end|>",
        extra_special_tokens=added,
    )
    tokenizer.chat_template = "{% for msg in messages %}{{ msg.content }}\n{% endfor %}"
    common = dict(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    configs = {
        "qwen2": Qwen2Config(**common, num_hidden_layers=1),
        "qwen3": Qwen3Config(**common, num_hidden_layers=2, head_dim=8),
        "qwen35": Qwen3_5TextConfig(
            **common,
            num_hidden_layers=2,
            head_dim=8,
            layer_types=["linear_attention", "full_attention"],
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
        ),
    }
    from test_llama_extension import save_tiny_llama

    save_tiny_llama(directory / "llama")
    make_new_backbone_fixtures(directory, tokenizer)
    for name, config in configs.items():
        base = directory / name
        config.save_pretrained(base)
        tokenizer.save_pretrained(base)
    import torch
    from transformers import Qwen2ForCausalLM, Qwen3ForCausalLM, Qwen3_5ForCausalLM

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(73)
        Qwen2ForCausalLM(configs["qwen2"]).save_pretrained(directory / "qwen2")
        Qwen3ForCausalLM(configs["qwen3"]).save_pretrained(directory / "qwen3")
        Qwen3_5ForCausalLM(configs["qwen35"]).save_pretrained(directory / "qwen35")


def write_recipe(directory, case):
    work = directory / case.name
    work.mkdir()
    component_settings = (
        {}
        if case.model.get("question_layout") == "joint"
        else {"template": "independent", "readout": "question-last"}
    )
    for setting in ("template", "readout"):
        if setting in case.model:
            component_settings[setting] = case.model[setting]
    if component_settings.get("template") == "plain":
        project = work / "components"
        copytree(BUNDLED_COMPONENTS, project)
        (project / "templates/independent/plain.jinja").write_text(
            "{# puzuo\nname: plain\n-#}{{ state | describe }}", encoding="utf-8"
        )
        component_settings["components"] = "components"
    types = case.model.get("types", list(CORE_TASKS))
    questions = {
        "flag": {
            "type": "noul",
            "instructions": "Is the status ready?",
            "criteria": {"false": "No", "true": "Yes"},
        },
        "option": {"type": "choice", "criteria": {"first": "wait", "second": "send"}},
        "score": {"type": "score", "criteria": ["low", "medium", "high"]},
    }
    targets = {"flag": True, "option": "second", "score": 1}
    questions = {
        key: value for key, value in questions.items() if value["type"] in types
    }
    targets = {key: targets[key] for key in questions}
    record = {
        "state": "Status is ready. Send the item at medium priority.",
        "questions": questions,
        "targets": targets,
    }
    (work / "train.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
    record["state"] = "The item is ready to send. Its priority is medium."
    (work / "validation.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
    (work / "model.yaml").write_text(
        json.dumps(
            {
                **component_settings,
                "question_layout": case.model.get("question_layout", "independent"),
                "backbone": {
                    "path": str(directory / case.family),
                    **case.model.get("backbone", {}),
                },
                "types": types,
                "labels": case.model.get("labels", "standard"),
                "head": case.model.get("head", "linear"),
                "data": {
                    "train": "train.jsonl",
                    "validation": "validation.jsonl",
                    **case.data,
                },
                "training": {
                    "max_steps": 1,
                    "batch_size": len(questions),
                    "gradient_accumulation": 1,
                    "lora_rank": 2,
                    **case.training,
                },
                "output": f"../outputs/{case.name}",
            }
        ),
        encoding="utf-8",
    )
    return work


def smoke_recipe(model):
    from puzuo.cli import main as cli
    from puzuo.inference import DecisionModel

    config = load_model(model).experiment
    previous = set(config.output_dir.glob("v[0-9]*"))
    cli(["train", str(model), "--device", "cpu"])
    (run,) = set(config.output_dir.glob("v[0-9]*")) - previous
    for command in ("evaluate", "export"):
        cli([command, str(run), "--device", "cpu"])
    lines = jsonl_lines(config.data_files["validation"])
    try:
        _, record = next(lines)
    finally:
        lines.close()
    request = load_record_json(record)
    answers = DecisionModel(run / "export", device="cpu").predict(request)["answers"]
    return {key: answer["type"] for key, answer in answers.items()} == {
        key: question["type"] for key, question in request["questions"].items()
    }


def case_result(name, recipe, expected=(), *, smoke=False):
    report = preview(recipe)
    actual = sorted(conflict["code"] for conflict in report["conflicts"])
    expected = sorted(expected)
    result = {
        "case": name,
        "expected_conflicts": expected,
        "conflicts": report["conflicts"],
        "alternatives": report["alternatives"],
        "passed": actual == expected and (bool(expected) or report["ok"]),
    }
    if smoke and result["passed"]:
        try:
            passed = smoke_recipe(recipe)
            result["smoke"] = {"passed": passed}
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            ImportError,
            RuntimeError,
            SystemExit,
        ) as exc:
            passed = False
            result["smoke"] = {"passed": False, "error": str(exc)}
        result["passed"] = passed
    return result


def run_matrix():
    with (
        TemporaryDirectory(prefix="puzuo-matrix-") as directory,
        patch.dict(os.environ, {"PUZUO_CACHE": "", "XDG_CACHE_HOME": directory}),
    ):
        work = Path(directory)
        make_fixture_models(work)
        dist = work / "puzuo_matrix_fixture-1.dist-info"
        dist.mkdir()
        (dist / "entry_points.txt").write_text(
            "[puzuo.readouts]\npuzuo-matrix-candidate = component_matrix:MatrixCandidateReadout\n"
            "[puzuo.heads]\npuzuo-matrix-candidate = component_matrix:MatrixCandidateHead\n",
            encoding="utf-8",
        )
        sys.path.insert(0, directory)
        try:
            results = [
                case_result(
                    case.name,
                    write_recipe(work, case),
                    case.conflicts,
                    smoke=case.smoke,
                )
                for case in (*CASES, *bundled_component_cases())
            ]
        finally:
            sys.path.remove(directory)
            load_extension.cache_clear()
    return {"ok": all(row["passed"] for row in results), "cases": results}
