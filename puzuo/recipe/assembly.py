"""Resolve the components selected by a recipe into one portable model specification."""

from dataclasses import dataclass
import json

from ..core.backbones import (
    backbone_adapter,
    resolve_backbone,
    resolve_backbone_profile,
    validate_attention_backend,
)
from ..core.catalog import component_manifest, using_components
from ..core.contracts import Conflict, DiagnosticError, Plan, format_conflicts
from ..core.extensions import (
    COMPONENT_GROUPS,
    INTERFACE_VERSIONS,
    validate_component_versions,
)
from ..core.heads import build_head, head_config, head_output_rows, resolve_head
from ..core.templates import DecisionPrompt
from .compatibility import (
    check_backbone,
    check_scoring_layout,
    check_requirements,
    check_training,
    check_choice_policy,
    describe_components,
    resolve_data_options,
)
from ..formats import MODEL_QUESTION_SCHEMA, NATIVE_TEMPLATE_FORMAT
from .model_directory import load_model

ASSEMBLY_ERRORS = (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError)


def dependency_conflict(error: ImportError, component: str) -> Conflict:
    if isinstance(error, ModuleNotFoundError):
        return Conflict(
            "deps.missing",
            component,
            f"{error}. Install Puzuo and its dependencies in this Python environment with pip install -e .",
        )
    return Conflict(
        "deps.incompatible",
        component,
        f"{error}. Check the installed dependency versions against pyproject.toml.",
    )


@dataclass
class Assembly:
    spec: dict
    content: bytes
    template: DecisionPrompt
    head_rows: dict
    backbone_config: object
    profile: dict
    data: dict
    component_code: dict

    def inspect_model(self, training, device=None):
        import torch
        from ..core.attention import BackboneBatch
        from ..core.scoring import read_features
        from ..training.prefix import pack_inputs

        adapter = backbone_adapter(self.profile["model_type"])
        if check_runtime := getattr(adapter, "check_runtime", None):
            check_runtime(self.template.attention, device)
        if training["backbone_tuning"] == "lora":
            targets = self.profile["lora_target_modules"]
            wrapped = adapter.validate_lora_targets(self.backbone_config, targets)
            if wrapped is not None and training.get("lora_init", "default").startswith(
                "pissa"
            ):
                from ..artifacts.pissa import projections

                projections(wrapped.unload(), targets, training["lora_rank"])
        if (
            head_config(self.spec).get("initialization") == "token"
            and hasattr(self.backbone_config, "puzuo_backbone_dtype")
            and not self.backbone_config.tie_word_embeddings
        ):
            raise ValueError(
                "token initialization needs LM output embeddings; use random initialization for this exported decoder"
            )
        width, hidden = len(self.template.row_ids), self.backbone_config.hidden_size
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            head = build_head(head_config(self.spec), hidden, width, "cpu")
            head.module.eval()
            ids = torch.tensor([[0, 1, 2, 3], [0, 2, 3, 0]])
            mask = torch.tensor([[True, True, True, True], [True, True, True, False]])
            packed = None
            if training["shared_prefix_training"]:
                rows = [
                    {
                        "material_id": 0,
                        "prefix_length": 1,
                        "input_ids": row[valid].tolist(),
                    }
                    for row, valid in zip(ids, mask)
                ]
                packed = pack_inputs(rows, 0, self.template.attention, max_tokens=8)
            batch = BackboneBatch(
                ids,
                mask,
                mask.sum(1),
                torch.ones(2, dtype=torch.long),
                torch.device("cpu"),
                self.template.attention,
                packed,
            )
            states = torch.zeros(*batch.padding_mask.shape, hidden)
            count = min(3, width)
            candidate = self.template.candidate_scoring
            positions = torch.arange(count).expand(2, -1) if candidate else None
            if self.template.joint:
                positions = torch.tensor([[0, 1], [0, 2], [1, 1]])
            features = read_features(
                self.template.readout_impl, states, batch, positions
            )
            questions = len(positions) if self.template.joint else len(ids)
            expected = (questions, count, hidden) if candidate else (questions, hidden)
            if not isinstance(features, torch.Tensor) or features.shape != expected:
                actual = (
                    tuple(features.shape)
                    if isinstance(features, torch.Tensor)
                    else type(features).__name__
                )
                raise ValueError(
                    f"readout {self.template.readout!r} expected shape {expected}, got {actual}"
                )
            counts = torch.full((questions,), count)
            counts[0] = max(1, count - 1)
            if candidate:
                logits = head.score_candidates(features.float(), counts)
                if not isinstance(logits, torch.Tensor) or logits.shape != (2, count):
                    raise ValueError(
                        "candidate head must output one score per candidate"
                    )
            else:
                logits = head.score_questions(features.float(), counts)
                if not isinstance(logits, torch.Tensor) or logits.shape != (
                    questions,
                    width,
                ):
                    raise ValueError(
                        f"decision head must output {width} scores per question"
                    )


def encode_spec(spec):
    return (json.dumps(spec, ensure_ascii=False, indent=2) + "\n").encode()


def load_model_inputs(config, *, require_train=True, changes=None):
    try:
        model = load_model(config, require_train=require_train, changes=changes)
        return model, model.experiment.base_path()
    except DiagnosticError:
        raise
    except ASSEMBLY_ERRORS as exc:
        raise DiagnosticError(Conflict("recipe.invalid", "recipe", str(exc))) from exc


def resolve_model_backbone(base, spec, *, shared_prefix_training=False):
    validate_component_versions(spec.get("components", {}))
    profile = spec["components"]["backbone"]["profile"]
    return resolve_backbone(
        base,
        spec.get("attention", "causal"),
        shared_prefix_training=shared_prefix_training,
        expected_profile=profile,
        quantization=spec["deployment"].get("quantization"),
    )


def resolve_assembly(
    experiment, base, spec, content, config, profile, adapter, *, training_checks=True
):
    from transformers import AutoTokenizer

    head, _ = resolve_head(head_config(spec))
    tokenizer = AutoTokenizer.from_pretrained(
        base, local_files_only=True, trust_remote_code=False
    )
    renderer = DecisionPrompt(tokenizer, spec)
    training = experiment.training
    if "shared_prefix_training" in training.get("automatic_options", ()):
        from ..core.readouts import supports_packed

        training["shared_prefix_training"] = (
            training["trainable"] != "head"
            and not renderer.joint
            and supports_packed(renderer.readout_impl)
            and renderer.attention in profile["packed_attention_modes"]
            and training["attention_backend"] == "sdpa"
        )
    options = resolve_data_options(experiment)
    modes, packed, backbone_conflicts = check_backbone(
        experiment, spec, config, profile, adapter, training_checks=training_checks
    )
    components = describe_components(
        spec, renderer, profile, adapter, head, attention_modes=modes, packed=packed
    )
    width = head_output_rows(head, len(renderer.row_ids))
    resolved = dict(
        base=str(base),
        question_layout=spec.get("question_layout", "independent"),
        profile=profile,
        components=spec.get("components"),
        data_components=spec["data_components"],
        attention=renderer.attention,
        readout=renderer.readout,
        head=head_config(spec),
        deployment=spec["deployment"],
        head_width=width,
        tasks=renderer.limits,
        data=options,
        training=dict(experiment.training),
    )
    validation = (
        check_training(components, experiment, renderer, options, profile)
        if training_checks
        else check_choice_policy(
            components["task"], spec["deployment"]["choice_strategy"], "deployment"
        )
    )
    specific = (*backbone_conflicts, *check_scoring_layout(renderer, head), *validation)
    if renderer.material_boundary_conflict:
        specific += (renderer.material_boundary_conflict,)
    conflicts = (*specific, *check_requirements(components, specific))
    assembly = None
    if not conflicts:
        rows = {
            kind: [renderer.row_of[code] for code in codes]
            for kind, codes in renderer.view_labels.items()
        }
        assembly = Assembly(
            spec,
            content,
            renderer,
            rows,
            config,
            profile,
            options,
            experiment.component_code,
        )
    return Plan(
        resolved=resolved, components=components, conflicts=conflicts, assembly=assembly
    )


def resolve_recipe(experiment, base, *, training_checks=True):
    parts = experiment.components
    backbone = parts["backbone"]
    config, profile, adapter = resolve_backbone_profile(base)
    head = {"initialization": "random", **parts["head"]}
    template_config = parts["template"]
    spec = {
        "types": parts["types"],
        "labels": parts["labels"],
        "body": template_config["body"],
    }
    if "prompt" in template_config:
        spec["prompt"] = template_config["prompt"]
    if parts.get("question_layout") == "joint":
        spec["question_layout"] = "joint"
    choices = parts["labels"].get("choice", [])
    if (
        len(choices) == 1
        and "noul" not in parts["types"]
        and (
            experiment.data["choice_strategy"] != "listwise"
            or experiment.deployment["choice_strategy"] == "pointwise"
        )
    ):
        # A one-option label table has no second row to reuse for an internal false/true view.
        second = "B" if choices[0] != "B" else "A"
        spec["labels"] = {**parts["labels"], "noul": [choices[0], second]}
    attention = backbone["attention"]
    if attention is None:
        attention = (
            "bidirectional"
            if parts["question_layout"] == "joint"
            else ("prefix" if adapter.is_encoder else "causal")
        )
    if adapter.is_encoder and head["initialization"] == "token":
        raise DiagnosticError(
            Conflict(
                "head.token_initialization",
                "head",
                "token initialization requires a causal LM",
            )
        )
    max_tokens = experiment.data["max_prompt_tokens"]
    if adapter.is_encoder:
        max_tokens = min(max_tokens, config.max_position_embeddings)
    spec.update(attention=attention, max_prompt_tokens=max_tokens)
    spec.update(format_id=NATIVE_TEMPLATE_FORMAT, readout=parts["readout"]["type"])
    spec["deployment"] = dict(experiment.deployment)
    spec["component_code"] = component_manifest(experiment.component_code)
    spec["data_components"] = dict(sorted(experiment.data_components.items()))
    spec["question_schema"] = MODEL_QUESTION_SCHEMA
    if head["initialization"] == "token":
        spec["label_tokens"] = "standalone"
    spec["components"] = {
        "backbone": {"profile": profile, "attention": attention},
        "template": {"type": template_config["name"]},
        "readout": parts["readout"],
        "head": head,
    }
    spec["components"] = {
        name: {
            **settings,
            "interface_version": INTERFACE_VERSIONS[COMPONENT_GROUPS[name]],
        }
        for name, settings in spec["components"].items()
    }
    content = encode_spec(spec)
    return resolve_assembly(
        experiment,
        base,
        spec,
        content,
        config,
        profile,
        adapter,
        training_checks=training_checks,
    )


def require_assembly(plan):
    if plan.conflicts:
        raise ValueError(format_conflicts(plan.report()))
    return plan.assembly


def assemble(experiment, base):
    return require_assembly(compile_recipe(experiment, base))


def compile_recipe(
    experiment, base, *, inspect_model=False, device=None, training_checks=True
):
    """Resolve the native recipe, optionally checking model shapes on CPU."""
    with using_components(experiment.component_code):
        return compile_selected(
            experiment,
            base,
            inspect_model=inspect_model,
            device=device,
            training_checks=training_checks,
        )


def compile_selected(experiment, base, *, inspect_model, device, training_checks):
    try:
        plan = resolve_recipe(experiment, base, training_checks=training_checks)
    except DiagnosticError as exc:
        return Plan(resolved={"base": str(base)}, conflicts=(exc.conflict,))
    except ImportError as exc:
        return Plan(
            resolved={"base": str(base)},
            conflicts=(dependency_conflict(exc, "backbone"),),
        )
    except ASSEMBLY_ERRORS as exc:
        return Plan(
            resolved={"base": str(base)},
            conflicts=(Conflict("recipe.invalid", "recipe", str(exc)),),
        )
    if plan.ok and inspect_model:
        try:
            validate_attention_backend(
                plan.assembly.profile,
                plan.assembly.template.attention,
                experiment.training["attention_backend"],
                device,
            )
        except ASSEMBLY_ERRORS as exc:
            return plan.with_conflicts(
                Conflict.rule(
                    "training.attention_backend",
                    "training",
                    str(exc),
                    alternatives=[
                        (
                            {"training.attention_backend": "sdpa"},
                            "Selects the SDPA training attention backend.",
                        )
                    ],
                )
            )
        try:
            plan.assembly.inspect_model(experiment.training, device)
        except ImportError as exc:
            return plan.with_conflicts(dependency_conflict(exc, "model"))
        except ASSEMBLY_ERRORS as exc:
            return plan.with_conflicts(Conflict("model.shape", "model", str(exc)))
    return plan
