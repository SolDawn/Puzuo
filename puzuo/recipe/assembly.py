"""Resolve the components selected by a recipe into one portable model specification."""

from dataclasses import dataclass
import json

from ..core.backbones import (
    local_tokenizer,
    backbone_adapter,
    resolve_backbone,
    resolve_backbone_profile,
    validate_attention_backend,
)
from ..core.catalog import component_manifest, using_components
from ..core.contracts import AssemblyError, Conflict, DiagnosticError, Plan
from ..core.extensions import (
    COMPONENT_GROUPS,
    INTERFACE_VERSIONS,
    validate_component_versions,
)
from ..core.heads import build_head, head_config, head_output_rows, resolve_head
from ..core.tasks import BINARY_VIEW, pointwise_labels, resolve_tasks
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

    def inspect_distillation(self, training):
        from ..core.catalog import plugins

        for _, extension, options in plugins("distillers"):
            if validate := getattr(extension, "validate_plan", None):
                validate(self, training, options)

    def inspect_export(self, training):
        from ..artifacts.formats import selected_format
        from .controls import verification

        try:
            fmt, _ = selected_format(self.component_code, training)
            fmt.check(
                {"decision": self.spec, "training": training},
                verification(training.get("export_verify", False))["enabled"],
            )
            if fmt.kind != "native" and any(
                g == "quantizers" for g, _ in self.component_code
            ):
                raise ValueError(
                    f"export.format {fmt.name} requires unquantized native weights"
                )
        except ValueError as exc:
            raise DiagnosticError(
                Conflict(
                    "export.format",
                    "export",
                    str(exc),
                    fields=("export.format", "backbone.path", "head", "readout"),
                )
            ) from exc

    def inspect_model(self, training, device=None):
        import torch
        from ..core.attention import BackboneBatch
        from ..core.scoring import read_features
        from ..training.prefix import pack_inputs

        self.inspect_export(training)
        self.inspect_distillation(training)
        adapter = backbone_adapter(self.profile["model_type"])
        if check_runtime := getattr(adapter, "check_runtime", None):
            check_runtime(self.template.attention, device)
        from ..core.tuning import Lifecycle

        tuner = Lifecycle(training["backbone_tuning"])
        if hasattr(tuner, "validate_plan"):
            tuner.call("validate_plan", self.template.attention, training)
        if hasattr(tuner, "inspect"):
            tuner.call("inspect", adapter, self.backbone_config, self.profile, training)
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
            features = inspect_features(
                head.module, self.template.readout_impl, features
            )
            if routes := getattr(head.module, "task_scorers", None):
                for kind, branch in routes.items():
                    limits = counts.clamp(max=branch.output_rows)
                    logits = head.module.route(
                        features.float(), limits, [kind] * questions, branch.output_rows
                    )
                    if (
                        logits.shape != (questions, branch.output_rows)
                        or not torch.isfinite(logits).all()
                    ):
                        raise ValueError(f"heads.{kind} produced invalid scores")
            elif candidate:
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


def inspect_features(module, readout, features):
    import torch

    if network := getattr(module, "token_graph", None):
        features = network.probe(readout)
    if getattr(module, "feature_layers", ()):
        features = torch.cat(
            [
                features.new_zeros((*features.shape[:-1], n))
                for n in module.input_widths
            ],
            dim=-1,
        )
    return features


def encode_spec(spec):
    return (json.dumps(spec, ensure_ascii=False, indent=2) + "\n").encode()


def load_model_inputs(config, *, require_train=True, changes=None, content=None):
    try:
        model = load_model(
            config, require_train=require_train, changes=changes, content=content
        )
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

    from ..core.attention import native_visibility

    head, _ = resolve_head(head_config(spec))
    tokenizer = local_tokenizer(base)
    renderer = DecisionPrompt(tokenizer, spec)
    training = experiment.training
    if "shared_prefix_training" in training.get("automatic_options", ()):
        from ..core.readouts import supports_packed

        training["shared_prefix_training"] = (
            training["trainable"] != "head"
            and not renderer.network_inputs
            and not renderer.joint
            and native_visibility()
            and supports_packed(renderer.readout_impl)
            and renderer.attention in profile["packed_attention_modes"]
            and training["attention_backend"] == "sdpa"
        )
    if renderer.network_inputs:
        from .network import check_streams

        check_streams(
            renderer.network_inputs,
            renderer.attention,
            training["shared_prefix_training"],
            training["trainable"] == "head",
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
    from ..core.registry import negotiate

    clashes = negotiate(components, experiment.component_code)
    conflicts = (*specific, *clashes, *check_requirements(components, specific))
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


def check_tower_losses(experiment, network, widths):
    from ..core import catalog
    from .network import check_retrieval

    for (group, name), code in experiment.component_code.items():
        if group != "losses":
            continue
        factory = catalog.instantiate(code)
        if getattr(factory, "scope", None) == "retrieval":
            check_retrieval(
                network,
                widths,
                experiment.components["types"],
                experiment.training["batch_size"],
                code.options or {},
                f"loss.{code.order}",
                getattr(factory, "batch_negatives", False),
            )


def resolve_recipe(experiment, base, *, training_checks=True):
    parts = experiment.components
    backbone = parts["backbone"]
    try:
        config, profile, adapter = resolve_backbone_profile(base)
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise DiagnosticError(
            Conflict(
                "backbone.missing",
                "backbone",
                f"cannot load the local backbone configuration at {exc.filename or base}",
                fields=("backbone.path",),
            )
        ) from exc
    head = {"initialization": "random", **parts["head"]}
    if "graph" in head:
        from copy import deepcopy
        from .structure import normalize_layers

        head["graph"] = deepcopy(head["graph"])
        normalize_layers(head["graph"], config.num_hidden_layers)
        if "branches" in head["graph"] and (
            experiment.data["choice_strategy"] != "listwise"
            or experiment.deployment["choice_strategy"] != "listwise"
        ):
            raise ValueError(
                "independent heads require listwise views. Use a shared head for binary pointwise conversions."
            )
    if getattr(adapter, "embedding_only", False):
        from .network import check_embedding_source

        check_embedding_source(
            head.get("graph", {}).get("network"), head.get("initialization")
        )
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
    choices = pointwise_labels(parts["labels"], resolve_tasks(parts["types"]))
    if (
        len(choices) == 1
        and BINARY_VIEW not in parts["types"]
        and (
            experiment.data["choice_strategy"] != "listwise"
            or experiment.deployment["choice_strategy"] == "pointwise"
        )
    ):
        # A one-option label table has no second row to reuse for an internal false/true view.
        second = "B" if choices[0] != "B" else "A"
        spec["labels"] = {**parts["labels"], BINARY_VIEW: [choices[0], second]}
    attention = backbone["attention"]
    if attention is None:
        attention = (
            "bidirectional"
            if parts["question_layout"] == "joint"
            or (adapter.is_encoder and head.get("graph", {}).get("network"))
            else ("prefix" if adapter.is_encoder else "causal")
        )
    if head.get("graph", {}).get("backbones"):
        from ..core.ensemble import resolve_encoders

        resolve_encoders(head["graph"], base, attention)
    widths = {}
    if network := head.get("graph", {}).get("network"):
        from .network import geometry
        from ..core.catalog import implementation

        from ..core.media import resolve_media

        resolve_media(network, base, config, attention, experiment)
        widths = geometry(
            network,
            config.hidden_size,
            [b["hidden_size"] for b in head["graph"].get("backbones", ())],
            lambda name: getattr(implementation("blocks", name), "shape", "same"),
        )
    check_tower_losses(experiment, network, widths)
    if adapter.is_encoder and head["initialization"] == "token":
        raise DiagnosticError(
            Conflict.rule(
                "head.token_initialization",
                "head",
                "token initialization requires a causal LM",
                fields=("head.options.initialization", "backbone.path"),
            )
        )
    max_tokens = experiment.data["max_prompt_tokens"]
    if adapter.is_encoder:
        limit = (
            adapter.token_limit(config)
            if hasattr(adapter, "token_limit")
            else config.max_position_embeddings
        )
        max_tokens = min(max_tokens, limit)
    spec.update(attention=attention, max_prompt_tokens=max_tokens)
    spec.update(format_id=NATIVE_TEMPLATE_FORMAT, readout=parts["readout"]["type"])
    spec["deployment"] = dict(experiment.deployment)
    if "task_losses" in parts:
        spec["task_losses"] = parts["task_losses"]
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
        raise AssemblyError(plan.report())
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
                    fields=("training.attention_backend", "backbone.attention"),
                )
            )
        try:
            plan.assembly.inspect_model(experiment.training, device)
        except DiagnosticError as exc:
            return plan.with_conflicts(exc.conflict)
        except ImportError as exc:
            return plan.with_conflicts(dependency_conflict(exc, "model"))
        except ASSEMBLY_ERRORS as exc:
            return plan.with_conflicts(Conflict("model.shape", "model", str(exc)))
    return plan
