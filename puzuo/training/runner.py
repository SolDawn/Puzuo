"""Train the selected backbone and scoring head and record a versioned run."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from functools import partial
import hashlib
from pathlib import Path
import shlex
import sys
from time import monotonic
from uuid import uuid4

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from ..cache import cache_session
from ..core.backbones import (
    load_backbone,
    resolve_backbone_profile,
    validate_attention_backend,
)
from ..core.catalog import component_manifest, using_components
from ..core.heads import head_config
from ..data.prepared import check_base, read_prepared
from ..data.splits import prepare_model
from ..export import export_checkpoint
from ..recipe.assembly import (
    ASSEMBLY_ERRORS,
    assemble,
    encode_spec,
    load_model_inputs,
    require_assembly,
    resolve_assembly,
)
from ..recipe.compatibility import validate_training_views
from ..recipe.configuration import Experiment, file_sha256, lora_options
from ..recipe.fingerprints import training_runtime
from ..runs.checkpoints import run_checkpoint
from ..runs.snapshot import (
    create_run,
    read_definition,
    run_base,
    run_components,
    run_split,
    saved_view,
    write_run,
)
from .batching import collate_training
from .checkpoints import (
    RUN_CONTROLS,
    check_checkpoint_identity,
    read_checkpoint,
    restore_checkpoint,
    restore_rng,
)
from .features import frozen_rows
from .sharding import (
    check_full_memory,
    full_memory_budget,
    restore_sharded,
    shard_decider,
    use_fsdp,
)
from .performance import RecomputePolicy, automatic_batching, training_backend
from .recorder import RunRecorder
from .reporting import TrainingReporter, report_training_start
from .resources import build_training_model, training_optimizer, training_schedule
from .session import DistributedRun, TrainingProgress, TrainingSession


def apply_training_overrides(config, args):
    for key in ("max_steps", "save_steps", "eval_steps"):
        override = getattr(args, key)
        if override is not None:
            config[key] = override
    args.max_steps = config["max_steps"]
    return config


def initialize_run(definition, base, args, distributed):
    config = definition.experiment.training
    budget = full_memory_budget(config, distributed)
    loaded = None
    result: tuple[str | None, str | None] = (None, None)
    if distributed.rank == 0:
        try:
            prepared = prepare_model(
                definition, base, inspect_model=True, device=distributed.device
            )
            plan = prepared.assembly
            validation = (
                prepared.splits["validation"]
                if config["eval_steps"] is not None
                else None
            )
            loaded = load_training_data(
                prepared.splits["train"], validation, plan, base, config
            )
            check_full_memory(plan, loaded[1], config, budget)
            root = create_run(
                definition,
                base,
                prepared,
                training=config,
                resume=args.resume,
                resume_controls=RUN_CONTROLS,
            )
            result = (str(root), None)
        except ASSEMBLY_ERRORS as exc:
            result = (None, str(exc))
    root, error = distributed.broadcast([result])
    if error is not None:
        raise ValueError(error)
    root = Path(root)
    lock = read_definition(root)
    if loaded is None:
        plan = assemble(definition.experiment, base)
        validation = (
            run_split(root, lock, "validation", base=base)
            if config["eval_steps"] is not None
            else None
        )
        loaded = load_training_data(
            run_split(root, lock, "train", base=base), validation, plan, base, config
        )
    if hashlib.sha256(plan.content).hexdigest() != lock["decision_sha256"]:
        raise ValueError("the resolved model differs from the run definition")
    return root, lock, plan, loaded


def load_training_data(data, validation_path, plan, base, config):
    header, rows = read_prepared(data)
    check_base(base, header)
    share = config["shared_prefix_training"]
    validation_rows = None
    if validation_path is not None:
        _, validation_rows = read_prepared(validation_path, expected=header)
    validate_training_views(
        config,
        any(row.pair_length for row in rows.metadata),
        any(plan.template.view_tasks[row.kind].ordered for row in rows.metadata),
    )
    if share and any(type(row.material_id) is not int for row in rows.metadata):
        raise ValueError(
            "shared-prefix training requires material IDs in prepared training data"
        )
    attention = header["attention"]
    template = plan.spec
    initial_ids = header["init_label_ids"]
    expected_initial_ids = (
        plan.template.row_ids
        if head_config(template).get("initialization") == "token"
        else []
    )
    if initial_ids != expected_initial_ids:
        raise ValueError("prepared answer IDs do not match the head initialization")
    if attention != template["attention"] or header["readout"] != template["readout"]:
        raise ValueError(
            "prepared attention and readout must match the deployment template"
        )
    if (
        header["head_rows"] != plan.head_rows
        or header["label_ids"] != plan.template.row_ids
    ):
        raise ValueError(
            "prepared answer rows and task options must match the decision template"
        )
    return data, header, rows, validation_rows


def checkpoint_identity(data, base, plan, config, schedule_steps, distributed):
    digest = distributed.broadcast(
        [file_sha256(data) if distributed.rank == 0 else None]
    )
    return {
        "training_data": digest,
        "backbone_profile": plan.profile,
        "world_size": distributed.world,
        "device_type": distributed.device.type,
        "training_settings": {
            key: value for key, value in config.items() if key not in RUN_CONTROLS
        },
        "schedule_steps": schedule_steps,
    }


class LogTee:
    def __init__(self, stream, log):
        self.stream = stream
        self.log = log

    def write(self, text):
        self.log.write(text)
        return self.stream.write(text)

    def flush(self):
        self.log.flush()
        self.stream.flush()

    def isatty(self):
        return False


def restore_training_progress(
    path,
    state,
    identity,
    batch_counts,
    epoch_steps,
    schedule_config,
    total_steps,
    decider,
    optimizer,
    scheduler,
    sharded,
    distributed,
):
    check_checkpoint_identity(path, state, identity)
    progress = TrainingProgress.from_checkpoint(
        state["progress"],
        batch_counts,
        epoch_steps,
        schedule_config["gradient_accumulation"],
        total_steps,
    )
    if sharded:
        restore_sharded(path, decider, optimizer, scheduler, state)
    else:
        restore_checkpoint(
            path, state, decider.backbone, decider.head, optimizer, scheduler
        )
    restore_rng(state["rng"][distributed.rank], distributed.device)
    if distributed.rank == 0:
        print(
            f"Resuming at step={progress.steps} epoch={progress.epoch + 1} batch={progress.batches_seen}",
            flush=True,
        )
    return progress


def peak_allocations(distributed):
    peak = (
        torch.cuda.max_memory_allocated(distributed.device)
        if distributed.device.type == "cuda"
        else None
    )
    peaks: list[int | None] | None = None if peak is None else [peak]
    if distributed.world > 1:
        peaks = [None] * distributed.world
        dist.all_gather_object(peaks, peak)
    return peak, peaks


def agreed_training_backend(plan, config, distributed):
    backend, amp = training_backend(plan, config, distributed.device)
    if distributed.world > 1:
        choices: list[tuple[str, bool] | None] = [None] * distributed.world
        dist.all_gather_object(choices, (backend, amp))
        if len(set(choices)) > 1:
            backend = config["attention_backend"]
            amp = all(choice is not None and choice[1] for choice in choices)
    return backend, amp


def train_run(args, base, config, distributed, root, plan, loaded, reporter, saved):
    data, header, rows, validation_rows = loaded
    if distributed.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(distributed.device)
    setup_started = monotonic()
    backend, amp = agreed_training_backend(plan, config, distributed)
    decider, pissa_seconds = build_training_model(
        plan, base, header, config, distributed, backend, amp, root, args.resume
    )
    model_setup_seconds = monotonic() - setup_started
    sharded = use_fsdp(config, distributed.world)
    fsdp_mixed_precision = shard_decider(decider, config, amp=amp) if sharded else False
    optimizer, trainable = training_optimizer(decider, config)

    def frozen_backbone(selected_backend=backend):
        if decider.backbone is not None and selected_backend == backend:
            return decider.backbone
        devices = [distributed.device] if distributed.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            return (
                load_backbone(
                    base,
                    distributed.device,
                    plan.backbone_config,
                    attn_implementation=selected_backend,
                    attention=header["attention"],
                )
                .eval()
                .requires_grad_(False)
            )

    reused = validation_reused = feature_seconds = None
    if config["trainable"] == "head":
        started = monotonic()
        rows, reused = frozen_rows(
            saved, plan, rows, backend, amp, distributed, frozen_backbone
        )
        decider.backbone = None
        if validation_rows is not None:
            validation_rows, validation_reused = frozen_rows(
                saved,
                plan,
                validation_rows,
                "sdpa",
                False,
                distributed,
                partial(frozen_backbone, "sdpa"),
                split="validation",
            )
        feature_seconds = monotonic() - started
    model = decider
    if distributed.world > 1 and not sharded:
        model = DistributedDataParallel(
            decider,
            device_ids=[distributed.local_rank],
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
        )
    state = read_checkpoint(args.resume) if args.resume is not None else None
    batching = (
        state["identity"]["automatic_batching"]
        if state is not None
        else automatic_batching(
            rows, config, plan.backbone_config, trainable, distributed, backend, amp
        )
    )
    schedule_config = {**config, **batching}
    fallback = config if batching else None
    total_steps, batch_counts, epoch_steps, scheduler, schedule_steps = (
        training_schedule(
            schedule_config,
            args.max_steps,
            optimizer,
            rows,
            distributed,
            backend,
            fallback=fallback,
        )
    )
    if distributed.rank == 0:
        print(
            f"batch_size={schedule_config['batch_size']} accumulation={schedule_config['gradient_accumulation']} "
            f"questions={len(rows)} epochs={config['epochs']} steps={total_steps} world_size={distributed.world} "
            f"trainable_parameters={sum(p.numel() for p in trainable)}",
            flush=True,
        )
        if batching:
            print(
                f"Automatic batching: up to {batching['max_batch_tokens']} tokens per microbatch",
                flush=True,
            )
    identity = None
    if args.resume or config["save_total_limit"]:
        identity = checkpoint_identity(
            data, base, plan, config, schedule_steps, distributed
        )
        identity.update(
            attention_backend=backend,
            bf16_autocast=amp,
            fsdp_mixed_precision=fsdp_mixed_precision,
            automatic_batching=batching,
        )
    progress = TrainingProgress()
    if state is not None:
        progress = restore_training_progress(
            args.resume,
            state,
            identity,
            batch_counts,
            epoch_steps,
            schedule_config,
            total_steps,
            decider,
            optimizer,
            scheduler,
            sharded,
            distributed,
        )
        del state

    template = plan.template
    collate_rows = partial(
        collate_training,
        pad_token_id=template.tokenizer.pad_token_id,
        head_rows=header.get("head_rows"),
        with_ordinal=bool(config["ordinal_loss_weight"]),
        with_pairs=bool(config["choice_consistency_weight"]),
        attention=header["attention"],
        tasks=template.view_tasks,
        attention_backend=config["attention_backend"],
        shared_prefix_limit=config["shared_prefix_max_tokens"]
        if config["shared_prefix_training"]
        else None,
    )
    session = TrainingSession(
        model,
        optimizer,
        scheduler,
        trainable,
        schedule_config,
        distributed,
        backend=backend,
        fallback=fallback,
    )
    session.recompute = RecomputePolicy(decider, config, distributed.device, trainable)
    recorder = RunRecorder(
        root,
        plan,
        config,
        header,
        identity,
        session,
        validation_rows,
        decider,
        reporter,
    )
    parallelism = "fsdp" if sharded else "ddp" if distributed.world > 1 else "single"
    if reporter:
        report_training_start(
            reporter,
            progress,
            total_steps,
            parallelism,
            config,
            backend,
            amp,
            session,
            fsdp_mixed_precision,
            reused,
            validation_reused,
            feature_seconds,
            rows,
            validation_rows,
        )
    try:
        session.fit(rows, collate_rows, progress, total_steps, recorder.step_finished)
        by_task = session.task_metrics()
        recorder.checkpoint(progress, final=True)
    finally:
        recorder.close()
    peak, peaks = peak_allocations(distributed)
    summary = {}
    if reporter:
        policy = session.recompute
        print(
            f"Local batches={policy.batches} shared_prefix_batches={policy.packed_batches} "
            f"recomputed_batches={policy.recomputed_batches} peak_allocated_bytes={peak}"
        )
        elapsed = monotonic() - reporter.start_time
        train_seconds = (
            elapsed - reporter.validation_seconds - recorder.checkpoint_seconds
        )
        qps = (
            (progress.examples_seen - reporter.start_questions) / train_seconds
            if train_seconds > 0
            else 0.0
        )
        summary = dict(
            parallelism=parallelism,
            trainable=config["trainable"],
            backend=backend,
            optimize_for=config.get("optimize_for"),
            questions_per_second=qps,
            training_seconds=train_seconds,
            validation_seconds=reporter.validation_seconds,
            checkpoint_seconds=recorder.checkpoint_seconds,
            model_setup_seconds=model_setup_seconds,
            optimizer_steps_seconds=session.optimizer_steps_seconds,
            batch_seconds=session.batch_seconds,
            batch_size=schedule_config["batch_size"],
            gradient_accumulation=schedule_config["gradient_accumulation"],
            max_batch_tokens=schedule_config.get("max_batch_tokens"),
            automatic_batching=bool(batching),
            task_weights=config.get("task_weights", {}),
            by_task=by_task,
            lora_options=lora_options(config),
            pissa_setup_seconds=pissa_seconds,
            pissa_stage_seconds=getattr(decider.backbone, "puzuo_pissa_timings", None),
            bf16_autocast=amp,
            feature_cache_hit=reused,
            validation_feature_cache_hit=validation_reused,
            fsdp_mixed_precision=fsdp_mixed_precision,
            feature_seconds=feature_seconds,
            local_batches=policy.batches,
            shared_prefix_batches=policy.packed_batches,
            recomputed_batches=policy.recomputed_batches,
            peak_allocated_bytes=peak,
            peak_allocated_bytes_by_rank=peaks,
            trainable_parameters=sum(p.numel() for p in trainable),
        )
    remaining_limit = min(sum(epoch_steps), schedule_steps or sum(epoch_steps))
    if (
        config["save_total_limit"]
        and distributed.world == 1
        and progress.steps < remaining_limit
    ):
        print(
            f"Continue training: puzuo train --resume {shlex.quote(str(root))} "
            f"--max-steps {remaining_limit} --device {distributed.device}"
        )
    return progress.steps, summary


def resume_snapshot(args, parent, saved, base, config, distributed, code):
    if training_runtime() != saved["training_runtime"]:
        raise ValueError(
            "resume definition differs in: training_runtime; restore the recorded training environment"
        )
    if any(config[k] != saved["training"][k] for k in config if k not in RUN_CONTROLS):
        raise ValueError("resume definition differs in: training")
    spec = saved["decision"]
    cfg, profile, adapter = resolve_backbone_profile(
        base, expected_profile=spec["components"]["backbone"]["profile"]
    )
    experiment = Experiment(
        saved["data_options"],
        config,
        {k: Path(v["source"]) for k, v in saved["data"].items()},
        parent.parent,
        {},
        component_code=code,
        deployment=spec["deployment"],
    )
    plan = require_assembly(
        resolve_assembly(
            experiment, base, spec, encode_spec(spec), cfg, profile, adapter
        )
    )
    validate_attention_backend(
        profile, spec["attention"], config["attention_backend"], distributed.device
    )
    train = run_split(parent, saved, "train", base=base)
    validation = (
        run_split(parent, saved, "validation", base=base)
        if config["eval_steps"]
        else None
    )
    loaded = load_training_data(train, validation, plan, base, config)
    budget = full_memory_budget(config, distributed)
    result: tuple[str | None, str | None] | None = None
    if distributed.rank == 0:
        try:
            check_full_memory(plan, loaded[1], config, budget)
            identity = {
                **saved,
                "training": config,
                "base": {**saved["base"], "path": str(base)},
                "run_id": uuid4().hex,
                "resumed_from": str(args.resume),
            }
            views = {
                view: saved_view(parent, saved, view, base=base)
                for view in saved["prepared"]
            }
            result = (str(write_run(parent.parent, identity, code, views)), None)
        except ASSEMBLY_ERRORS as exc:
            result = (None, str(exc))
    root, error = distributed.broadcast([result])
    if error:
        raise ValueError(error)
    root = Path(root)
    return root, read_definition(root), plan, loaded


def run_training(args, base, config, distributed, initialized, started):
    root, saved, plan, loaded = initialized
    preparation_seconds = monotonic() - started

    def run(reporter):
        step, summary = train_run(
            args, base, config, distributed, root, plan, loaded, reporter, saved
        )
        export_started = monotonic()
        try:
            if config["export_on_finish"]:

                def export():
                    _, checkpoint = run_checkpoint(root)
                    try:
                        export_checkpoint(
                            checkpoint,
                            base,
                            root / "export",
                            distributed.device,
                            saved,
                            plan.component_code,
                            include_component_code=config.get(
                                "export_include_component_code", False
                            ),
                        )
                    except ASSEMBLY_ERRORS as exc:
                        raise RuntimeError(
                            f"checkpoint saved; export failed: {exc}. Retry with puzuo export {root}"
                        ) from exc

                distributed.on_primary(export)
        finally:
            if reporter:
                reporter.record(
                    "training_summary",
                    step,
                    **summary,
                    preparation_seconds=preparation_seconds,
                    export_seconds=monotonic() - export_started
                    if config["export_on_finish"]
                    else 0.0,
                    total_seconds=monotonic() - started,
                )

    if distributed.rank == 0:
        with (
            (root / "logs" / "train.log").open(
                "x", encoding="utf-8", buffering=1
            ) as log,
            (root / "logs" / "metrics.jsonl").open(
                "x", encoding="utf-8", buffering=1
            ) as metrics_file,
        ):
            reporter = TrainingReporter(
                sys.stderr, log, metrics_file, config["logging_steps"]
            )
            with (
                redirect_stdout(LogTee(sys.stdout, log)),
                redirect_stderr(LogTee(sys.stderr, log)),
            ):
                print(
                    f"Training {saved['name']} v{saved['version']} on {distributed.device}  |  {root}"
                )
                print(
                    f"Backbone: {plan.profile['model_type']}  |  Readout: {plan.template.readout}  |  Head: {head_config(plan.spec)['type']}"
                )
                try:
                    run(reporter)
                except ASSEMBLY_ERRORS as exc:
                    print(f"error: {exc}", file=log)
                    raise
                finally:
                    reporter.clear()
    else:
        run(None)


@cache_session()
def train(args):
    started = monotonic()
    if args.resume is not None:
        parent, args.resume = run_checkpoint(args.resume)
        identity = read_definition(parent)
        code = run_components(parent, identity)
    if args.model is None:
        if not args.resume:
            raise ValueError("provide a model YAML or --resume RUN")
        config = apply_training_overrides(dict(identity["training"]), args)
        base = run_base(identity, args.base)
        with using_components(code), DistributedRun.start(args.device) as distributed:
            initialized = resume_snapshot(
                args, parent, identity, base, config, distributed, code
            )
            run_training(args, base, config, distributed, initialized, started)
    else:
        if args.base:
            raise ValueError("--base applies to snapshot resume without a model YAML")
        definition, base = load_model_inputs(args.model)
        config = apply_training_overrides(definition.experiment.training, args)
        if (
            args.resume
            and component_manifest(definition.experiment.component_code)
            != identity["decision"]["component_code"]
        ):
            raise ValueError(
                "resume definition differs in: component_code; start a new run"
            )
        with (
            using_components(definition.experiment.component_code),
            DistributedRun.start(args.device) as distributed,
        ):
            initialized = initialize_run(definition, base, args, distributed)
            run_training(args, base, config, distributed, initialized, started)
    return initialized[0] if distributed.rank == 0 else None


def main(argv=None, *, prog=None):
    from ..cli.main import train_arguments

    parser = train_arguments(prog)
    args = parser.parse_args(argv) if not isinstance(argv, argparse.Namespace) else argv
    try:
        with redirect_stdout(sys.stderr):
            root = train(args)
        if root is not None:
            print(root)
    except ASSEMBLY_ERRORS as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
