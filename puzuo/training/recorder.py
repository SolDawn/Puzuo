"""Run validation and publish checkpoints at completed optimizer steps."""

from time import monotonic

import torch.distributed as dist

from ..core.backbones import VARLEN_BACKENDS
from ..evaluate import collect_questions, groups as metric_groups, metrics
from .checkpoints import gather_rng, save_checkpoint
from .sharding import (
    background_checkpoint_group,
    checkpoint_can_overlap,
    checkpoint_snapshot_bytes,
    save_sharded,
    use_fsdp,
)


class RunRecorder:
    def __init__(
        self,
        root,
        plan,
        config,
        header,
        identity,
        session,
        validation_rows,
        decider,
        reporter,
    ):
        self.root = root
        self.plan = plan
        self.config = config
        self.header = header
        self.identity = identity
        self.session = session
        self.validation_rows = validation_rows
        self.decider = decider
        self.reporter = reporter
        self.checkpoint_seconds = 0.0
        self.sharded = use_fsdp(config, session.distributed.world)
        self.pending = None
        self.checkpoint_group = None
        self.validation_group = None
        self.try_background = self.sharded and config.get("optimize_for") in (
            "balanced",
            "speed",
        )
        self.snapshot_bytes = (
            checkpoint_snapshot_bytes(decider) if self.try_background else 0
        )
        self.last_checkpoint_compute = 0.0
        self.previous_write = None

    def validate(self, steps):
        started = monotonic()
        distributed = self.session.distributed
        if (
            distributed.world > 1
            and self.validation_group is None
            and dist.is_gloo_available()
        ):
            self.validation_group = dist.new_group(backend="gloo")
        if self.reporter:
            self.reporter.clear()
        model = self.decider.backbone
        head = self.decider.head
        backend = model.config._attn_implementation if model is not None else None
        if backend in VARLEN_BACKENDS:
            model.config._attn_implementation = "sdpa"
        if model is not None:
            model.eval()
        head.eval()
        try:
            template = self.plan.template
            strategy = self.plan.spec["deployment"]["choice_strategy"]
            result, _ = collect_questions(
                model,
                self.decider.scorer,
                self.validation_rows,
                template.tokenizer,
                distributed.device,
                self.config["eval_batch_size"],
                self.header,
                template.view_tasks,
                strategy,
                score_batch=self.decider.validation_scores if self.sharded else None,
                distributed=distributed if distributed.world > 1 else None,
                gather_group=self.validation_group,
            )
        finally:
            if model is not None:
                model.config._attn_implementation = backend
                model.train()
            head.train(self.config["trainable"] != "backbone")

        def report():
            summary = {
                kind: metrics(logits, counts, targets, 1.0, template.view_tasks[kind])
                for kind, logits, counts, targets in metric_groups(result)
            }
            self.reporter.validation_seconds += monotonic() - started
            self.reporter.record(
                "validation",
                steps,
                choice_strategy=strategy,
                metrics=summary,
                elapsed_seconds=monotonic() - self.reporter.start_time,
            )
            print(f"validation step={steps} choice_strategy={strategy}", flush=True)
            for kind, values in summary.items():
                fields = "  ".join(
                    f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                    for k, v in values.items()
                )
                print(f"  {kind}  {fields}", flush=True)

        distributed.on_primary(report)

    def flush_checkpoint(self):
        if self.pending is not None:
            started = monotonic()
            complete, checkpoint = self.pending
            self.pending = None
            complete()
            if self.reporter:
                print(f"Saved sharded checkpoint at {checkpoint}", flush=True)
            waited = monotonic() - started
            if waited >= 0.1:
                self.previous_write = (
                    waited
                    + self.session.optimizer_steps_seconds
                    - self.last_checkpoint_compute
                )
            self.checkpoint_seconds += waited

    def close(self):
        try:
            self.flush_checkpoint()
        finally:
            if self.checkpoint_group is not None:
                dist.destroy_process_group(self.checkpoint_group)
            if self.validation_group is not None:
                dist.destroy_process_group(self.validation_group)

    def checkpoint(self, progress, *, final=False):
        self.flush_checkpoint()
        started = monotonic()
        distributed = self.session.distributed
        keep = self.config["save_total_limit"]
        rng = (
            gather_rng(distributed.device, distributed.rank, distributed.world)
            if keep
            else None
        )
        checkpoint = self.root / "checkpoints" / f"step-{progress.steps:08d}"

        if self.sharded:
            use_background = False
            compute = self.session.optimizer_steps_seconds
            if not final and (self.try_background or self.checkpoint_group is not None):
                decision = (
                    checkpoint_can_overlap(
                        compute - self.last_checkpoint_compute,
                        self.snapshot_bytes,
                        self.previous_write,
                    )
                    if distributed.rank == 0
                    else None
                )
                use_background = distributed.broadcast([decision])
                if use_background and self.checkpoint_group is None:
                    self.checkpoint_group = background_checkpoint_group(
                        self.snapshot_bytes, distributed
                    )
                    self.try_background = False
            self.last_checkpoint_compute = compute
            complete = save_sharded(
                checkpoint,
                self.decider,
                self.session.optimizer,
                self.session.scheduler,
                self.identity,
                vars(progress),
                rng,
                keep,
                distributed,
                background=self.checkpoint_group if use_background else None,
            )
            if complete is not None:
                self.pending = (complete, checkpoint)
                if self.reporter:
                    print(
                        f"Writing sharded checkpoint in background at {checkpoint}",
                        flush=True,
                    )
            elif self.reporter:
                print(
                    f"Saved sharded checkpoint at step {progress.steps} to {checkpoint}",
                    flush=True,
                )
            elapsed = monotonic() - started
            if complete is None:
                self.previous_write = elapsed
            self.checkpoint_seconds += elapsed
            return

        def save():
            self.reporter.clear()
            save_checkpoint(
                checkpoint,
                self.decider.backbone,
                self.decider.head,
                self.identity,
                vars(progress),
                self.session.optimizer,
                self.session.scheduler,
                rng,
                keep,
                tuning=self.config["backbone_tuning"],
            )
            print(
                f"Saved checkpoint at step {progress.steps} to {checkpoint}", flush=True
            )

        distributed.on_primary(save)
        self.checkpoint_seconds += monotonic() - started

    def step_finished(self, progress, finished, epoch, loss, learning_rates):
        if self.reporter:
            self.reporter.step(progress, epoch, loss, learning_rates)
        eval_steps = self.config["eval_steps"]
        if self.validation_rows is not None and (
            finished or progress.steps % eval_steps == 0
        ):
            self.validate(progress.steps)

        save_steps = self.config["save_steps"]
        if (
            not finished
            and self.config["save_total_limit"]
            and save_steps
            and progress.steps % save_steps == 0
        ):
            self.checkpoint(progress)
