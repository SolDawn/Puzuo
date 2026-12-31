"""Run validation and publish checkpoints at completed optimizer steps."""

import os
from pathlib import Path
from time import monotonic

import torch.distributed as dist

from ..core.backbones import VARLEN_BACKENDS
from ..evaluate import collect_questions, groups as metric_groups, metrics
from ..runs.selection import update_selection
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
        self.stop_file = os.getenv("PUZUO_STOP_FILE")
        self.paused = False

    def validate(self, progress):
        steps = progress.steps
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
            self.reporter.phase = "validation"
            self.reporter.record("validation_started", steps)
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
                # Both sharding engines need the same number of forwards per rank.
                # collect() pads uneven ranks and discards their padding predictions.
                score_batch=self.decider.validation_scores
                if self.sharded or self.config.get("zero_stage") == 3
                else None,
                distributed=distributed if distributed.world > 1 else None,
                gather_group=self.validation_group,
            )
        finally:
            if model is not None:
                model.config._attn_implementation = backend
                model.train()
            head.train(self.config["trainable"] != "backbone")

        scheduler = self.session.scheduler
        objective = getattr(scheduler, "validation_objective", None)
        metric = None

        def report():
            nonlocal metric
            summary = {
                kind: metrics(logits, counts, targets, 1.0, template.view_tasks[kind])
                for kind, logits, counts, targets in metric_groups(result)
            }
            if objective:
                from ..runs.selection import score

                metric = score(summary, objective)
            self.reporter.validation(steps, strategy, summary, monotonic() - started)
            self.session.event("validation", step=steps, metrics=summary)
            if "best_model" in self.config:
                progress.selection = update_selection(
                    self.config, progress.selection, summary, steps
                )

        distributed.on_primary(report)
        if objective:
            scheduler.step(distributed.broadcast([metric]))
        if "best_model" in self.config:
            progress.selection = distributed.broadcast([progress.selection])

    def flush_checkpoint(self):
        if self.pending is not None:
            started = monotonic()
            complete, checkpoint, step = self.pending
            self.pending = None
            complete()
            self.session.event("save", step=step)
            if self.reporter:
                self.reporter.checkpoint(
                    checkpoint, step, sharded=True, background=True
                )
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
        if self.reporter:
            self.reporter.clear()
            self.reporter.phase = "checkpoint"
            self.reporter.record(
                "checkpoint_started", progress.steps, sharded=self.sharded
            )
        best = progress.selection
        improved = best and best["step"] == progress.steps
        self.write_checkpoint(progress, final or improved)
        if self.pending is None:
            self.session.event("save", step=progress.steps)
        if improved and self.reporter:
            self.reporter.record("best_checkpoint", progress.steps, selection=best)
            print(
                f"  Best          {best['metric']} {best['value']:.5f}  |  step {progress.steps}",
                flush=True,
            )
        if self.reporter:
            self.reporter.phase = "training"

    @staticmethod
    def snapshot_progress(progress):
        state = vars(progress).copy()
        if state.get("task_state"):
            state["task_state"] = dict(state["task_state"])
        if state.get("feedback"):
            # An asynchronous checkpoint can outlive the current optimizer step.
            state["feedback"] = {k: v.copy() for k, v in state["feedback"].items()}
        return state

    def write_checkpoint(self, progress, final):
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

        if self.session.config.get("parallelism") == "deepspeed":
            from .zero import save as save_zero

            save_zero(
                checkpoint,
                self.session,
                self.identity,
                self.snapshot_progress(progress),
                rng,
                keep,
            )
            if self.reporter:
                self.reporter.checkpoint(checkpoint, progress.steps, sharded=True)
            self.checkpoint_seconds += monotonic() - started
            return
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
                self.snapshot_progress(progress),
                rng,
                keep,
                distributed,
                background=self.checkpoint_group if use_background else None,
            )
            if complete is not None:
                self.pending = (complete, checkpoint, progress.steps)
                if self.reporter:
                    print(
                        f"Writing sharded checkpoint in background at {checkpoint}",
                        flush=True,
                    )
            elif self.reporter:
                self.reporter.checkpoint(checkpoint, progress.steps, sharded=True)
            elapsed = monotonic() - started
            if complete is None:
                self.previous_write = elapsed
            self.checkpoint_seconds += elapsed
            return

        def save():
            save_checkpoint(
                checkpoint,
                self.decider.backbone,
                self.decider.head,
                self.identity,
                self.snapshot_progress(progress),
                self.session.optimizer,
                self.session.scheduler,
                rng,
                keep,
                tuning=self.config["backbone_tuning"],
            )
            self.reporter.checkpoint(checkpoint, progress.steps, sharded=False)

        distributed.on_primary(save)
        self.checkpoint_seconds += monotonic() - started

    def step_finished(self, progress, finished, epoch, loss, learning_rates, grad_norm):
        if self.reporter:
            self.reporter.step(progress, epoch, loss, learning_rates, grad_norm)
        eval_steps = self.config["eval_steps"]
        due = (
            progress.steps % eval_steps == 0
            if eval_steps
            else progress.batches_seen == 0
        )
        improved = stopped = False
        if self.validation_rows is not None and (finished or due):
            self.validate(progress)
            if progress.selection:
                improved = progress.selection["step"] == progress.steps
                stopped = progress.selection["stopped"]

        if self.stop_file and not finished and not stopped:
            self.paused = self.session.distributed.broadcast(
                [Path(self.stop_file).exists()]
            )
        if stopped or self.paused:
            if self.reporter:
                reason = "early_stopping" if stopped else "pause_requested"
                self.reporter.clear()
                self.reporter.record(
                    reason, progress.steps, selection=progress.selection
                )
                print(f"  Stopping      {reason}  |  step {progress.steps}", flush=True)
            return True
        save_steps = self.config["save_steps"]
        scheduled = (
            self.config["save_total_limit"]
            and save_steps
            and progress.steps % save_steps == 0
        )
        if not finished and (improved or scheduled):
            self.checkpoint(progress)
        return False
