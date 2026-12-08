"""Run optimizer steps and keep training position independently of checkpoints and CLI."""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from itertools import islice
import os
from time import monotonic

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from transformers.utils import logging as transformers_logging

from ..core.backbones import runtime_device
from ..core.scoring import decision_logits
from ..core.tasks import CORE_TASKS
from .sampling import training_batches
from .losses import choice_consistency_loss, decision_nll, ordinal_loss


@dataclass(frozen=True)
class DistributedRun:
    device: torch.device
    rank: int
    world: int
    local_rank: int | None

    @classmethod
    @contextmanager
    def start(cls, device):
        world = int(os.environ.get("WORLD_SIZE", "1"))
        rank = int(os.environ.get("RANK", "0")) if world > 1 else 0
        local_rank = int(os.environ["LOCAL_RANK"]) if world > 1 else None
        device = (
            torch.device("cuda", local_rank)
            if local_rank is not None
            else runtime_device(device)
        )
        if world > 1:
            torch.cuda.set_device(device)
            dist.init_process_group("nccl", device_id=device)
        show_bars = transformers_logging.is_progress_bar_enabled()
        transformers_logging.disable_progress_bar()
        try:
            yield cls(device, rank, world, local_rank)
        finally:
            if show_bars:
                transformers_logging.enable_progress_bar()
            if world > 1:
                dist.destroy_process_group()

    def broadcast(self, payload):
        if self.world > 1:
            dist.broadcast_object_list(payload, src=0)
        return payload[0]

    def on_primary(self, action):
        """Synchronize a rank-zero validation or save and propagate its failure."""
        failure = None
        if self.rank == 0:
            try:
                action()
            except Exception as exc:
                if self.world == 1:
                    raise
                failure = str(exc) or type(exc).__name__
        if error := self.broadcast([failure]):
            raise RuntimeError(error)


@dataclass
class TrainingProgress:
    epoch: int = 0
    batches_seen: int = 0
    steps: int = 0
    examples_seen: int = 0
    separate_question_tokens: int = 0
    forward_tokens: int = 0

    @classmethod
    def from_checkpoint(
        cls, progress, batch_counts, epoch_steps, accumulation, total_steps
    ):
        position = cls(**{key: progress[key] for key in cls.__dataclass_fields__})
        epoch, batch, steps = position.epoch, position.batches_seen, position.steps
        if (
            not 0 <= epoch <= len(batch_counts)
            or batch < 0
            or batch % accumulation
            or (batch and (epoch == len(batch_counts) or batch >= batch_counts[epoch]))
            or steps != sum(epoch_steps[:epoch]) + batch // accumulation
            or steps > total_steps
        ):
            raise ValueError(
                "training checkpoint position is incompatible with the configured run length"
            )
        return position


class TrainingDecider(torch.nn.Module):
    def __init__(
        self,
        backbone,
        head,
        device,
        attention,
        bf16_autocast=False,
        *,
        ordinal_weight=0.0,
        consistency_weight=0.0,
        readout,
        tasks,
        task_weights=None,
    ):
        super().__init__()
        self.backbone = backbone
        self.head = head.module
        self.scorer = head
        self.device = device
        self.attention = attention
        self.bf16_autocast = bf16_autocast
        self.ordinal_weight = ordinal_weight
        self.consistency_weight = consistency_weight
        self.readout = readout
        self.tasks = tasks
        self.task_weights = (
            torch.tensor(
                [task_weights.get(kind, 1.0) for kind in CORE_TASKS], device=device
            )
            if task_weights
            else None
        )

    def score(self, batch, packed, features):
        return decision_logits(
            self.backbone,
            self.scorer,
            batch,
            self.device,
            attention=self.attention,
            bf16_autocast=self.bf16_autocast,
            packed=packed,
            readout=self.readout,
            features=features,
        )

    def validation_scores(self, batch, features):
        return decision_logits(
            self.backbone,
            self.scorer,
            batch,
            self.device,
            attention=self.attention,
            readout=self.readout,
            features=features,
        )

    def forward(self, batch):
        logits, options, targets = self.score(batch.main, batch.packed, batch.features)
        losses = decision_nll(logits, options, targets)
        for kind, indices in batch.task_indices.items():
            idx = torch.tensor(indices, device=self.device)
            loss = self.tasks[kind].loss(logits[idx], options[idx], targets[idx])
            losses = losses.index_copy(0, idx, loss)
        task_ids = batch.original_tasks.to(self.device)
        weights = self.task_weights[task_ids] if self.task_weights is not None else None
        total = (losses if weights is None else losses * weights).sum()
        if batch.scores.numel():
            idx = batch.scores.to(self.device)
            penalty = ordinal_loss(logits[idx], options[idx], targets[idx])
            total = (
                total
                + self.ordinal_weight
                * (penalty if weights is None else penalty * weights[idx]).sum()
            )
        if batch.paired is not None:
            paired, _, _ = self.score(
                batch.paired, batch.packed_paired, batch.paired_features
            )
            idx = batch.paired_indices.to(self.device)
            alignment = batch.paired_order.to(self.device)
            penalty = choice_consistency_loss(
                logits[idx], paired, options[idx], alignment
            )
            total = (
                total
                + self.consistency_weight
                * (penalty if weights is None else penalty * weights[idx]).sum()
            )
        task_loss = losses.new_zeros(len(CORE_TASKS)).scatter_add_(
            0, task_ids, losses.detach()
        )
        return total, logits, task_loss


class TrainingSession:
    def __init__(
        self,
        decider,
        optimizer,
        scheduler,
        trainable,
        config,
        distributed,
        *,
        backend=None,
        fallback=None,
    ):
        self.decider = decider
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.trainable = trainable
        self.config = config
        self.distributed = distributed
        self.backend = backend
        self.fallback = fallback
        self.sharded = hasattr(decider, "set_requires_gradient_sync")
        self.recompute = None
        self.batch_seconds = 0.0
        self.optimizer_steps_seconds = 0.0
        self.task_counts = torch.zeros(len(CORE_TASKS), dtype=torch.long)
        self.task_losses = torch.zeros(len(CORE_TASKS), device=distributed.device)

    def task_metrics(self):
        counts = self.task_counts.to(self.task_losses.device)
        losses = self.task_losses
        if self.distributed.world > 1:
            losses = losses.clone()
            dist.all_reduce(counts)
            dist.all_reduce(losses)
        return {
            kind: {"count": count, "loss": total / count}
            for kind, count, total in zip(
                CORE_TASKS, counts.tolist(), losses.tolist(), strict=True
            )
            if count
        }

    def step(self, group, step):
        device, world, rank = (
            self.distributed.device,
            self.distributed.world,
            self.distributed.rank,
        )
        self.optimizer.zero_grad(set_to_none=True)
        count = sum(batch.question_count for batch in group)
        original, actual = map(sum, zip(*(batch.token_counts() for batch in group)))
        shared: list[bool | None] = [None] * len(group)
        if world > 1:
            # FSDP ranks must recompute the same layers. Reduce all microbatch
            # decisions together with the global counts already needed for loss.
            decisions = (
                [self.recompute.should_recompute(batch) for batch in group]
                if self.sharded and self.recompute is not None and self.recompute.layers
                else []
            )
            total = torch.tensor([count, original, actual, *decisions], device=device)
            dist.all_reduce(total)
            count, original, actual, *decisions = total.tolist()
            if decisions:
                shared = [bool(active) for active in decisions]
        step_loss = torch.zeros((), device=device)
        diagnostics = []
        for index, batch in enumerate(group):
            accumulate = world > 1 and index < len(group) - 1
            if self.sharded:
                # Reduce each microbatch to retain sharded gradients during accumulation.
                sync = nullcontext()
            else:
                sync = self.decider.no_sync() if accumulate else nullcontext()
            if self.recompute is not None:
                self.recompute.configure(batch, shared[index])
            with sync:
                total_loss, logits, task_loss = self.decider(batch)
                self.task_losses += task_loss
                self.task_counts.scatter_add_(
                    0, batch.original_tasks, torch.ones_like(batch.original_tasks)
                )
                loss = total_loss * (world / count)
                # Defer checking until the optimizer step, avoiding a host sync per microbatch.
                diagnostics.append((loss.detach(), logits.detach()))
                loss.backward()
                step_loss += loss.detach() / world
        if world > 1:
            dist.all_reduce(step_loss)
        if not torch.isfinite(step_loss):
            for index, ((loss, logits), batch) in enumerate(
                zip(diagnostics, group, strict=True)
            ):
                if not torch.isfinite(loss):
                    print(
                        f"rank={rank} step={step} batch={index} nonfinite loss, "
                        f"lengths={batch.main[2].tolist()} options={batch.main[3].tolist()} "
                        f"finite_logits={bool(torch.isfinite(logits).all())}",
                        flush=True,
                    )
            raise RuntimeError(f"nonfinite training loss at step {step}")
        torch.nn.utils.clip_grad_norm_(
            self.trainable,
            self.config.get("max_grad_norm", 1.0),
            error_if_nonfinite=True,
        )
        self.optimizer.step()
        learning_rates = {
            group["name"]: group["lr"] for group in self.optimizer.param_groups
        }
        if self.scheduler is not None:
            self.scheduler.step()
        return step_loss, learning_rates, count, original, actual

    def fit(self, rows, collate_rows, progress, total_steps, on_step):
        rank, world = self.distributed.rank, self.distributed.world
        seed = self.config["seed"]
        accumulation = self.config["gradient_accumulation"]
        for epoch in range(progress.epoch, self.config["epochs"]):
            if progress.steps >= total_steps:
                break
            started = monotonic()
            sampler = training_batches(
                rows,
                self.config,
                seed + epoch,
                rank,
                world,
                backend=self.backend,
                fallback=self.fallback,
            )
            loader = DataLoader(
                rows,
                batch_sampler=sampler[progress.batches_seen :],
                collate_fn=collate_rows,
                generator=torch.Generator().manual_seed(seed + epoch),
            )
            batches = iter(loader)
            while True:
                group = list(islice(batches, accumulation))
                self.batch_seconds += monotonic() - started
                if not group:
                    break
                started = monotonic()
                loss, learning_rates, count, original, actual = self.step(
                    group, progress.steps + 1
                )
                self.optimizer_steps_seconds += monotonic() - started
                progress.steps += 1
                progress.examples_seen += count
                progress.separate_question_tokens += original
                progress.forward_tokens += actual
                progress.batches_seen += len(group)
                epoch_finished = progress.batches_seen == len(sampler)
                if epoch_finished:
                    progress.epoch += 1
                    progress.batches_seen = 0
                finished = progress.steps >= total_steps
                on_step(progress, finished, epoch + 1, loss, learning_rates)
                if finished:
                    break
                started = monotonic()
