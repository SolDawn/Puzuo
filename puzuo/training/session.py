"""Run optimizer steps and keep training position independently of checkpoints and CLI."""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from itertools import islice
import math
import os
from time import monotonic

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from ..cli.terminal import quiet_progress
from ..core.backbones import runtime_device
from ..core.scoring import decision_logits
from ..core.tasks import task_names
from ..core.catalog import plugins
from .sampling import training_batches
from .losses import decision_nll, objectives, weighted_objective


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
        try:
            with quiet_progress():
                yield cls(device, rank, world, local_rank)
        except BaseException:
            if world > 1:
                # A peer may already be waiting in a different collective. A normal
                # NCCL shutdown waits for the stalled work and delays torchrun recovery.
                abort = getattr(dist.distributed_c10d, "_abort_process_group", None)
                if abort:
                    from contextlib import suppress

                    with suppress(RuntimeError, ValueError):
                        abort()
            raise
        else:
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
    selection: dict | None = None
    feedback: dict | None = None
    averages: dict | None = None
    task_state: dict | None = None
    micro_limit: int | None = None

    @classmethod
    def from_checkpoint(
        cls, progress, batch_counts, epoch_steps, accumulation, total_steps
    ):
        position = cls(
            **{
                key: progress[key]
                for key in cls.__dataclass_fields__
                if key not in ("feedback", "averages", "task_state", "micro_limit")
                or key in progress
            }
        )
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
        task_losses=None,
    ):
        super().__init__()
        self.backbone = backbone
        self.head = head.module
        self.scorer = head
        self.device = device
        self.attention = attention
        self.bf16_autocast = bf16_autocast
        from .losses import task_objectives
        from .retrieval import Retrieval

        self.supervisor = None
        self.task_objectives = task_objectives(task_losses)
        self.objectives = objectives(ordinal_weight, consistency_weight)
        self.retrieval = Retrieval(
            getattr(self.head, "token_graph", None), self.objectives
        )
        self.train_embeddings = any(term[2] == "embedding" for term in self.objectives)
        self.readout = readout
        self.tasks = tasks
        self.task_weights = (
            torch.tensor(
                [task_weights.get(kind, 1.0) for kind in task_names()], device=device
            )
            if task_weights
            else None
        )

    def score(self, batch, packed, features, capture=None, towers=None):
        return decision_logits(
            self.backbone,
            self.scorer,
            batch,
            self.device,
            attention=self.attention,
            bf16_autocast=self.bf16_autocast,
            packed=packed,
            capture=capture,
            towers=towers,
            decode=False,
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
        captured: list[torch.Tensor] | None = (
            [] if self.supervisor or self.train_embeddings else None
        )
        retrieval = self.retrieval.batch(batch.main)
        logits, options, targets = self.score(
            batch.main,
            batch.packed,
            batch.features,
            captured,
            towers=retrieval.vectors if retrieval else None,
        )
        # Exclude noncategorical rows from the log-sum-exp mask so an empty
        # positive set cannot introduce an undefined gradient during index_copy.
        accepted = targets.bool()
        if batch.task_indices:
            accepted = accepted.clone()
            accepted[[i for group in batch.task_indices.values() for i in group], 0] = (
                True
            )
        decoder = getattr(self.head, "decoder", None)
        if decoder is not None and hasattr(decoder, "nll"):
            losses = decoder.nll(logits, accepted, batch.main.sequence_lengths)
        else:
            losses = decision_nll(logits, options, accepted)
        for kind, indices in batch.task_indices.items():
            idx = torch.tensor(indices, device=self.device)
            task = self.tasks[kind]
            labels = (
                targets[idx]
                if getattr(task, "output_kind", None) == "scalar"
                else targets[idx].bool()
            )
            loss = task.loss(logits[idx], options[idx], labels)
            losses = losses.index_copy(0, idx, loss)
        task_ids = batch.original_tasks.to(self.device)
        weights = self.task_weights[task_ids] if self.task_weights is not None else None
        if getattr(batch, "weights", None) is not None:
            weights = batch.weights.to(self.device) * (
                weights if weights is not None else 1.0
            )
        embeddings = None
        if self.train_embeddings and captured:
            from ..core.structure import FeatureGraph

            embeddings = captured[0]
            if isinstance(self.head, FeatureGraph):
                embeddings = self.head.features(embeddings, batch.main.kinds)
        total, losses = weighted_objective(
            self.objectives,
            batch,
            self.score,
            losses,
            logits,
            options,
            targets,
            weights,
            self.task_objectives,
            embeddings,
            retrieval=retrieval,
        )
        if getattr(batch, "observe", False):
            batch.observed = losses.detach()
        if self.supervisor and captured:
            total = self.supervisor.mix(
                total, batch, logits, captured[0], options, weights
            )
        task_loss = losses.new_zeros(len(task_names())).scatter_add_(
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
        self.callbacks = list(plugins("callbacks"))
        self.progress = TrainingProgress()
        self.mode = config.get("multi_task", "static")
        self.routes: dict[int, set[str]] = {}
        if self.mode == "pcgrad":
            from ..core.structure import FeatureGraph

            if isinstance(decider.head, FeatureGraph):
                owners = decider.head.parameter_routes()
                self.routes = {
                    i: owners[id(p)] for i, p in enumerate(trainable) if id(p) in owners
                }
        self.reporter = None
        self.after_step = [
            (impl.after_step, params)
            for _, impl, params in plugins("tuners")
            if hasattr(impl, "after_step")
        ]
        self.feedback = next(
            (
                (impl.order_feedback, params)
                for _, impl, params in plugins("samplers")
                if hasattr(impl, "order_feedback")
            ),
            None,
        )
        self.scheduler = scheduler
        self.trainable = trainable
        self.config = config
        self.distributed = distributed
        self.backend = backend
        self.fallback = fallback
        self.zero = config.get("parallelism") == "deepspeed"
        self.sharded = hasattr(decider, "set_requires_gradient_sync")
        self.recompute = None
        self.profile = os.environ.get("PUZUO_PROFILE") == "1"
        self.timings = dict.fromkeys(
            ("forward", "backward", "optimizer", "synchronization"), 0.0
        )
        self.profile_start = 0.0
        self.available_bytes = (
            torch.cuda.mem_get_info(distributed.device)[0]
            + torch.cuda.memory_allocated(distributed.device)
            if distributed.device.type == "cuda"
            else None
        )
        self.batch_seconds = 0.0
        self.optimizer_steps_seconds = 0.0
        self.task_counts = torch.zeros(len(task_names()), dtype=torch.long)
        self.task_losses = torch.zeros(len(task_names()), device=distributed.device)

    def event(self, event, **payload):
        for _, callback, options in self.callbacks:
            if event == "step" or getattr(callback, "lifecycle", False):
                callback.on_event(
                    event, dict(payload, rank=self.distributed.rank), options
                )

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
                task_names(), counts.tolist(), losses.tolist(), strict=True
            )
            if count
        }

    def mark(self, key=None):
        if not self.profile:
            return
        if self.distributed.device.type == "cuda":
            torch.cuda.synchronize(self.distributed.device)
        now = monotonic()
        if key:
            self.timings[key] += now - self.profile_start
        self.profile_start = now

    def step(self, group, step):
        device, world, rank = (
            self.distributed.device,
            self.distributed.world,
            self.distributed.rank,
        )
        self.mark()
        if not self.zero:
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
        self.mark("synchronization")
        step_loss = torch.zeros((), device=device)
        diagnostics = []
        dynamic = self.dynamic_gradients()
        for index, batch in enumerate(group):
            accumulate = world > 1 and index < len(group) - 1
            if self.zero:
                self.decider.set_gradient_accumulation_boundary(not accumulate)
                sync = nullcontext()
            elif self.sharded:
                # Reduce each microbatch to retain sharded gradients during accumulation.
                sync = nullcontext()
            else:
                sync = self.decider.no_sync() if accumulate else nullcontext()
            if self.recompute is not None:
                self.recompute.configure(batch, shared[index])
            with sync:
                if self.mode != "static":
                    batch.dynamic = True
                total_loss, logits, task_loss = self.decider(batch)
                self.task_losses += task_loss
                self.task_counts.scatter_add_(
                    0, batch.original_tasks, torch.ones_like(batch.original_tasks)
                )
                loss = total_loss * (world / count)
                # Defer checking until the optimizer step, avoiding a host sync per microbatch.
                diagnostics.append((loss.detach(), logits.detach()))
                self.mark("forward")
                self.backward(loss, batch, dynamic, world / count, accumulate)
                self.mark("backward")
                step_loss += loss.detach() / world
        if world > 1:
            dist.all_reduce(step_loss)
        loss_value = step_loss.item()
        self.mark("synchronization")
        if not math.isfinite(loss_value):
            for index, ((loss, logits), batch) in enumerate(
                zip(diagnostics, group, strict=True)
            ):
                if not torch.isfinite(loss):
                    print(
                        f"rank={rank} step={step} batch={index} nonfinite loss, "
                        f"lengths={batch.main[2].tolist()} options={batch.main[3].tolist()} "
                        f"origins={getattr(batch, 'origins', ())[:8]} finite_logits={bool(torch.isfinite(logits).all())}",
                        flush=True,
                    )
            raise RuntimeError(f"nonfinite training loss at step {step}")
        if dynamic is not None:
            dynamic.finish()
        learning_rates, grad_norm = self.checked_update(
            step, loss_value, rank, device, group
        )
        return loss_value, learning_rates, count, original, actual, grad_norm

    def dynamic_gradients(self):
        if self.mode == "static":
            return None
        from .optimization import TaskGradients

        if self.progress.task_state is None:
            self.progress.task_state = {}
        return TaskGradients(
            self.trainable, self.mode, self.progress.task_state, self.routes
        )

    def backward(self, loss, batch, dynamic, scale, accumulate):
        if self.zero:
            self.decider.backward(loss, scale_wrt_gas=False)
            if accumulate:
                self.decider.step()
        elif dynamic is not None:
            dynamic.backward(batch, scale)
        else:
            loss.backward()

    def checked_update(self, step, loss_value, rank, device, group):
        try:
            return self.update(step, loss_value, rank, device)
        except RuntimeError as exc:
            if (
                "non-finite" not in str(exc).lower()
                and "nonfinite" not in str(exc).lower()
            ):
                raise
            bad = [
                n
                for n, p in self.decider.named_parameters()
                if p.grad is not None
                and not torch.isfinite(
                    getattr(p.grad, "to_local", lambda: p.grad)()
                ).all()
            ]
            origins = [o for batch in group for o in getattr(batch, "origins", ())]
            raise RuntimeError(
                f"nonfinite gradient step={step} rank={rank} modules={bad[:8]} origins={origins[:8]}"
            ) from exc

    def update(self, step, loss_value, rank, device):
        from .optimization import apply_stages, update_averages

        if self.config.get("parameter_groups"):
            apply_stages(self.optimizer.param_groups, step)
        snapshot = None
        if self.config.get("diagnostics") and self.reporter:
            snapshot = {
                id(p): p.detach().cpu().clone()
                for p in self.trainable
                if p.grad is not None
            }
        limit = self.config.get("max_grad_norm", 1.0)
        if self.zero:
            from .zero import step as zero_step

            grad_norm = zero_step(self.decider, device)
        elif self.sharded and self.config.get("cpu_offload"):
            from .sharding import clip_offloaded_grads

            grad_norm = clip_offloaded_grads(
                self.trainable, limit, self.distributed.device
            )
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.trainable, limit, error_if_nonfinite=True
            )
        if self.callbacks:
            self.event(
                "step",
                loss=loss_value,
                step=step,
                grad_norm=float(
                    grad_norm.to_local()
                    if hasattr(grad_norm, "to_local")
                    else grad_norm
                ),
            )
        if not self.zero:
            self.optimizer.step()
            if snapshot is not None and self.reporter is not None:
                self.reporter.record(
                    "gradient_diagnostics",
                    step,
                    groups=gradient_metrics(self.optimizer.param_groups, snapshot),
                    tasks=self.progress.task_state,
                )
            if "ema_decay" in self.config or "swa_start" in self.config:
                update_averages(
                    getattr(self.decider, "module", self.decider),
                    self.progress,
                    self.config,
                    step,
                )
        for callback, params in self.after_step:
            callback(
                getattr(self.decider, "module", self.decider).backbone, step, params
            )
        self.mark("optimizer")
        learning_rates = {
            group["name"]: group["lr"] for group in self.optimizer.param_groups
        }
        if self.scheduler is not None and not hasattr(
            self.scheduler, "validation_objective"
        ):
            self.scheduler.step()
        return learning_rates, grad_norm

    def order_batches(self, batches, progress):
        from .sampling import check_permutation

        if progress.feedback is None:
            progress.feedback = {"previous": {}, "current": {}}
        assert self.feedback is not None
        order, options = self.feedback
        indices = list(order(batches, progress.feedback["previous"], options))
        check_permutation(indices, batches)
        return [batches[i] for i in indices]

    def observe_batches(self, sampler, progress, group):
        samples = sampler[progress.batches_seen : progress.batches_seen + len(group)]
        values = torch.cat([b.observed for b in group]).cpu().tolist()
        indices = [i for batch in samples for i in batch]
        local = dict(zip(indices, values, strict=True))
        updates = [local] * self.distributed.world
        if self.distributed.world > 1:
            dist.all_gather_object(updates, local)
        for part in updates:
            progress.feedback["current"].update(part)
        if progress.batches_seen + len(group) == len(sampler):
            progress.feedback = {
                "previous": progress.feedback["current"],
                "current": {},
            }

    def fit(self, rows, collate_rows, progress, total_steps, on_step):
        rank, world = self.distributed.rank, self.distributed.world
        seed = self.config["seed"]
        accumulation = self.config["gradient_accumulation"]
        self.progress = progress
        if progress.micro_limit:
            from functools import partial

            if self.feedback:
                raise ValueError(
                    "OOM batch splitting requires a sampler without feedback"
                )
            collate_rows = partial(
                split_collate, collate=collate_rows, limit=progress.micro_limit
            )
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
            from .streaming import StreamBatches

            if isinstance(sampler, StreamBatches):
                batches = sampler.iterate(progress.batches_seen, collate_rows)
            else:
                if self.feedback:
                    sampler = self.order_batches(sampler, progress)
                loader = DataLoader(
                    rows,
                    batch_sampler=sampler[progress.batches_seen :],
                    collate_fn=collate_rows,
                    num_workers=self.config.get("workers", 0),
                    prefetch_factor=self.config.get("prefetch_factor"),
                    generator=torch.Generator().manual_seed(seed + epoch),
                )
                batches = iter(loader)
            while True:
                group = list(islice(batches, accumulation))
                logical_count = len(group)
                if progress.micro_limit:
                    group = [chunk for parts in group for chunk in parts]
                self.batch_seconds += monotonic() - started
                if not group:
                    break
                started = monotonic()
                if self.feedback:
                    for batch in group:
                        batch.observe = True
                loss, learning_rates, count, original, actual, grad_norm = self.step(
                    group, progress.steps + 1
                )
                if self.feedback:
                    self.observe_batches(sampler, progress, group)
                self.optimizer_steps_seconds += monotonic() - started
                progress.steps += 1
                progress.examples_seen += count
                progress.separate_question_tokens += original
                progress.forward_tokens += actual
                progress.batches_seen += logical_count
                epoch_finished = progress.batches_seen == len(sampler)
                if epoch_finished:
                    progress.epoch += 1
                    progress.batches_seen = 0
                finished = progress.steps >= total_steps
                stopped = on_step(
                    progress, finished, epoch + 1, loss, learning_rates, grad_norm
                )
                if finished or stopped:
                    return
                started = monotonic()


def split_collate(rows, *, collate, limit):
    """Keep joint views together, including non-adjacent views of a single input."""
    if "joint_chunk" in rows[0]:
        grouped: dict[tuple, list] = {}
        for row in rows:
            grouped.setdefault((row["origin"]["line"], row["joint_chunk"]), []).append(
                row
            )
        units = list(grouped.values())
    else:
        units = [[row] for row in rows]
    return [
        collate([r for unit in units[i : i + limit] for r in unit])
        for i in range(0, len(units), limit)
    ]


def gradient_metrics(groups, snapshot):
    result = {}
    for group in groups:
        params = [p for p in group["params"] if p.grad is not None]
        if not params:
            continue
        grad = float(torch.stack([p.grad.detach().norm() for p in params]).norm())
        weight = float(torch.stack([p.detach().norm() for p in params]).norm())
        result[group["name"]] = {
            "grad_norm": grad,
            "weight_norm": weight,
            "relative_gradient": grad / max(weight, 1e-12),
            "relative_update": float(
                torch.stack(
                    [
                        (p.detach().cpu() - snapshot[id(p)]).float().norm()
                        for p in params
                    ]
                ).norm()
            )
            / max(weight, 1e-12),
        }
    return result
