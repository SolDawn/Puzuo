"""Rank-zero training events and the backwards-compatible metrics stream."""

from collections import Counter, deque
from datetime import datetime, timezone
import json
from time import monotonic

import torch

from ..cli.terminal import fields, heading, location, metric_table, section
from .terminal import ProgressDisplay, progress_lines, summary_lines, training_lines

METRIC_EVENTS = {"train", "validation", "training_summary"}


class TrainingReporter:
    def __init__(self, terminal, log, metrics, events, *, run_id, interval):
        self.display = ProgressDisplay(terminal)
        self.log = log
        self.metrics = metrics
        self.events = events
        self.run_id = run_id
        self.interval = interval
        self.warning_counts: Counter[str] = Counter()
        self.last_spike_shown: int | None = None
        self.phase = "setup"
        self.current_step = 0
        self.checkpoint_path: str | None = None
        self.losses: deque[float] = deque(maxlen=20)

    def record(self, event, step, **fields):
        row = {
            "schema_version": 1,
            "run_id": self.run_id,
            "event": event,
            "time": datetime.now(timezone.utc).isoformat(),
            "step": step,
            **fields,
        }
        line = json.dumps(row, allow_nan=False, ensure_ascii=False)
        print(line, file=self.events, flush=True)
        if event in METRIC_EVENTS:
            print(line, file=self.metrics, flush=True)

    def begin(self, root, saved, base, device, preparation_seconds):
        self.root = root
        self.data = saved["data"]
        spec = saved["decision"]
        model = {
            "backbone": base.name,
            "model_type": spec["components"]["backbone"]["profile"]["model_type"],
            "attention": spec["attention"],
            "tasks": spec["types"],
            "layout": spec.get("question_layout", "independent"),
            "template": spec["components"]["template"]["type"],
            "readout": spec["readout"],
            "head": spec["components"]["head"]["type"],
        }
        graph = spec["components"]["head"].get("graph", {})
        if graph:
            model["graph"] = graph
        if branches := graph.get("branches"):
            model["head"] = ", ".join(
                f"{kind} → {item['head']['type']}" for kind, item in branches.items()
            )
        self.record(
            "run_started",
            0,
            name=saved["name"],
            version=saved["version"],
            device=str(device),
            model=model,
            resumed_from=saved.get("resumed_from"),
            preparation_seconds=preparation_seconds,
        )
        print(heading("Train", f"{saved['name']} v{saved['version']}"))
        print(fields("Run", location(root)))
        print(
            fields(
                "Data", ", ".join(self.data), f"prepared in {preparation_seconds:.2f}s"
            )
        )
        print(
            fields(
                "Backbone", base.name, model["model_type"], model["attention"], device
            )
        )
        print(fields("Template", model["template"], f"layout {model['layout']}"))
        if "fusion" in graph:
            print(
                fields("Features", f"blocks {graph['layers']}", graph["fusion"]["name"])
            )
        if "projector" in graph:
            print(
                fields("Projector", " → ".join(p["name"] for p in graph["projector"]))
            )
        print(fields("Scoring", f"readout {model['readout']}", f"head {model['head']}"))
        print(fields("Tasks", ", ".join(model["tasks"])), flush=True)

    def start(self, progress, total, device, **settings):
        self.phase = "training"
        self.device = device
        self.total = total
        self.current_step = self.start_step = progress.steps
        self.start_questions = progress.examples_seen
        self.start_tokens = progress.forward_tokens
        self.trends: deque[tuple[float, float]] = deque(maxlen=3)
        self.validation_seconds = 0.0
        settings["total_steps"] = total
        self.record("training_started", self.start_step, **settings)
        print(*training_lines(settings), sep="\n", end="\n\n", flush=True)
        self.start_time = monotonic()
        self.last_draw = self.start_time - 1

    def clear(self):
        self.display.clear()

    def step(self, progress, epoch, loss, learning_rates, grad_norm):
        self.current_step = step = progress.steps
        from ..runs.health import monitor

        for code, message in monitor(self, loss):
            self.record("warning", step, code=code, message=message)
            self.warning_counts[code] += 1
            if code == "loss_spike":
                # Keep every event while limiting repeated notices on the terminal.
                if (
                    self.last_spike_shown is not None
                    and step - self.last_spike_shown < 50
                ):
                    continue
                self.last_spike_shown = step
                message = f"Step {step:,} · loss {loss:.5g} · {message}"
            self.clear()
            print(fields("Warning", message), flush=True)
        self.losses.append(loss)
        first = step == self.start_step + 1
        finished = step == self.total
        save = first or finished or step % self.interval == 0
        now = monotonic()
        draw = self.display.interactive and (
            first or finished or now - self.last_draw >= 0.25
        )
        if not (save or draw):
            return
        elapsed = now - self.start_time
        # FSDP returns a replicated scalar. Logging must never run a collective on rank zero alone.
        norm = grad_norm.to_local() if hasattr(grad_norm, "to_local") else grad_norm
        row = dict(
            step=step,
            epoch=epoch,
            total_steps=self.total,
            loss=loss,
            loss_mean=sum(self.losses) / len(self.losses),
            grad_norm=float(norm),
            learning_rates=learning_rates,
            questions_seen=progress.examples_seen,
            forward_tokens=progress.forward_tokens,
            questions_per_second=(progress.examples_seen - self.start_questions)
            / elapsed
            if elapsed
            else 0.0,
            tokens_per_second=(progress.forward_tokens - self.start_tokens) / elapsed
            if elapsed
            else 0.0,
            elapsed_seconds=elapsed,
            eta_seconds=elapsed * (self.total - step) / (step - self.start_step),
            allocated_bytes=torch.cuda.memory_allocated(self.device)
            if self.device.type == "cuda"
            else None,
        )
        if save:
            self.record("train", **row)
            print(*progress_lines(row, 160), sep="\n", file=self.log, flush=True)
        if draw:
            self.display.draw(row)
            self.last_draw = now

    def check_overfit(self, step, summary):
        values = [r["accuracy"] for r in summary.values() if "accuracy" in r]
        if not values or not self.losses:
            return
        self.trends.append(
            (sum(self.losses) / len(self.losses), sum(values) / len(values))
        )
        if len(self.trends) == 3:
            a, b, c = self.trends
            if a[0] > b[0] > c[0] and a[1] > b[1] > c[1]:
                message = "Training loss fell while validation accuracy fell twice. Compare earlier checkpoints or enable early stopping."
                self.record("warning", step, code="possible_overfit", message=message)
                self.warning_counts["possible_overfit"] += 1
                print(fields("Warning", message), flush=True)

    def validation(self, step, strategy, summary, seconds):
        self.check_overfit(step, summary)
        self.validation_seconds += seconds
        self.record(
            "validation",
            step,
            choice_strategy=strategy,
            metrics=summary,
            duration_seconds=seconds,
            elapsed_seconds=monotonic() - self.start_time,
        )
        print(section(f"Validation  /  step {step}  /  {strategy}  /  {seconds:.2f}s"))
        metric_table(summary)
        self.phase = "training"

    def checkpoint(self, path, step, *, sharded, background=False):
        self.clear()
        self.checkpoint_path = str(path)
        self.record(
            "checkpoint_saved",
            step,
            path=str(path),
            sharded=sharded,
            background=background,
        )
        kind = "sharded checkpoint" if sharded else "checkpoint"
        print(
            fields("Saved", kind, f"step {step}", path.relative_to(self.root)),
            flush=True,
        )

    def summary(self, step, *, status, export, **data):
        row = dict(
            step=step,
            status=status,
            export=export,
            checkpoint=self.checkpoint_path,
            **data,
        )
        if self.warning_counts:
            row["warning_counts"] = dict(self.warning_counts)
        self.record("training_summary", **row)
        print(*summary_lines(row, self.root, self.data), sep="\n", flush=True)

    def failed(self, exc):
        self.clear()
        from ..runs.health import diagnose

        diagnostic = diagnose(exc)
        interrupted = isinstance(exc, KeyboardInterrupt)
        self.record(
            "run_interrupted" if interrupted else "run_failed",
            self.current_step,
            phase=self.phase,
            error_type=type(exc).__name__,
            diagnostic=diagnostic,
            message=str(exc),
            checkpoint=self.checkpoint_path,
        )
        status = "interrupted" if interrupted else "failed"
        print(
            f"Run {status} during {self.phase} at step {self.current_step}", flush=True
        )
        print(f"{type(exc).__name__}: {exc}", file=self.log)
        print(fields("Recovery", diagnostic["hint"]), flush=True)
        if self.checkpoint_path:
            print(fields("Resume", f"puzuo train --resume {self.root}"), flush=True)


def report_training_start(
    reporter,
    progress,
    total_steps,
    parallelism,
    session,
    amp,
    fsdp_mixed_precision,
    reused,
    validation_reused,
    feature_seconds,
    rows,
    validation_rows,
):
    config = session.config
    reporter.start(
        progress,
        total_steps,
        session.distributed.device,
        parallelism=parallelism,
        world_size=session.distributed.world,
        trainable=config["trainable"],
        trainable_parameters=sum(
            getattr(p, "ds_numel", p.numel()) for p in session.trainable
        ),
        backbone_tuning=config["backbone_tuning"],
        optimize_for=config.get("optimize_for", "manual"),
        backend=session.backend,
        bf16_autocast=amp,
        fsdp_mixed_precision=fsdp_mixed_precision,
        shared_prefix_training=config["shared_prefix_training"],
        gradient_checkpointing=bool(
            config["gradient_checkpointing"] and config["backbone_tuning"]
        ),
        recompute_threshold=session.recompute.limit,
        fused_adamw=config["fused_adamw"],
        automatic_batching=session.fallback is not None,
        batch_size=config["batch_size"],
        gradient_accumulation=config["gradient_accumulation"],
        max_batch_tokens=config.get("max_batch_tokens"),
        epochs=config["epochs"],
        lora_rank=config["lora_rank"],
        lora_alpha=config["lora_alpha"],
        lora_variant=config.get("lora_variant", "standard"),
        lora_init=config.get("lora_init", "default"),
        lora_scaling=config.get("lora_scaling", "standard"),
        lora_plus_lr_ratio=config.get("lora_plus_lr_ratio", 1),
        train_views=len(rows),
        validation_views=len(validation_rows) if validation_rows is not None else None,
        feature_cache_hit=reused,
        validation_feature_cache_hit=validation_reused,
        feature_seconds=feature_seconds,
    )
