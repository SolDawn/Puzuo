"""Rank-zero terminal progress and per-version training metrics."""

from datetime import datetime, timezone
import json
from shutil import get_terminal_size
from time import monotonic


def duration(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"


class TrainingReporter:
    def __init__(self, terminal, log, metrics, interval):
        self.terminal = terminal
        self.interactive = terminal.isatty()
        self.log = log
        self.metrics = metrics
        self.interval = interval
        self.visible = False

    def start(self, progress, total):
        self.validation_seconds = 0.0
        self.start_time = monotonic()
        self.last_draw = self.start_time - 1
        self.start_step = progress.steps
        self.start_questions = progress.examples_seen
        self.start_tokens = progress.forward_tokens
        self.total = total
        if self.interactive and self.start_step < total:
            self.terminal.write(
                f"Train {self.start_step / total:4.0%} {self.start_step}/{total}"
            )
            self.terminal.flush()
            self.visible = True

    def record(self, event, step, **fields):
        row = {
            "event": event,
            "time": datetime.now(timezone.utc).isoformat(),
            "step": step,
            **fields,
        }
        print(
            json.dumps(row, allow_nan=False, ensure_ascii=False),
            file=self.metrics,
            flush=True,
        )

    def clear(self):
        if self.visible:
            self.terminal.write("\r\033[K")
            self.terminal.flush()
            self.visible = False

    def step(self, progress, epoch, loss, learning_rates):
        step = progress.steps
        first = step == self.start_step + 1
        finished = step == self.total
        save = first or finished or step % self.interval == 0
        now = monotonic()
        draw = self.interactive and (first or finished or now - self.last_draw >= 0.25)
        if not (save or draw):
            return
        elapsed = now - self.start_time
        rate = (
            (progress.forward_tokens - self.start_tokens) / elapsed if elapsed else 0.0
        )
        eta = elapsed * (self.total - step) / (step - self.start_step)
        loss = float(loss)
        qps = (
            (progress.examples_seen - self.start_questions) / elapsed
            if elapsed
            else 0.0
        )
        rates = " ".join(f"{name}_lr={lr:.3g}" for name, lr in learning_rates.items())
        details = f"loss={loss:.5f} {rates} {qps:.2f} q/s {rate:.0f} tok/s ETA {duration(eta)}"
        if save:
            self.record(
                "train",
                step,
                epoch=epoch,
                total_steps=self.total,
                loss=loss,
                learning_rates=learning_rates,
                questions_seen=progress.examples_seen,
                forward_tokens=progress.forward_tokens,
                questions_per_second=qps,
                tokens_per_second=rate,
                elapsed_seconds=elapsed,
                eta_seconds=eta,
            )
            line = f"train epoch={epoch} step={step}/{self.total} questions={progress.examples_seen} {details}"
            print(line, file=self.log, flush=True)
            if not self.interactive:
                print(line, file=self.terminal, flush=True)
        if draw:
            fraction = step / self.total
            width = get_terminal_size().columns - 1
            prefix = f"Train {fraction:4.0%} {step}/{self.total}"
            cells = min(20, width - len(prefix) - len(details) - 4)
            bar = ""
            if cells >= 4:
                filled = int(cells * fraction)
                bar = " [" + "=" * filled + "-" * (cells - filled) + "]"
            line = f"{prefix}{bar} {details}"
            self.terminal.write("\r\033[K" + line[:width] + ("\n" if finished else ""))
            self.terminal.flush()
            self.visible = not finished
            self.last_draw = now


def report_training_start(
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
):
    print(f"Parallelism: {parallelism}")
    if fsdp_mixed_precision:
        print(
            "FSDP transformer blocks: BF16 parameter gathering, FP32 gradient reduction"
        )
    print(
        f"trainable={config['trainable']} backbone_tuning={config['backbone_tuning']} "
        f"optimize_for={config.get('optimize_for', 'manual')} backend={backend} bf16_autocast={amp} "
        f"shared_prefix={config['shared_prefix_training']} recompute_threshold={session.recompute.limit}"
    )
    if config["backbone_tuning"] == "lora":
        print(
            f"LoRA variant={config.get('lora_variant', 'standard')} init={config.get('lora_init', 'default')} "
            f"scaling={config.get('lora_scaling', 'standard')} B/A lr ratio={config.get('lora_plus_lr_ratio', 1)}"
        )
    if reused is not None:
        print(
            f"Frozen readout features: {'reused' if reused else 'extracted'} (train)  |  {rows.path}"
        )
        if validation_reused is not None:
            print(
                f"Frozen readout features: {'reused' if validation_reused else 'extracted'} (validation)  |  {validation_rows.path}"
            )
        print(f"Feature preparation took {feature_seconds:.2f}s")
    reporter.start(progress, total_steps)
