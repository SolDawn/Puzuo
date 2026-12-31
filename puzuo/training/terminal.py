"""Human-readable training output. Only the live display uses cursor controls."""

import os
import shlex
from shutil import get_terminal_size

from ..recipe.formatting import scientific_rate
from ..cli.terminal import fields, location, memory, quantity, section, styled


def duration(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"


def progress_lines(row, width, *, unicode_bar=False):
    """Fit whole fields, retaining step, loss and ETA first on narrow screens."""
    step, total = row["step"], row["total_steps"]
    percent = 100 * step // total
    prefix = f"Train {percent:3}% {step}/{total}"
    eta = f"ETA {duration(row['eta_seconds'])}"
    epoch = f"Epoch {row['epoch']}"
    top = prefix
    if len(top) + len(eta) + 2 <= width:
        if len(top) + len(eta) + len(epoch) + 4 <= width:
            top += f"  {epoch}"
        cells = min(28, width - len(top) - len(eta) - 6)
        if cells >= 6:
            filled = cells * step // total
            if unicode_bar:
                top += "  " + "━" * filled + "─" * (cells - filled)
            else:
                top += "  [" + "=" * filled + "-" * (cells - filled) + "]"
        top += f"  {eta}"

    details = [
        f"avg {row['loss_mean']:.4f}",
        f"{row['questions_per_second']:.2f} q/s",
        f"{row['tokens_per_second']:,.0f} tok/s",
    ]
    if row["allocated_bytes"] is not None:
        details.append(memory(row["allocated_bytes"]))
    details.extend(
        f"{k}_lr={scientific_rate(v, precision=3)}"
        for k, v in row["learning_rates"].items()
    )
    details.append(f"grad {row['grad_norm']:.3g}")
    bottom = f"Loss {row['loss']:.5f}"
    for item in details:
        if len(bottom) + len(item) + 2 <= width:
            bottom += f"  {item}"
    return top[:width], bottom[:width]


class ProgressDisplay:
    def __init__(self, stream):
        self.stream = stream
        self.interactive = stream.isatty() and os.getenv("TERM") != "dumb"
        self.visible = False

    def clear(self):
        if self.visible:
            self.stream.write("\r\033[K\033[A\r\033[K")
            self.stream.flush()
            self.visible = False

    def draw(self, row):
        self.clear()
        # stdout may be captured by a shell while stderr is still a terminal.
        try:
            columns = os.get_terminal_size(self.stream.fileno()).columns
        except (AttributeError, OSError, ValueError):
            columns = 0
        width = columns or get_terminal_size().columns
        top, bottom = progress_lines(
            row,
            max(1, width - 1),
            unicode_bar=getattr(self.stream, "encoding", None) == "utf-8",
        )
        self.visible = row["step"] < row["total_steps"]
        self.stream.write(
            styled(top, "1;36", self.stream)
            + "\n"
            + bottom
            + ("" if self.visible else "\n")
        )
        self.stream.flush()


def training_lines(settings):
    s = settings
    yield section("Training plan")
    tuning = s["backbone_tuning"] or "frozen"
    yield fields(
        "Trainable",
        f"{s['trainable_parameters']:,} parameters",
        f"target {s['trainable']}",
        f"backbone {tuning}",
    )
    if s["backbone_tuning"] == "lora":
        yield fields(
            "LoRA",
            f"rank {s['lora_rank']}",
            f"alpha {s['lora_alpha']}",
            s["lora_variant"] if s["lora_variant"] != "standard" else None,
            s["lora_init"] if s["lora_init"] != "default" else None,
            s["lora_scaling"] if s["lora_scaling"] != "standard" else None,
            f"B/A lr ratio {s['lora_plus_lr_ratio']}"
            if s["lora_plus_lr_ratio"] != 1
            else None,
        )
    yield fields(
        "Execution",
        f"{s['parallelism'].upper()} x {s['world_size']}"
        if s["world_size"] > 1
        else "single process",
        s["backend"],
        s["optimize_for"],
    )
    yield fields(
        "Schedule",
        quantity(s["epochs"], "epoch"),
        quantity(s["total_steps"], "step"),
        f"{s['batch_size']} per rank",
        f"accumulate {s['gradient_accumulation']}",
    )
    if s["automatic_batching"]:
        yield fields(
            "Auto batch", f"up to {s['max_batch_tokens']:,} tokens per microbatch"
        )
    validation = (
        f"{s['validation_views']:,} validation"
        if s["validation_views"] is not None
        else "validation off"
    )
    yield fields("Views", f"{s['train_views']:,} train", validation)
    options = {
        "BF16 autocast": s["bf16_autocast"],
        "shared prefix": s["shared_prefix_training"],
        "recompute": s["gradient_checkpointing"],
        "fused AdamW": s["fused_adamw"],
    }
    yield fields("Enabled", ", ".join(k for k, v in options.items() if v) or "none")
    if s["fsdp_mixed_precision"]:
        yield fields("FSDP", "BF16 parameter gathering, FP32 gradient reduction")
    if s["feature_seconds"] is not None:
        for split, key in [
            ("train", "feature_cache_hit"),
            ("validation", "validation_feature_cache_hit"),
        ]:
            if s[key] is not None:
                action = "reused" if s[key] else "extracted"
                yield f"  Frozen readout features: {action} ({split})"
        yield fields("Features", f"{s['feature_seconds']:.2f}s")


def summary_lines(row, root, data):
    yield section(
        {"completed": "Training complete", "paused": "Training paused"}.get(
            row["status"], "Training stopped during export"
        )
    )
    yield fields(
        "Total",
        duration(row["total_seconds"])
        if row["total_seconds"] >= 1
        else f"{row['total_seconds']:.2f}s",
        f"step {row['step']:,}",
        quantity(row["run_questions"], "view"),
    )
    yield fields(
        "Throughput", f"{row['questions_per_second']:.2f} q/s", "training only"
    )
    yield fields(
        "Time",
        f"train {row['training_seconds']:.2f}s",
        f"validate {row['validation_seconds']:.2f}s",
        f"save {row['checkpoint_seconds']:.2f}s",
    )
    for kind, item in row["by_task"].items():
        yield fields(
            kind, f"mean loss {item['loss']:.5f}", quantity(item["count"], "view")
        )
    batches = row["local_batches"]
    if batches:
        packed = row["shared_prefix_batches"]
        yield fields(
            "Rank 0",
            f"shared prefix {packed:,}/{batches:,} ({packed / batches:.1%})",
            f"recomputed {row['recomputed_batches']:,}",
        )
    if peaks := row["peak_allocated_bytes_by_rank"]:
        yield fields("Peak GPU", memory(max(peaks)), "max across ranks")
    if warnings := row.get("warning_counts"):
        yield fields(
            "Warnings",
            ", ".join(f"{code} × {count}" for code, count in warnings.items()),
            "logs/events.jsonl",
        )
    yield fields("Checkpoint", location(row["checkpoint"]))
    selected = ""
    if best := row.get("best"):
        selected = " --best"
        yield fields(
            "Best",
            f"{best['metric']} {best['value']:.5f}",
            f"step {best['step']}",
            "early stop" if best["stopped"] else None,
        )
    if row["export"]:
        yield fields("Export", location(row["export"]))
    if row["status"] == "completed":
        path = shlex.quote(location(root))
        split = next((name for name in ("validation", "test") if name in data), None)
        if split:
            yield fields("Evaluate", f"puzuo evaluate {path}{selected} --split {split}")
        if not row["export"]:
            yield fields("Export", f"puzuo export {path}{selected}")
