"""Run heartbeats, device and storage warnings, and failure recovery hints."""

from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import socket
from threading import Event, Thread
from time import time
from .storage import write_json, read_json


def process_start(pid):
    try:
        return (
            (Path("/proc") / str(pid) / "stat")
            .read_text()
            .rsplit(")", 1)[1]
            .split()[19]
        )
    except (OSError, IndexError):
        return None


def alive(info):
    pid = info.get("pid")
    if not isinstance(pid, int) or pid <= 0 or info.get("host") != socket.gethostname():
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return info.get("start") is None or process_start(pid) == info["start"]


@contextmanager
def heartbeat(root, reporter):
    stop = Event()
    pid = os.getpid()
    identity = {"pid": pid, "host": socket.gethostname(), "start": process_start(pid)}

    def beat():
        while not stop.is_set():
            try:
                write_json(
                    root / ".heartbeat.json",
                    {
                        **identity,
                        "time": time(),
                        "phase": reporter.phase,
                        "step": reporter.current_step,
                    },
                )
            except OSError:
                pass
            stop.wait(10)

    thread = Thread(target=beat, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        (root / ".heartbeat.json").unlink(missing_ok=True)


def run_health(root):
    data = read_json(root / ".heartbeat.json")
    if not data:
        return None
    age = time() - data["time"]
    return {
        **data,
        "age_seconds": max(0, age),
        "alive": alive(data) if data["host"] == socket.gethostname() else age < 45,
    }


def diagnose(exc):
    text = str(exc).lower()
    hints = [
        (
            ("out of memory", "cuda oom"),
            "oom",
            "Reduce training.batch_size and max_batch_tokens, enable gradient_checkpointing or use tuner: frozen.",
        ),
        (
            ("nonfinite", "non-finite", "nan", "infinity"),
            "nonfinite",
            "Check the offending labels, lower the learning rate and try FP32 without mixed precision.",
        ),
        (
            ("disk", "no space", "quota"),
            "storage",
            "Run puzuo runs size outputs and inspect the cache before retrying.",
        ),
        (
            ("nccl", "processgroup", "collective", "rank "),
            "distributed",
            "Inspect the first failing rank. Verify device mapping and reproduce with a single device.",
        ),
        (
            ("checkpoint", "fingerprint", "checksum"),
            "checkpoint",
            "Run puzuo runs verify RUN. Use a verified checkpoint and the recorded base weights.",
        ),
        (
            ("jsonl", "record", "target", "token"),
            "data",
            "Run puzuo data validate MODEL and inspect the reported line with puzuo data preview.",
        ),
    ]
    for terms, code, hint in hints:
        if any(t in text for t in terms):
            return {"code": code, "hint": hint}
    return {
        "code": "runtime",
        "hint": "Inspect logs/train.log and run puzuo doctor before retrying.",
    }


def monitor(reporter, loss):
    import torch
    from statistics import median

    if len(reporter.losses) >= 5 and loss > max(1.0, 5 * median(reporter.losses)):
        yield (
            "loss_spike",
            "Loss exceeds five times the moving median. Inspect the latest batch and learning rate.",
        )
    if reporter.current_step % 10 == 1 and hasattr(reporter, "root"):
        if shutil.disk_usage(reporter.root).free < 2**30:
            yield (
                "disk_low",
                "Less than 1 GiB free. Free space before the next checkpoint.",
            )
        if torch.cuda.is_available():
            size = torch.cuda.memory_allocated()
            previous = getattr(reporter, "last_bytes", size)
            if size > previous + max(2**30, previous * 0.25):
                yield (
                    "gpu_growth",
                    "GPU memory grew by more than 25% and 1 GiB. Check sequence lengths and retained tensors.",
                )
            reporter.last_bytes = size


def retry_settings(config, attempt):
    size = config["batch_size"]
    smaller = max(1, size // 2)
    return [
        f"training.batch_size={smaller}",
        f"training.gradient_accumulation={config['gradient_accumulation'] * ((size + smaller - 1) // smaller)}",
        "training.gradient_checkpointing=true",
    ]
