"""One sequential queue per device, with durable per-trial progress and recovery."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from tempfile import TemporaryDirectory

from ..core.tasks import CORE_TASKS
from ..runs.selection import objective
from ..runs.storage import read_json, write_json
from .planning import device_names, plan_sweep, recipe_bytes, relocate


def now():
    return datetime.now(timezone.utc).isoformat()


def summary(root):
    root = Path(root).resolve()
    plan = read_json(root / "sweep.json")
    if not plan or str(root) != plan["directory"]:
        raise ValueError(f"{root}: expected a sweep directory")
    options = plan["options"]
    target = (plan["trials"] and plan["trials"][0].get("objective")) or objective(
        options.get("objective", {}), CORE_TASKS
    )
    trials = []
    for item in plan["trials"]:
        state = read_json(
            root / "trials" / item["id"] / "trial.json", {"status": "queued"}
        )
        trials.append({"id": item["id"], "changes": item["changes"], **state})
    ranked = sorted(
        [t for t in trials if t["status"] == "completed"],
        key=lambda t: t["score"],
        reverse=target["mode"] == "max",
    )
    for i, trial in enumerate(ranked, 1):
        trial["rank"] = i
    return {
        "schema_version": 1,
        "name": plan["name"],
        "directory": str(root),
        "source": plan["source"],
        "objective": target,
        "split": options.get("split", "validation"),
        "trials": trials,
        "rejected": plan["rejected"],
        "total": plan["total"],
        "leaderboard": ranked,
        "winner": ranked[0] if ranked else None,
        "best_recipe": str(root / "best/model.yaml")
        if (root / "best/model.yaml").is_file()
        else None,
    }


def list_sweeps(directory):
    directory = Path(directory)
    result = []
    for p in sorted(directory.glob("*/sweep.json")):
        if p.parent.is_symlink():
            continue
        try:
            result.append(summary(p.parent))
        except (ValueError, OSError, KeyError, TypeError) as exc:
            print(f"Skipping {p}: {exc}", file=sys.stderr)
    return result


def publish_plan(root, plan):
    if root.exists():
        saved = read_json(root / "sweep.json")
        if not saved or saved["fingerprint"] != plan["fingerprint"]:
            raise ValueError(
                "experiment or input changed. Choose a new experiment.name"
            )
        for item in plan["trials"]:
            recipe = root / "trials" / item["id"] / "model.yaml"
            if recipe.read_bytes() != recipe_bytes(item["recipe"]):
                raise ValueError(f"{recipe} differs from the plan")
        return
    with TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / "plan"
        for item in plan["trials"]:
            directory = stage / "trials" / item["id"]
            directory.mkdir(parents=True)
            (directory / "model.yaml").write_bytes(recipe_bytes(item["recipe"]))
        write_json(stage / "sweep.json", plan)
        stage.rename(root)


@contextmanager
def exclusive(root):
    """An advisory lock survives neither a crash nor a killed scheduler."""
    root.parent.mkdir(parents=True, exist_ok=True)
    with (root.parent / f".{root.name}.lock").open("a+b") as stream:
        try:
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError(f"{root}: sweep already running") from exc
        yield (stream.fileno(),) if os.name != "nt" else ()


def run_trial(directory, device, retries, stop, notify, lock_fds):
    status = directory / "trial.json"
    previous = read_json(status, {})
    if previous.get("status") == "completed":
        notify(directory.name, "skipped", device)
        return
    log = directory / "worker.log"
    for attempt in range(retries + 1):
        if stop.exists():
            return
        state = {
            "status": "training",
            "device": device,
            "attempt": previous.get("attempt", 0) + attempt + 1,
            "started_at": now(),
        }
        write_json(status, state)
        notify(directory.name, "training", device)
        with log.open("ab") as output:
            process = subprocess.Popen(
                [sys.executable, "-m", "puzuo.sweeps.worker", str(directory), device],
                env={**os.environ, "PUZUO_STOP_FILE": str(stop)},
                stdout=output,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                pass_fds=lock_fds,
            )
            code = process.wait()
        state = read_json(status)
        state["finished_at"] = now()
        if code or state["status"] not in ("paused", "completed"):
            with log.open("rb") as source:
                source.seek(max(0, log.stat().st_size - 1200))
                message = source.read().decode("utf-8", "replace").strip()
            state.update(status="failed", error=message or f"worker exited with {code}")
        write_json(status, state)
        notify(directory.name, state["status"], device)
        if state["status"] != "failed":
            break


def schedule(plan, devices, retries, notify, lock_fds):
    root = Path(plan["directory"])
    stop = Path(os.getenv("PUZUO_STOP_FILE", str(root / ".pause")))
    if "PUZUO_STOP_FILE" not in os.environ:
        stop.unlink(missing_ok=True)
    work: Queue[Path] = Queue()
    for item in plan["trials"]:
        work.put(root / "trials" / item["id"])

    def consume(device):
        while not stop.exists():
            try:
                item = work.get_nowait()
            except Empty:
                break
            run_trial(item, device, retries, stop, notify, lock_fds)

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        try:
            for _ in pool.map(consume, devices):
                pass
        except KeyboardInterrupt:
            stop.touch()
            raise


def promote(plan, report):
    root = Path(plan["directory"])
    winner = report["winner"]
    source = root / "trials" / winner["id"]
    raw = next(t["recipe"] for t in plan["trials"] if t["id"] == winner["id"])
    target = root / "best"
    recipe = relocate(raw, source, target)
    recipe.pop("output")
    recipe["name"] = plan["name"] + "-best"
    target.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=target) as tmp:
        path = Path(tmp) / "model.yaml"
        path.write_bytes(recipe_bytes(recipe))
        path.replace(target / "model.yaml")
    write_json(target / "selection.json", winner)


def export_winner(report):
    winner = report["winner"]
    if not winner:
        raise ValueError("no completed trials to export")
    target = Path(report["directory"]) / "best" / ("export-" + winner["id"])
    if not (target / "decision_config.json").is_file():
        subprocess.run(
            [
                sys.executable,
                "-m",
                "puzuo",
                "export",
                winner["checkpoint"],
                "--device",
                winner["device"],
                "--output",
                str(target),
            ],
            stdout=sys.stderr,
            check=True,
        )
    return str(target)


def execute_sweep(
    plan, *, devices=None, retries=None, export_best=False, notify=lambda *_: None
):
    if not plan["trials"]:
        raise ValueError("no compatible trials. Inspect the dry run.")
    root = Path(plan["directory"])
    options = plan["options"]
    if devices is None:
        devices = options.get("devices")
    if not devices:
        import torch

        devices = ["cuda:0" if torch.cuda.is_available() else "cpu"]
    devices = device_names(devices)
    retries = options.get("retries", 0) if retries is None else retries
    if type(retries) is not int or retries < 0:
        raise ValueError("retries must be a nonnegative integer")
    with exclusive(root) as lock_fds:
        publish_plan(root, plan)
        schedule(plan, devices, retries, notify, lock_fds)
        result = summary(root)
        if result["winner"]:
            promote(plan, result)
            result = summary(root)
            if (export_best or options.get("export_best")) and len(
                result["leaderboard"]
            ) == len(result["trials"]):
                result["export"] = export_winner(result)
        return result


def resume_sweep(root, **options):
    root = Path(root).resolve()
    saved = read_json(root / "sweep.json")
    if not saved:
        raise ValueError("pass a sweep directory containing sweep.json")
    plan = plan_sweep(saved["source"])
    if root != Path(plan["directory"]):
        raise ValueError("sweep location changed")
    return execute_sweep(plan, **options)
