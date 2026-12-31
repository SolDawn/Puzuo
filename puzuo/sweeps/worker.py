"""Run one trial in its own process so GPU allocations die with the worker."""

from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

from ..cli import main
from ..runs.inspect import discover_runs, inspect_run
from ..runs.selection import objective, score
from ..runs.storage import read_json, write_json


def trial(directory, device):
    root = directory.parents[1]
    plan = read_json(root / "sweep.json")
    options = plan["options"]
    status = directory / "trial.json"
    state = read_json(status)
    runs = directory / "runs"
    existing = discover_runs(runs) if runs.exists() else []
    latest = existing[-1] if existing else None
    if not latest or latest["status"] != "Completed":
        args = ["train", str(directory / "model.yaml"), "--device", device]
        if latest and latest["resumable"]:
            args.extend(["--resume", latest["directory"]])
        main(args)
        latest = discover_runs(runs)[-1]
    run = Path(latest["directory"])
    state["run"] = str(run)
    if latest["status"] == "Paused":
        write_json(status, {**state, "status": "paused"})
        return
    state["status"] = "evaluating"
    write_json(status, state)
    report = run / "reports/sweep.json"
    split = options.get("split", "validation")
    if not report.exists():
        args = [
            "evaluate",
            str(run),
            "--split",
            split,
            "--device",
            device,
            "--output",
            str(report),
        ]
        if latest["best"]:
            args.append("--best")
        main(args)
    result = json.loads(report.read_text(encoding="utf-8"))
    metrics = result["metrics"]
    target = next(t for t in plan["trials"] if t["id"] == directory.name).get(
        "objective"
    ) or objective(options.get("objective", {}), metrics)
    if result["source_sha256"] != plan["data"][split]:
        raise ValueError("the evaluation split changed after planning")
    write_json(
        status,
        {
            **state,
            "status": "completed",
            "score": score(metrics, target),
            "metrics": metrics,
            "checkpoint": result["checkpoint"],
            "performance": inspect_run(run)["performance"],
        },
    )


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        trial(Path(sys.argv[1]), sys.argv[2])
