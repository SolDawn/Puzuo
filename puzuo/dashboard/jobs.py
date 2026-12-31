"""Dashboard jobs run as isolated CLI processes with a fixed argument vocabulary."""

from datetime import datetime, timezone
import json
import os
import re
import subprocess
import socket
import signal
from ..runs.health import alive, process_start
import sys
from threading import Lock, Thread
from uuid import uuid4
from pathlib import Path

from ..recipe.configuration import DATA_SPLITS, definition
from ..runs.checkpoints import CHECKPOINT_NAME
from ..runs.storage import read_json, write_json
from .workspace import tail


def now():
    return datetime.now(timezone.utc).isoformat()


def worker_alive(info, key):
    if info.get("id") != key or not info.get("start") or not alive(info):
        return False
    try:
        environment = (Path("/proc") / str(info["pid"]) / "environ").read_bytes()
    except OSError:
        return False
    return b"PUZUO_JOB_ID=" + key.encode() in environment.split(b"\0")


def step_options(payload):
    for field in ("max_steps", "save_steps", "eval_steps"):
        if payload.get(field) is not None:
            value = payload[field]
            if type(value) is not int or value <= 0:
                raise ValueError(f"{field} must be a positive number")
            yield "--" + field.replace("_", "-")
            yield str(value)


def checkpoint(workspace, payload):
    run = workspace.run(payload["path"])
    selected = payload.get("checkpoint", "latest")
    if selected == "latest":
        return [str(run)]
    if selected == "best":
        return [str(run), "--best"]
    if not CHECKPOINT_NAME.fullmatch(selected):
        raise ValueError("invalid checkpoint name")
    path = workspace.path(run / "checkpoints" / selected)
    if path.parent.parent != run:
        raise ValueError("checkpoint does not belong to run")
    return [str(path)]


class Jobs:
    def __init__(self, workspace):
        self.workspace = workspace
        self.root = workspace.path(".puzuo/jobs", under=".puzuo/jobs")
        self.active = {}
        self.lock = Lock()

    def list(self):
        jobs = []
        for file in self.root.glob("*/job.json"):
            if not file.is_symlink() and not file.parent.is_symlink():
                status = read_json(file)
                if (
                    status["status"] in ("running", "stopping")
                    and status["id"] not in self.active
                ):
                    self.reattach(status)
                jobs.append(status)
        return sorted(jobs, key=lambda j: j["started_at"], reverse=True)

    def directory(self, key):
        if not re.fullmatch("[a-f0-9]{32}", key):
            raise ValueError("unknown job")
        return self.workspace.path(self.root / key, under=".puzuo/jobs")

    def details(self, key):
        directory = self.directory(key)
        info = read_json(directory / "job.json")
        if not info:
            raise ValueError("unknown job")
        if info["status"] in ("running", "stopping") and key not in self.active:
            self.reattach(info)
        info["log"] = tail(directory / "stderr")
        if (directory / "stdout").is_file() and info["status"] not in (
            "running",
            "stopping",
        ):
            data = (directory / "stdout").read_text(encoding="utf-8")
            try:
                info["result"] = json.loads(data)
            except ValueError:
                info["result"] = data.strip()
        return info

    def infer(self, payload, directory):
        models = payload.get("models", [])
        requests = payload.get("requests", [])
        if (
            not isinstance(models, list)
            or not models
            or not isinstance(requests, list)
            or not requests
        ):
            raise ValueError("select exports and add at least one JSON request")
        locations = []
        for name in models:
            path = self.deployment(name)
            if not (path / "decision_config.json").is_file():
                raise ValueError("select an exported model")
            locations.append(str(path))
        write_json(
            directory / "input.json", {"models": locations, "requests": requests}
        )
        return ["puzuo.dashboard.predict", str(directory / "input.json")]

    def deployment(self, name):
        path = self.workspace.path(name)
        if (
            path.relative_to(self.workspace.root).parts[0] not in ("outputs", "models")
            or not (path / "decision_config.json").is_file()
        ):
            raise ValueError("select an exported model")
        return path

    def operation(self, payload, directory):
        action = payload["action"]
        workspace = self.workspace
        if action == "infer":
            return self.infer(payload, directory)
        value = payload["path"]
        if action in ("serve", "train", "check", "plan", "analyze", "profile", "tune"):
            return self.model_operation(action, value, payload)
        if action == "resume":
            return [
                "puzuo",
                "train",
                "--resume",
                *checkpoint(workspace, payload),
                *step_options(payload),
            ]
        if action == "evaluate":
            split = payload.get("split", "validation")
            if split not in DATA_SPLITS:
                raise ValueError("unknown split")
            target = workspace.path(
                workspace.run(value) / "reports" / (directory.name + ".json")
            )
            return [
                "puzuo",
                "evaluate",
                *checkpoint(workspace, payload),
                "--split",
                split,
                "--json",
                "--output",
                str(target),
                "--predictions",
                str(target.with_suffix(".jsonl")),
                "--html",
                str(target.with_suffix(".html")),
            ]
        if action == "export":
            return export_args(workspace, payload, directory, value)
        if action in ("sweep", "preview"):
            path = workspace.path(value, under="experiments")
            workspace.experiment(path, definition(path))
            return ["puzuo", "sweep", str(path), "--json"] + (
                ["--dry-run"] if action == "preview" else []
            )
        if action in ("export-winner", "resume-sweep"):
            root = workspace.path(value, under="outputs/sweeps")
            data = read_json(root / "sweep.json")
            if not data or str(root) != data["directory"]:
                raise ValueError("select a recorded sweep")
            if action == "resume-sweep":
                path = workspace.path(data["source"], under="experiments")
                workspace.experiment(path, definition(path))
            cmd = "export" if action == "export-winner" else "resume"
            return ["puzuo", "sweep", cmd, str(root), "--json"]
        raise ValueError(f"unknown job action {action!r}")

    def reattach(self, info):
        directory = self.directory(info["id"])
        result = read_json(directory / "exit.json")
        if result:
            code = result["code"]
            info.update(
                returncode=code,
                finished_at=result["finished_at"],
                status="failed" if code else "completed",
            )
            if not code and (directory / "pause").exists():
                info["status"] = "paused"
        elif worker_alive(info, directory.name):
            info["reattached"] = True
        else:
            info["status"] = "detached"

    def start(self, payload):
        key = uuid4().hex
        directory = self.directory(key)
        command = self.operation(payload, directory)
        if payload.get("gpus") is not None:
            from ..recipe.distributed import gpu_indices

            if payload["action"] not in ("train", "resume") or payload.get("device"):
                raise ValueError(
                    "multi-GPU selection is only available for training without --device"
                )
            selected = gpu_indices(payload["gpus"])
            command.extend(
                [
                    "--gpus",
                    "auto" if selected == "auto" else ",".join(map(str, selected)),
                ]
            )
        if payload.get("device") and payload["action"] not in (
            "sweep",
            "preview",
            "resume-sweep",
            "export-winner",
        ):
            device = payload["device"]
            if not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", device):
                raise ValueError("expected cpu, cuda or cuda:N")
            command.extend(["--device", device])
        directory.mkdir(exist_ok=True, parents=True)
        env = {
            **os.environ,
            "PUZUO_STOP_FILE": str(directory / "pause"),
            "PUZUO_JOB_ID": key,
            "PYTHONUNBUFFERED": "1",
        }
        for k in (
            "PUZUO_DASHBOARD_TOKEN",
            "PUZUO_DASHBOARD_VIEW_TOKEN",
            "PUZUO_SERVE_TOKEN",
        ):
            env.pop(k, None)
        with (
            (directory / "stdout").open("wb") as out,
            (directory / "stderr").open("wb") as err,
        ):
            process = subprocess.Popen(
                [sys.executable, "-m", "puzuo.dashboard.worker", *command],
                cwd=self.workspace.root,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                start_new_session=True,
            )
        info = {
            "id": key,
            "action": payload["action"],
            "target": payload.get("path", ", ".join(payload.get("models", []))),
            "started_at": now(),
            "status": "running",
            "pid": process.pid,
            "port": int(payload.get("port", 8090))
            if payload["action"] == "serve"
            else None,
            "host": socket.gethostname(),
            "start": process_start(process.pid),
        }
        with self.lock:
            self.active[key] = process
            write_json(directory / "job.json", info)
        Thread(target=self.wait, args=(key, process), daemon=True).start()
        return info

    def wait(self, key, process):
        code = process.wait()
        with self.lock:
            directory = self.directory(key)
            info = read_json(directory / "job.json")
            status = "completed" if code == 0 else "failed"
            if info["status"] == "stopping":
                if code:
                    status = "cancelled" if code < 0 else "failed"
                elif info["action"] in ("train", "resume"):
                    run = tail(directory / "stdout").strip()
                    if run and "run_paused" in tail(
                        self.workspace.path(run) / "logs/events.jsonl"
                    ):
                        status = "paused"
                elif info["action"] in ("sweep", "resume-sweep"):
                    result = read_json(directory / "stdout", {})
                    if any(
                        t["status"] in ("paused", "queued")
                        for t in result.get("trials", [])
                    ):
                        status = "paused"
            write_json(
                directory / "job.json",
                {**info, "finished_at": now(), "returncode": code, "status": status},
            )
            self.active.pop(key, None)
            self.workspace.updated = 0

    def stop(self, key):
        with self.lock:
            directory = self.directory(key)
            process = self.active.get(key)
            info = read_json(directory / "job.json")
            if not process:
                if (
                    not info
                    or not worker_alive(info, key)
                    or info.get("status") != "running"
                ):
                    raise ValueError("job is no longer active in this server")
            elif process.poll() is not None:
                raise ValueError("job is no longer active in this server")
            if info["action"] in ("train", "resume", "sweep", "resume-sweep"):
                (directory / "pause").touch()
            elif process:
                process.terminate()
            else:
                os.kill(info["pid"], signal.SIGTERM)
            info["status"] = "stopping"
            write_json(directory / "job.json", info)
            return info

    def model_operation(self, action, value, payload):
        workspace = self.workspace
        if action == "serve":
            port = int(payload.get("port", 8090))
            if not 1024 <= port <= 65535:
                raise ValueError("choose a port from 1024 to 65535")
            return ["puzuo", "serve", str(self.deployment(value)), "--port", str(port)]
        recipe = workspace.path(value)
        workspace.document(recipe)
        raw = definition(recipe)
        workspace.validate_paths(recipe, raw)
        if "extends" in raw:
            from ..recipe.pipeline import read_recipe

            raw = read_recipe(recipe)
        if action == "train" and raw.get("training", {}).get("save_total_limit") == 0:
            raise ValueError(
                "dashboard training requires training.save_total_limit >= 1 for pause and resume"
            )
        if action != "train":
            return ["puzuo", action, str(recipe), "--json"]
        return ["puzuo", "train", str(recipe), *step_options(payload)]


def export_args(workspace, payload, directory, value):
    args = ["puzuo", "export", *checkpoint(workspace, payload)]
    from ..artifacts.formats import export_directory
    from ..runs.snapshot import read_definition
    from ..core.registry import parameters

    run = workspace.run(value)
    target = payload.get("format") or None
    name = export_directory(target, payload.get("quantization"))
    overrides = payload.get("format_options")
    if target or overrides:
        saved = read_definition(run)
        chosen = target or saved["training"].get("export_target", "merged")
        row = next((r for r in workspace.exporters(saved) if r["name"] == chosen), None)
        if not row or row["reason"]:
            raise ValueError(row["reason"] if row else "unknown export format")
        if overrides is not None and not isinstance(overrides, dict):
            raise ValueError("format_options expects a mapping")
        parameters(
            row["parameters"], {**row["options"], **(overrides or {})}, "export.format"
        )
        if target:
            args.extend(["--format", target])
        if overrides:
            args.extend(["--format-options", json.dumps(overrides, allow_nan=False)])
    if precision := payload.get("precision"):
        if precision not in ("fp32", "fp16", "int8", "int4", "awq", "gptq"):
            raise ValueError("unknown ONNX precision")
        args.extend(["--precision", precision])
    for option in ("verify", "bundle"):
        value_override = payload.get(option)
        if value_override is not None:
            if type(value_override) is not bool:
                raise ValueError(f"{option} must be boolean")
            args.append(f"--{option}" if value_override else f"--no-{option}")
    if average := payload.get("average"):
        from ..recipe.controls import average_kind

        average_kind(average)
        args.extend(["--average", average])
    if quantizer := payload.get("quantization"):
        args.extend(["--quantization", quantizer])
    if (run / name).exists():
        args.extend(["--output", str(run / (name + "-" + directory.name[:8]))])
    elif target and target != "merged":
        args.extend(["--output", str(run / name)])
    return args
