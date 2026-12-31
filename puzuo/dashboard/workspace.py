"""Project-scoped views of the same models, metrics and runs used by the CLI."""

from functools import lru_cache
import json
import os
from pathlib import Path
from shutil import which
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic

from .. import __version__
from ..core.catalog import active_component_dir
from ..core.discovery import available_components
from ..core.readouts import resolve_readout, default_types
from ..core.settings import DEFAULT_READOUT
from ..recipe.formatting import recipe_yaml
from ..recipe.configuration import DATA_SPLITS, definition, file_sha256
from ..recipe.discovery import EXTRA_FIELDS, MULTIPLE
from .assembly import assembly_matches, edit_recipe
from ..runs.checkpoints import checkpoint_directories
from ..runs.inspect import inspect_run, last_event
from ..runs.snapshot import read_definition
from ..sweeps.engine import list_sweeps


def tail(path, size=65536):
    if not path.is_file() or path.is_symlink():
        return ""
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - size))
        return stream.read(size).decode("utf-8", "replace")


class History:
    """Incrementally sample independent event streams without losing rare validations."""

    def __init__(self, path, limit):
        self.path, self.limit = path, limit
        self.lock = Lock()
        self.reset()

    def reset(self):
        self.offset = 0
        self.identity = None
        self.groups = {}

    def read(self):
        with self.lock, self.path.open("rb") as source:
            info = os.fstat(source.fileno())
            if (
                self.identity != (info.st_dev, info.st_ino)
                or self.offset > info.st_size
            ):
                self.reset()
            self.identity = (info.st_dev, info.st_ino)
            source.seek(self.offset)
            for line in source:
                if not line.endswith(b"\n"):
                    break
                self.offset += len(line)
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict) or not isinstance(row.get("event"), str):
                    continue
                kind = row["event"]
                n, stride, items, _ = self.groups.get(kind, (0, 1, [], None))
                item = (self.offset, row)
                if n % stride == 0:
                    items.append(item)
                if len(items) >= 2 * self.limit:
                    items = items[::2]
                    stride *= 2
                self.groups[kind] = (n + 1, stride, items, item)
            rows = []
            for _, _, items, last in self.groups.values():
                rows.extend(items)
                if last != items[-1]:
                    rows.append(last)
            return [row for _, row in sorted(rows)]


@lru_cache(maxsize=16)
def history(path, limit):
    return History(path, limit)


def records(path, limit=1200):
    if not path.is_file() or path.is_symlink():
        return []
    return history(path, limit).read()


def recent_events(path):
    items = []
    for line in tail(path, 262144).splitlines()[-200:]:
        try:
            row = json.loads(line)
            if isinstance(row, dict):
                items.append(row)
        except ValueError:
            continue
    return items


def gpu_stats():
    if not which("nvidia-smi"):
        return []
    keys = [
        "index",
        "name",
        "utilization.gpu",
        "memory.used",
        "memory.total",
        "temperature.gpu",
    ]
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=" + ",".join(keys),
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return [
        {k: int(v) if v.isdecimal() else v for k, v in zip(keys, row.split(", "))}
        for row in output.splitlines()
    ]


def devices(gpus):
    visible = os.getenv("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return [f"cuda:{g['index']}" for g in gpus]
    return [
        f"cuda:{i}"
        for i, value in enumerate(visible.split(","))
        if value.strip() and value.strip() != "-1"
    ]


def pipeline_selection(raw):
    selected = {}
    for group, field in EXTRA_FIELDS.items():
        if group == "losses" and "losses" in raw:
            field = "losses"
        value = raw
        for key in field.split("."):
            value = value.get(key) if isinstance(value, dict) else None
        if not value:
            continue
        entries = value if isinstance(value, list) else [value]
        names = [v.get("name") if isinstance(v, dict) else v for v in entries]
        if all(isinstance(name, str) for name in names):
            selected[group] = (
                list(dict.fromkeys(names)) if group in MULTIPLE else names[0]
            )
    return selected


def diagnostic_lines(file, content, issues):
    """Only annotate keys in this draft. Defaults and inherited fields have no local line."""
    if not issues:
        return []
    from ..cli.diagnostics import recipe_values

    _, lines = recipe_values(file, content)
    return [
        {
            **issue,
            "lines": {
                field: lines[field]
                for field in issue.get("fields", ())
                if field in lines
            },
        }
        for issue in issues
    ]


def selected_components(raw, family=None):
    layout = raw.get("question_layout", "joint" if "decoder" in raw else "independent")
    readout = raw.get(
        "readout", "question-anchor" if layout == "joint" else DEFAULT_READOUT
    )
    result = {
        "layout": layout,
        "templates": layout,
        "labels": "standard",
        "heads": "linear",
        "readouts": readout,
    }
    try:
        result["types"] = default_types(resolve_readout(readout))
    except ValueError:
        pass
    if family:
        result["backbones"] = family
    for group, field in (
        ("templates", "template"),
        ("readouts", "readout"),
        ("heads", "head"),
        ("labels", "labels"),
        ("layout", "question_layout"),
        ("types", "types"),
    ):
        value = raw.get(field)
        if isinstance(value, dict):
            value = value.get("name")
        if value:
            result[group] = value
    backbone = raw.get("backbone", {})
    result.update(pipeline_selection(raw))
    if raw.get("tasks"):
        result["types"] = raw["tasks"]
    if backbone.get("adapter"):
        result["backbones"] = backbone["adapter"]
    if backbone.get("attention"):
        result["attention"] = backbone["attention"]
    if raw.get("training", {}).get("shared_prefix_training"):
        result["shared_prefix"] = True
    return result


@lru_cache(maxsize=128)
def run_info(directory, stamp):
    result = inspect_run(directory)
    if result["metrics_file"]:
        result["last_step"] = last_event(Path(result["metrics_file"]), "train")
    return result


def stamp(directory):
    return tuple(
        (p.stat().st_mtime_ns, p.stat().st_size) for p in directory if p.exists()
    )


class Workspace:
    def __init__(self, root):
        self.root = Path(root).expanduser().resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("dashboard root must be a directory")
        self.lock = Lock()
        self.snapshot = None
        self.updated = 0.0

    def path(self, value, *, under=None):
        if not isinstance(value, (str, Path)) or not str(value):
            raise ValueError("a project path is required")
        path = (self.root / value).resolve()
        parent = self.root if under is None else self.root / under
        if not path.is_relative_to(parent):
            raise ValueError(f"choose a path inside {parent.name}")
        return path

    def run(self, value):
        directory = self.path(value)
        if (
            not (directory / "run.yaml").is_file()
            or (directory / "run.yaml").is_symlink()
        ):
            raise ValueError("expected a training run")
        return directory

    def listed(self, folder, pattern):
        base = self.path(folder, under=folder)
        return sorted(
            str(p.relative_to(self.root))
            for p in base.rglob(pattern)
            if p.is_file()
            and p.resolve().is_relative_to(base)
            and not any(n.startswith(".") for n in p.relative_to(base).parts)
        )

    def runs(self):
        results = []
        for key in self.listed("outputs", "run.yaml"):
            directory = self.path(key).parent
            files = [
                directory / f
                for f in (
                    "run.yaml",
                    "annotations.json",
                    ".heartbeat.json",
                    "checkpoints",
                    "logs/events.jsonl",
                    "logs/metrics.jsonl",
                    "checkpoints/best.json",
                    "reports",
                    ".evaluation-reports",
                    "export",
                    "export-int8",
                )
            ]
            try:
                row = run_info(directory, stamp(files))
                if row["status"] in ("Running", "Unfinished"):
                    row = run_info(directory, (*stamp(files), int(monotonic() // 10)))
                results.append(row)
            except (KeyError, ValueError, OSError, TypeError):
                continue
        return sorted(results, key=lambda r: r["created_at"] or "", reverse=True)

    def state(self):
        with self.lock:
            if self.snapshot is None or monotonic() - self.updated > 1.5:
                runs = self.runs()
                gpus = gpu_stats()
                self.snapshot = {
                    "version": __version__,
                    "project": self.root.name,
                    "root": str(self.root),
                    "runs": runs,
                    "recipes": self.listed("recipes", "*.yaml")
                    + self.listed("outputs/sweeps", "best/model.yaml"),
                    "experiments": self.listed("experiments", "*.yaml"),
                    "models": [
                        str(Path(p).parent)
                        for p in self.listed("outputs", "decision_config.json")
                    ],
                    "weights": [
                        str(Path(p).parent)
                        for p in self.listed("weights", "config.json")
                    ],
                    "datasets": [
                        path
                        for suffix in ("jsonl", "csv", "parquet", "json")
                        for path in self.listed("data", "*." + suffix)
                    ],
                    "sweeps": list_sweeps(self.root / "outputs/sweeps"),
                    "gpus": gpus,
                    "devices": devices(gpus),
                }
                self.updated = monotonic()
            return self.snapshot

    def exporters(self, saved):
        from ..artifacts.formats import format_choices

        return format_choices(
            available_components(active_component_dir(self.root), "exporters"), saved
        )

    def details(self, value):
        directory = self.run(value)
        saved = read_definition(directory)
        item = inspect_run(directory)
        history = records(directory / "logs/metrics.jsonl")
        return {
            **item,
            "training": saved["training"],
            "exporters": self.exporters(saved),
            "plan": local_report(directory, "reports/planning.json"),
            "verification": verification_rows(directory),
            "splits": list(saved["data"]),
            "data": saved["data"],
            "checks": [
                p.name for p in checkpoint_directories(directory / "checkpoints")
            ],
            "history": history,
            "log": tail(directory / "logs/train.log"),
            "events": recent_events(directory / "logs/events.jsonl"),
        }

    def catalog(self):
        return list(available_components(active_component_dir(self.root)))

    def document(self, path):
        file = self.path(path)
        if file.suffix not in (".yaml", ".yml") or file.relative_to(self.root).parts[
            0
        ] not in ("recipes", "experiments", "outputs"):
            raise ValueError("expected a recipe or experiment")
        if file.is_relative_to(self.root / "outputs") and file.name != "model.yaml":
            raise ValueError("only generated recipes can be edited")
        from hashlib import sha256

        content = file.read_bytes()
        return {
            "source": content.decode("utf-8"),
            "revision": sha256(content).hexdigest(),
        }

    def validate_model_paths(self, file, raw):
        net = raw.get("network")
        if isinstance(net, dict) and isinstance(net.get("inputs"), list):
            for entry in net["inputs"]:
                if isinstance(entry, dict) and isinstance(entry.get("checkpoint"), str):
                    self.path(file.parent / Path(entry["checkpoint"]).expanduser())
        features = raw.get("features")
        if isinstance(features, dict) and "backbones" in features:
            for value in features["backbones"]:
                self.path(file.parent / Path(value).expanduser())
        if "distillation" in raw:
            from ..recipe.model_directory import reference

            _, settings = reference(raw["distillation"], "distillation")
            for teacher in settings.get("teachers", []):
                if not isinstance(teacher, dict) or not isinstance(
                    teacher.get("path"), str
                ):
                    raise ValueError("teacher must provide an export path")
                self.path(file.parent / Path(teacher["path"]).expanduser())

    def validate_paths(self, file, raw, seen=()):
        if "extends" in raw:
            base = self.path(file.parent / raw["extends"], under="recipes")
            if base in seen or len(seen) >= 32:
                raise ValueError("cyclic recipe inheritance")
            self.validate_paths(base, definition(base), (*seen, base))
        for key, fields in (("backbone", ["path"]), ("data", DATA_SPLITS)):
            section = raw.get(key, {})
            if not isinstance(section, dict):
                raise ValueError(f"{key} must be a mapping")
            for field in fields:
                if section.get(field):
                    from ..data.sources import map_paths

                    def validate(path):
                        if not isinstance(path, str):
                            raise ValueError(f"{key}.{field}: expected a path")
                        return self.path(file.parent / Path(path).expanduser())

                    if key == "data":
                        map_paths(section[field], validate)
                    else:
                        validate(section[field])
        self.validate_model_paths(file, raw)
        if raw.get("output"):
            self.path(file.parent / Path(raw["output"]).expanduser(), under="outputs")

    def media_metadata(self, file, raw):
        net = raw.get("network")
        if not isinstance(net, dict) or not isinstance(net.get("inputs"), list):
            return {}
        result = {}
        for entry in net["inputs"]:
            if not isinstance(entry, dict) or "transform" not in entry:
                continue
            path = entry.get("checkpoint", raw.get("backbone", {}).get("path"))
            if not isinstance(path, str) or not isinstance(entry.get("id"), str):
                continue
            config = self.path(file.parent / Path(path).expanduser() / "config.json")
            if config.is_file():
                result[entry["id"]] = json.loads(config.read_bytes())
        return result

    def draft(self, path, source, changes=None):
        file = self.path(path)
        raw = definition(file, content=source.encode("utf-8"))
        if changes:
            raw = edit_recipe(raw, changes)
            source = recipe_yaml(raw)
        self.validate_paths(file, raw)
        if "extends" in raw:
            from ..recipe.pipeline import read_recipe

            raw = read_recipe(file, content=source.encode("utf-8"))
        family = depth = width = None
        if base := raw.get("backbone", {}).get("path"):
            config = self.path(file.parent / Path(base).expanduser() / "config.json")
            if config.is_file():
                metadata = json.loads(config.read_text(encoding="utf-8"))
                family = metadata.get("model_type")
                text_config = metadata.get("text_config") or metadata
                depth = text_config.get("num_hidden_layers")
                width = text_config.get("hidden_size")
        selected = selected_components(raw, family)
        rows = self.catalog()
        try:
            auxiliary = []
            if "network" in raw and isinstance(raw.get("features"), dict):
                for path in raw["features"].get("backbones", []):
                    config = self.path(
                        file.parent / Path(path).expanduser() / "config.json"
                    )
                    info = (
                        json.loads(config.read_text(encoding="utf-8"))
                        if config.is_file()
                        else {}
                    )
                    auxiliary.append(
                        (info.get("text_config") or info).get("hidden_size")
                    )
            matches = assembly_matches(
                rows,
                selected,
                raw,
                depth,
                width,
                auxiliary,
                media=self.media_metadata(file, raw),
            )
        except ValueError as exc:
            matches = {"ok": False, "conflicts": [str(exc)], "limitations": []}
        if not matches["ok"]:
            issues = matches.get("diagnostics") or [
                {"message": msg} for msg in matches["conflicts"]
            ]
            matches["diagnostics"] = diagnostic_lines(
                file, source.encode("utf-8"), issues
            )
        return {
            "source": source,
            "raw": raw,
            "selected": selected,
            "matches": matches,
            "depth": depth,
            "width": width,
        }

    def save(self, path, source, revision=None):
        file = self.path(path)
        if file.suffix != ".yaml" or file.relative_to(self.root).parts[0] not in (
            "recipes",
            "experiments",
        ):
            raise ValueError("save a .yaml file under recipes/ or experiments/")
        raw = definition(file, content=source.encode("utf-8"))
        if file.is_relative_to(self.root / "experiments"):
            self.experiment(file, raw)
        else:
            self.validate_paths(file, raw)
        with self.lock:
            if (file_sha256(file) if file.exists() else None) != revision:
                raise ValueError(
                    "file already exists or changed. Reload it before saving."
                )
            file.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=file.parent) as temp:
                pending = Path(temp) / "model"
                pending.write_text(source, encoding="utf-8")
                if revision:
                    pending.replace(file)
                else:
                    file.hardlink_to(pending)
            self.updated = 0
            return self.document(file)

    def experiment(self, path, raw):
        from ..sweeps.planning import validate_experiment

        options = raw.get("experiment")
        validate_experiment(options)
        base = self.path(
            path.parent / Path(options["base"]).expanduser(), under="recipes"
        )
        if base.is_dir():
            base = self.path(base / "model.yaml", under="recipes")
        self.validate_paths(base, definition(base))
        for key in options["combinations"]:
            if key in ("backbone", "backbone.path"):
                raise ValueError(
                    "dashboard sweeps must use the base recipe's checkpoint"
                )
        return base


def local_report(directory, name):
    path = directory / name
    try:
        if (
            not path.resolve().is_relative_to(directory.resolve())
            or not path.is_file()
            or path.stat().st_size > 8 * 1024**2
        ):
            return None
        data = json.loads(path.read_text())
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def verification_rows(directory):
    reports = []
    for item in sorted(directory.glob("export*")):
        report = local_report(directory, item.name + "/reports/verification.json")
        if report and isinstance(report.get("tasks"), dict):
            reports.append(
                {
                    "name": item.name,
                    "passed": report.get("passed"),
                    "tasks": report["tasks"],
                }
            )
    return reports
