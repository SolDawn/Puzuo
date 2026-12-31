"""Compare versioned recipes, evaluation conditions, quality and resource use."""

import csv
from datetime import datetime
import hashlib
import html
import io
import json
from pathlib import Path

from ..cli.terminal import fields, heading, section, table
from .inspect import inspect_run, last_event, saved_reports
from .selection import METRICS, score
from .snapshot import read_definition
from .reports import check_destinations, staged_reports


def flatten(mapping, prefix=""):
    for key, value in mapping.items():
        name = prefix + key
        if isinstance(value, dict):
            yield from flatten(value, name + ".")
        else:
            yield name, value


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def evaluation(directory, run, saved, split):
    candidates = []
    for _, report in saved_reports(directory, saved["run_id"]):
        item = report.get("splits", {report.get("split"): report}).get(split)
        if item and item.get("metrics"):
            try:
                stamp = datetime.fromisoformat(report["saved_at"])
                step = int(report["artifact_id"].rsplit("step-", 1)[-1])
            except (KeyError, ValueError, TypeError):
                continue
            if stamp.utcoffset() is not None:
                candidates.append((stamp, step, item))
    if candidates:
        _, step, item = max(candidates, key=lambda x: x[0])
        return {
            "origin": "report",
            "step": step,
            **{
                k: item.get(k)
                for k in (
                    "source_sha256",
                    "choice_strategy",
                    "calibration_sha256",
                    "metrics",
                    "attention_backend",
                    "device",
                )
            },
        }
    last = run["last_validation"]
    if split == "validation" and last:
        return {
            "origin": "training",
            "source_sha256": saved["data"][split]["sha256"],
            "choice_strategy": last["choice_strategy"],
            "calibration_sha256": None,
            "metrics": last["metrics"],
            "step": last["step"],
            "device": run["performance"].get("device"),
            "attention_backend": run["performance"].get("backend"),
        }
    return {"origin": "missing", "metrics": {}}


def summarize(directory, split):
    directory = Path(directory).expanduser().resolve()
    saved = read_definition(directory)
    run = inspect_run(directory)
    spec = saved["decision"]
    result = evaluation(directory, run, saved, split)
    metrics = result.pop("metrics")
    quality = {
        f"{task}.{metric}": value
        for task, row in metrics.items()
        for metric, value in row.items()
        if metric in METRICS
    }
    for metric in METRICS:
        if any(metric in row for row in metrics.values()):
            quality["macro." + metric] = score(metrics, {"metric": metric})
    performance = run["performance"]
    for task, row in (performance.pop("by_task") or {}).items():
        performance[f"train.{task}.loss"] = row.get("loss")
    if run["metrics_file"]:
        step = last_event(Path(run["metrics_file"]), "train") or {}
        for field in (
            "step",
            "loss",
            "loss_mean",
            "grad_norm",
            "questions_seen",
            "tokens_per_second",
        ):
            performance["last." + field] = step.get(field)
        for group, rate in step.get("learning_rates", {}).items():
            performance[f"last.lr.{group}"] = rate
    peaks = performance.pop("peak_allocated_bytes_by_rank") or []
    performance["peak_gpu_bytes"] = max(
        (v for v in peaks if v is not None), default=None
    )
    result["counts"] = {k: row["count"] for k, row in metrics.items()}
    result["evaluation_pair_fraction"] = saved["data_options"].get(
        "evaluation_pair_fraction"
    )
    result["train_sha256"] = saved["data"]["train"]["sha256"]
    configuration = {
        "training": saved["training"],
        "data": saved["data_options"],
        "deployment": spec["deployment"],
        "head": spec["components"]["head"],
        "prompt": spec.get("prompt", {}),
        "weights_sha256": digest(saved["base"]["weights"]),
        "tokenizer_sha256": digest(saved["base"]["tokenizer"]),
        "component_sha256": digest([spec["component_code"], spec["data_components"]]),
        "software": saved["software"],
    }
    return {
        "name": f"{run['name']}/v{run['version']}",
        "directory": str(directory),
        "status": run["status"],
        "tags": run["tags"],
        "note": run["note"],
        "components": run["components"],
        "conditions": result,
        "quality": quality,
        "performance": performance,
        "configuration": dict(flatten(configuration)),
    }


def compare_runs(directories, split="validation"):
    from ..recipe.configuration import DATA_SPLITS

    if split not in (*DATA_SPLITS, "external"):
        raise ValueError("unknown comparison split")
    runs = [summarize(path, split) for path in directories]
    if not runs:
        raise ValueError("provide at least one run")
    if len(set(r["directory"] for r in runs)) != len(runs):
        raise ValueError("select distinct runs")
    warnings = []
    if any(not r["conditions"].get("source_sha256") for r in runs):
        warnings.append(
            f"Missing {split} metrics or dataset fingerprint. Save an evaluation report with puzuo evaluate --output."
        )
    for key in (
        "source_sha256",
        "choice_strategy",
        "calibration_sha256",
        "counts",
        "evaluation_pair_fraction",
    ):
        if any(
            r["conditions"].get(key) != runs[0]["conditions"].get(key) for r in runs
        ):
            warnings.append(f"Evaluation conditions differ: {key}.")
    comparable = not warnings
    different = []
    for key in ("origin", "step", "train_sha256", "attention_backend", "device"):
        if any(
            r["conditions"].get(key) != runs[0]["conditions"].get(key) for r in runs
        ):
            different.append(key)
    if different:
        warnings.append(
            f"Different {', '.join(different)}. Check before attributing differences to components."
        )
    rows = []
    for group in (
        "components",
        "configuration",
        "conditions",
        "quality",
        "performance",
    ):
        keys = dict.fromkeys(key for run in runs for key in run[group])
        for key in keys:
            values = [r[group].get(key) for r in runs]
            if (
                group == "configuration"
                and len(runs) > 1
                and all(v == values[0] for v in values)
            ):
                continue
            delta = []
            if group == "performance" or (group == "quality" and comparable):
                delta = [
                    v - values[0]
                    if isinstance(v, (float, int))
                    and isinstance(values[0], (float, int))
                    else None
                    for v in values
                ]
            rows.append(
                {"group": group, "field": key, "values": values, "delta": delta}
            )
    return {
        "schema_version": 1,
        "split": split,
        "runs": runs,
        "rows": rows,
        "comparable": comparable,
        "warnings": warnings,
    }


def cell(value):
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def report_text(report, format):
    if format == "json":
        return json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if format not in {"csv", "md", "markdown"}:
        raise ValueError("format must be json, csv or markdown")
    names = [r["name"] for r in report["runs"]]
    header = ["Group", "Field", *names, *["Δ " + n for n in names[1:]]]
    data = [
        ["run", key, *[r[key] for r in report["runs"]]]
        for key in ("directory", "status", "tags", "note")
    ]
    data.insert(0, ["run", "split", *[report["split"]] * len(names)])
    data += [["warning", w] for w in report["warnings"]]
    data += [
        [row["group"], row["field"], *row["values"], *row["delta"][1:]]
        for row in report["rows"]
    ]
    data = [r + [""] * (len(header) - len(r)) for r in data]
    if format == "csv":
        out = io.StringIO()
        writer = csv.writer(out)
        for row in [header, *data]:
            writer.writerow(
                [
                    "'" + v
                    if isinstance(v, str)
                    and v.lstrip().startswith(("=", "+", "-", "@"))
                    else v
                    for v in row
                ]
            )
        return out.getvalue()
    lines = ["# Puzuo · " + report["split"], ""]
    for row in [header, ["---"] * len(header), *data]:
        lines.append(
            "| "
            + " | ".join(
                html.escape(cell(v), quote=False)
                .replace("|", "\\|")
                .replace("\n", "<br>")
                for v in row
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def save_report(report, path, format):
    path = Path(path)
    check_destinations([path])
    with staged_reports([path]) as staged:
        staged[path].write_text(report_text(report, format), encoding="utf-8")


def display(report):
    names = [r["name"] for r in report["runs"]]
    print(heading("Compare", report["split"]))
    for warning in report["warnings"]:
        print(fields("Warning", warning))
    for group in (
        "components",
        "configuration",
        "conditions",
        "quality",
        "performance",
    ):
        rows = []
        show_delta = len(names) == 2 and (
            group == "performance" or (group == "quality" and report["comparable"])
        )
        for row in report["rows"]:
            if row["group"] != group:
                continue
            values = [cell(v) for v in row["values"]]
            if group in ("conditions", "configuration"):
                values = [
                    v[:12]
                    if len(v) == 64 and all(c in "0123456789abcdef" for c in v)
                    else v
                    for v in values
                ]
            if show_delta:
                delta = row["delta"][1]
                values.append(f"{delta:+.5g}" if delta is not None else "-")
            rows.append((row["field"], *values))
        if rows:
            print(section(group.title()))
            table(["Field", *names, *(["Δ"] if show_delta else [])], rows)
