"""Compare the original checkpoint with weights read from the staged artifact."""

from collections import defaultdict
import json
from time import perf_counter

import torch

from ..core.catalog import using_components
from ..core.tasks import resolve_tasks
from ..data.prepared import read_prepared
from ..runs.snapshot import run_split
from .adapter import load_checkpoint_model
from .deployment import write_json


def apply_average(model, head, checkpoint, kind, definition, base):
    if not kind:
        return
    if kind.startswith("last:"):
        return average_last(model, head, checkpoint, int(kind[5:]), definition, base)
    from ..training.checkpoints import read_checkpoint

    state = read_checkpoint(checkpoint)
    values = (state["progress"].get("averages") or {}).get(kind)
    if not values:
        raise ValueError(
            f"{checkpoint} has no {kind} weights. Enable training.ema_decay or training.swa_start and retain training state."
        )
    params = dict(
        torch.nn.ModuleDict({"backbone": model, "head": head.module}).named_parameters()
    )
    with torch.no_grad():
        for name, value in values.items():
            if (
                name not in params
                or value.shape != params[name].shape
                or not torch.isfinite(value).all()
            ):
                raise ValueError(f"incompatible {kind} parameter: {name}")
            params[name].copy_(value)


def differences(before, after, reports, thresholds):
    from ..evaluate import compare_answers

    comparisons = compare_answers(before, after)
    if not comparisons:
        raise ValueError("verification needs at least one prediction")
    peaks: dict[str, float] = defaultdict(float)
    with before.open() as left, after.open() as right:
        for a, b in zip(left, right, strict=True):
            row, other = json.loads(a), json.loads(b)
            kind = row["type"]
            change = (
                max(
                    abs(p - other["probabilities"][k])
                    for k, p in row["probabilities"].items()
                )
                if "probabilities" in row
                else abs(row["prediction"] - other["prediction"])
            )
            peaks[kind] = max(peaks[kind], change)
    violations = []
    for kind, row in comparisons.items():
        scalar = "mean_absolute_prediction_change" in row
        field = "max_prediction_drift" if scalar else "max_probability_drift"
        row[field] = peaks[kind]
        if peaks[kind] > thresholds.get(field, thresholds["max_probability_drift"]):
            violations.append(f"{kind}.{field}={peaks[kind]:.6g}")
        if not scalar and row["answer_agreement"] < thresholds["min_agreement"]:
            violations.append(f"{kind}.answer_agreement={row['answer_agreement']:.6g}")
        a, b = (report["metrics"][kind] for report in reports)
        for key in ("accuracy", "macro_f1", "micro_f1", "f1"):
            if key in a and key in b:
                drop = a[key] - b[key]
                row[key + "_drop"] = drop
                if "f1" in key and drop > thresholds["max_f1_drop"]:
                    violations.append(f"{kind}.{key}_drop={drop:.6g}")
    return comparisons, violations


def verify_artifact(
    checkpoint,
    base,
    output,
    device,
    definition,
    code,
    temps,
    thresholds,
    average,
    fmt,
):
    target = fmt.name
    from ..evaluate import evaluate_split
    from ..inference import DecisionModel
    from ..core.backbones import local_tokenizer

    split = thresholds["split"]
    header = definition["prepared_header"]
    reports = []
    paths = [output.parent / name for name in ("before.jsonl", "after.jsonl")]
    with using_components(code):
        cached = run_split(
            checkpoint.parent.parent, definition, split, evaluation=True, base=base
        )
    for index, path in enumerate(paths):
        portable = index and fmt.kind == "portable"
        if portable:
            device = torch.device("cpu")
        artifact = (
            DecisionModel(
                output, device=device, attention_backend="sdpa", trust_export_code=True
            )
            if index and not portable
            else None
        )
        with using_components(artifact._component_code if artifact else code):
            score_batch = None
            report_target = target if index else "checkpoint"
            if portable:
                from .portable import scoring

                model = head = None
                tokenizer = local_tokenizer(output)
                score_batch = scoring(
                    fmt.plugin.load_logits(output / target, fmt.options), header
                )
            elif artifact:
                model, head, tokenizer = (
                    artifact.backbone,
                    artifact.scorer,
                    artifact.prompt.tokenizer,
                )
            else:
                model, head, _ = load_checkpoint_model(
                    checkpoint, definition, device, base, attention_backend="sdpa"
                )
                apply_average(model, head, checkpoint, average, definition, base)
                tokenizer = local_tokenizer(base)
            _, rows = read_prepared(cached, expected=header)
            report = {
                "engine": report_target,
                "device": str(device),
                "split": split,
                "source_sha256": definition["data"][split]["sha256"],
                "temperature": temps,
                "choice_strategy": definition["decision"]["deployment"][
                    "choice_strategy"
                ],
            }
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            started = perf_counter()
            evaluate_split(
                report,
                rows,
                model,
                head,
                tokenizer,
                device,
                definition["training"]["eval_batch_size"],
                header,
                resolve_tasks(header["head_rows"]),
                path,
                score_batch=score_batch,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                report["peak_bytes"] = torch.cuda.max_memory_allocated(device)
            report["seconds"] = perf_counter() - started
            report["views_per_second"] = len(rows) / max(report["seconds"], 1e-9)
            reports.append(report)
            del model, head, artifact, rows
    comparison, violations = differences(paths[0], paths[1], reports, thresholds)
    if violations:
        raise ValueError(
            "export verification failed: "
            + ", ".join(violations)
            + f". Limits: {thresholds}. Try higher precision or a different checkpoint."
        )
    folder = output / "reports"
    folder.mkdir(exist_ok=True)
    write_json(
        folder / "verification.json",
        {
            "passed": True,
            "thresholds": thresholds,
            "tasks": comparison,
            "checkpoint": reports[0],
            "export": reports[1],
        },
    )
    write_json(folder / "evaluation.json", reports[1])
    write_json(
        folder / "benchmark.json",
        {
            "evaluation_seconds": reports[1]["seconds"],
            "views_per_second": reports[1]["views_per_second"],
            "peak_bytes": reports[1].get("peak_bytes"),
            "device": reports[1]["device"],
            "weight_bytes": sum(
                p.stat().st_size
                for p in (
                    (output / target) if fmt.kind == "portable" else output
                ).rglob("*")
                if p.is_file()
                and (
                    (
                        fmt.kind == "portable"
                        and p.suffix not in (".json", ".py", ".txt")
                    )
                    or p.suffix in (".safetensors", ".onnx", ".data")
                    or ".onnx." in p.name
                )
            ),
        },
    )


@torch.no_grad()
def average_last(model, head, checkpoint, count, definition, base):
    from ..runs.checkpoints import checkpoint_directories, verify_files

    paths = checkpoint_directories(checkpoint.parent)
    paths = paths[: paths.index(checkpoint) + 1][-count:]
    if len(paths) != count:
        raise ValueError(
            f"last:{count} needs {count} retained checkpoints up to {checkpoint.name}. Increase save_total_limit."
        )
    params = dict(
        torch.nn.ModuleDict({"backbone": model, "head": head.module}).named_parameters()
    )
    averages = {
        k: p.detach().to(device="cpu", dtype=torch.float32, copy=True)
        for k, p in params.items()
    }
    for index, path in enumerate(reversed(paths[:-1]), 2):
        verify_files(path, weights_only=True)
        old, scorer, _ = load_checkpoint_model(
            path,
            definition,
            torch.device("cpu"),
            base,
            attention_backend="sdpa",
            for_export=True,
        )
        tensors = dict(
            torch.nn.ModuleDict(
                {"backbone": old, "head": scorer.module}
            ).named_parameters()
        )
        if tensors.keys() != params.keys():
            raise ValueError(f"incompatible model parameters in {path}")
        for k, t in tensors.items():
            averages[k].lerp_(t.float(), 1 / index)
        del tensors, old, scorer
    for k, p in params.items():
        p.copy_(averages[k])
