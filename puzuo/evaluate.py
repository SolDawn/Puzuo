"""Evaluate typed decisions and optionally calibrate per-type temperatures."""

import argparse
from collections import defaultdict
from contextlib import redirect_stdout
from dataclasses import replace
from datetime import datetime, timezone
import json
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from .core.tasks import BINARY_VIEW
from .artifacts.adapter import checkpoint_id, load_checkpoint_model
from .cache import cache_session
from .cli.terminal import (
    fields,
    heading,
    location,
    memory,
    metric_table,
    quiet_progress,
    section,
    table,
)
from .core.backbones import local_tokenizer, runtime_device
from .core.settings import DEFAULT_FORWARD_TOKEN_BUDGET
from .core.catalog import using_components
from .core.heads import head_config
from .core.pointwise import candidate_logit
from .core.readouts import resolve_readout
from .core.scoring import decision_logits
from .core.tasks import CORE_TASKS, resolve_tasks
from .data.prepare import prepare_file, prepared_header
from .data.prepared import read_prepared
from .data.splits import prepare_run_data, split_data_options
from .recipe.assembly import encode_spec
from .recipe.configuration import DATA_DEFAULTS, DATA_SPLITS, file_sha256, lora_options
from .runs.checkpoints import run_checkpoint
from .runs.reports import check_destinations, record_evaluation, staged_reports
from .runs.snapshot import read_definition, run_base, run_components, run_split
from .training.batching import collate, collate_features, paired_row
from .training.losses import choice_consistency_loss, mask_inactive


VALIDATION_GATHER_BYTES = 16 * 1024 * 1024


def gather_validation(part, distributed, group):
    rank, world = distributed.rank, distributed.world
    order, tensors = (part[0], part[1:]) if part is not None else ([], ())
    # Bound the transport buffer by size, even when only NCCL is available.
    row_bytes = 16 + sum(
        tensor[0].numel() * tensor.element_size() for tensor in tensors
    )
    device = "cpu" if dist.get_backend(group) == "gloo" else distributed.device
    bounds = torch.tensor([len(order), row_bytes], dtype=torch.int64, device=device)
    dist.all_reduce(bounds, op=dist.ReduceOp.MAX, group=group)
    rows, width = bounds.tolist()
    chunk_size = max(1, VALIDATION_GATHER_BYTES // (world * width))
    parts: list[tuple] = []
    for start in range(0, rows, chunk_size):
        stop = start + chunk_size
        # Pickling a view would serialize its full backing storage.
        payload = (
            (order[start:stop], *(value[start:stop].clone() for value in tensors))
            if start < len(order)
            else None
        )
        gathered: list[tuple | None] | None = [None] * world if rank == 0 else None
        dist.gather_object(payload, gathered, dst=0, group=group)
        if gathered is not None:
            parts.extend(item for item in gathered if item is not None)
    return parts


@torch.inference_mode()
def collect(
    model,
    head,
    rows,
    tokenizer,
    device,
    batch_size,
    prepared,
    *,
    score_batch=None,
    distributed=None,
    gather_group=None,
):
    all_logits, all_options, all_targets = [], [], []
    units = getattr(rows, "joint_units", None)
    order = sorted(
        range(len(units) if units is not None else len(rows)),
        key=lambda i: rows.metadata[units[i][0] if units is not None else i].length,
    )
    batches: list[list[int]] = []
    batch: list[int] = []
    for index in order:
        length = rows.metadata[units[index][0] if units is not None else index].length
        if batch and (
            len(batch) == batch_size
            or length * (len(batch) + 1) > DEFAULT_FORWARD_TOKEN_BUDGET
        ):
            batches.append(batch)
            batch = []
        batch.append(index)
    if batch:
        batches.append(batch)
    if units is not None:
        batches = [[q for i in batch for q in units[i]] for batch in batches]
    total_batches = len(batches)
    padding_batch = batches[0]
    if distributed is not None:
        rank, world = distributed.rank, distributed.world
        batches = batches[rank::world]
    order = [q for batch in batches for q in batch]
    real_batches = len(batches)
    if (
        distributed is not None
        and score_batch is not None
        and real_batches < (total_batches + world - 1) // world
    ):
        # FSDP forwards collect weights on every rank. Match their call counts,
        # including ranks with no validation rows.
        batches.append(padding_batch)

    def evaluation_batch(items):
        return collate(
            items, tokenizer.pad_token_id, prepared.get("head_rows")
        ), collate_features(items)

    loader = DataLoader(
        rows,
        batch_sampler=batches,
        generator=torch.Generator(),
        collate_fn=evaluation_batch,
    )
    attention = prepared.get("attention", "causal")
    readout = resolve_readout(
        prepared["readout"], options=prepared.get("readout_options")
    )
    for index, (batch, features) in enumerate(loader):
        logits, options, targets = (
            score_batch(batch, features)
            if score_batch
            else decision_logits(
                model,
                head,
                batch,
                device,
                attention=attention,
                readout=readout,
                features=features,
            )
        )
        if index < real_batches:
            all_logits.append(logits.cpu())
            all_options.append(options.cpu())
            all_targets.append(targets.cpu())
    part = (
        (order, torch.cat(all_logits), torch.cat(all_options), torch.cat(all_targets))
        if order
        else None
    )
    if distributed is not None:
        parts = gather_validation(part, distributed, gather_group)
        if rank != 0:
            return None
    else:
        parts = [part]
    orders, logits, options, targets = zip(*parts, strict=True)
    restore = torch.argsort(
        torch.tensor([index for indices in orders for index in indices])
    )
    return (
        torch.cat(logits)[restore],
        torch.cat(options)[restore],
        torch.cat(targets)[restore],
        [row.kind for row in rows.metadata],
    )


class QuestionRows:
    """Keep source indices for listwise prompts and compact metadata for expanded questions."""

    def __init__(self, source):
        self.source = source
        self.entries = []
        self.metadata = []

    def __len__(self):
        return len(self.entries)

    def __getitems__(self, indices):
        return [
            self.source[entry] if isinstance(entry, int) else entry
            for entry in (self.entries[i] for i in indices)
        ]


def collect_questions(
    model,
    head,
    rows,
    tokenizer,
    device,
    batch_size,
    header,
    tasks,
    strategy,
    *,
    score_batch=None,
    distributed=None,
    gather_group=None,
):
    data = collect(
        model,
        head,
        rows,
        tokenizer,
        device,
        batch_size,
        header,
        score_batch=score_batch,
        distributed=distributed,
        gather_group=gather_group,
    )
    if data is None or strategy != "pointwise":
        return data, rows
    logits, counts, targets, _ = data
    questions = QuestionRows(rows)
    scores, accepted, kinds = [], [], []
    groups_by_origin = {}
    for start in range(0, len(rows), 128):
        for i, row in enumerate(
            rows.__getitems__(range(start, min(start + 128, len(rows)))), start
        ):
            origin = row["origin"]
            candidate = origin["candidate_id"]
            if candidate is None:
                questions.entries.append(i)
                questions.metadata.append(rows.metadata[i])
                kinds.append(row["type"])
                scores.append(logits[i, : counts[i]].tolist())
                accepted.append(targets[i, : counts[i]].tolist())
                continue
            group = (origin["line"], origin["question_id"])
            if group not in groups_by_origin:
                groups_by_origin[group] = len(scores)
                kind = row["original_type"]
                questions.entries.append(
                    {
                        "type": kind,
                        "stage": row.get("stage"),
                        "origin": {**origin, "candidate_id": None},
                        "option_keys": [],
                    }
                )
                questions.metadata.append(
                    replace(rows.metadata[i], kind=kind, pair_length=0)
                )
                kinds.append(kind)
                scores.append([])
                accepted.append([])
            index = groups_by_origin[group]
            keys = row["option_keys"]
            probs = (
                tasks[BINARY_VIEW]
                .probabilities(logits[i : i + 1, : len(keys)], counts[i : i + 1])[0]
                .tolist()
            )
            probability = tasks[BINARY_VIEW].decode(keys, [], probs)[BINARY_VIEW]
            scores[index].append(candidate_logit(probability))
            accepted[index].append(bool(targets[i, keys.index("true")]))
            questions.entries[index]["option_keys"].append(candidate)
    counts = torch.tensor([len(values) for values in scores])
    width = max(logits.shape[1], int(counts.max()))
    z = logits.new_zeros((len(scores), width))
    y = targets.new_zeros(z.shape)
    for i, (values, labels) in enumerate(zip(scores, accepted)):
        z[i, : len(values)] = torch.tensor(values)
        y[i, : len(labels)] = torch.tensor(labels)
    return (z, counts, y, kinds), questions


class PairedRows:
    def __init__(self, rows, indices):
        self.rows, self.indices = rows, indices
        self.metadata = [
            replace(rows.metadata[i], length=rows.metadata[i].pair_length)
            for i in indices
        ]

    def __len__(self):
        return len(self.indices)

    def __getitems__(self, indices):
        return [
            paired_row(row)
            for row in self.rows.__getitems__([self.indices[i] for i in indices])
        ]

    def alignment(self, width):
        result = torch.zeros((len(self), width), dtype=torch.long)
        for start in range(0, len(self), 128):
            for i, row in enumerate(
                self.rows.__getitems__(self.indices[start : start + 128]), start
            ):
                mapping = row["choice_pair"]["original_to_paired"]
                result[i, : len(mapping)] = torch.tensor(mapping)
        return result


def groups(data):
    logits, counts, targets, kinds = data
    for kind in dict.fromkeys((*CORE_TASKS, *kinds)):
        mask = torch.tensor([value == kind for value in kinds])
        if mask.any():
            yield kind, logits[mask], counts[mask], targets[mask]


def fit_temperatures(data, tasks):
    temperatures = {}
    for kind, logits, counts, targets in groups(data):
        task = tasks[kind]
        if not task.calibratable:
            continue
        from .core.catalog import plugin

        calibrator, options = plugin("calibrators", "temperature")
        temperature = calibrator.fit(task, logits, counts, targets.bool(), options)
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError(f"invalid temperature for {kind}")
        temperatures[kind] = temperature
    return temperatures


def calibration_temperatures(
    path, model, head, tokenizer, device, batch_size, header, tasks, strategy
):
    _, rows = read_prepared(path, expected=header)
    values, _ = collect_questions(
        model, head, rows, tokenizer, device, batch_size, header, tasks, strategy
    )
    return {"default": 1.0, **fit_temperatures(values, tasks)}


def metrics(logits, counts, targets, temp, task):
    from .core.catalog import plugins
    from .reports import classification

    output_kind = getattr(task, "output_kind", "categorical")
    if output_kind != "scalar":
        targets = targets.bool()
    summary = task.metrics(logits / temp, counts, targets)
    if output_kind != "categorical":
        return summary
    prob = task.probabilities(logits / temp, counts)
    summary.update(classification(prob.tolist(), targets.tolist(), counts.tolist()))
    for name, metric, options in plugins("metrics"):
        value = metric.compute(prob, counts, targets, summary, options)
        if value is not None:
            if not math.isfinite(value):
                raise ValueError(f"{name} must return a finite value")
            summary[name] = float(value)
    return summary


def evaluation_splits(args, is_export, comparison):
    if is_export and not args.data:
        raise ValueError("evaluating an export requires --data FILE")
    if is_export and (args.base or args.verify_weights):
        raise ValueError("--base and --verify-weights apply to training checkpoints")
    if comparison and not is_export:
        raise ValueError("--compare requires two export directories and --data FILE")
    splits = (
        ["external"]
        if args.data
        else [v.strip() for v in (args.split or "validation").split(",")]
    )
    if not args.data and (
        set(splits) - set(DATA_SPLITS) or len(set(splits)) != len(splits)
    ):
        raise ValueError(
            f"--split requires distinct names from {', '.join(DATA_SPLITS)}"
        )
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    if len(splits) > 1 and args.predictions and "{split}" not in str(args.predictions):
        raise ValueError(
            "--predictions must include {split} when evaluating multiple splits"
        )
    return splits


def destinations(args, splits):
    predictions = {
        split: Path(str(args.predictions).replace("{split}", split))
        for split in splits
        if args.predictions
    }
    paths = list(predictions.values())
    if args.output:
        paths.append(args.output)
    html = getattr(args, "html", None)
    if html:
        paths.append(html)
    check_destinations(paths)
    return predictions, paths, html


def main(argv=None, *, prog=None):
    from .cli.main import evaluate_arguments

    parser = evaluate_arguments(prog)
    args = parser.parse_args(argv) if not isinstance(argv, argparse.Namespace) else argv
    directory = args.directory.expanduser().resolve()
    is_export = (directory / "decision_config.json").is_file()
    comparison = getattr(args, "compare", None)
    run = None
    human = sys.stdout.isatty() and not getattr(args, "json", False)
    try:
        if is_export and getattr(args, "best", False):
            raise ValueError("--best requires a training run, not an export")
        splits = evaluation_splits(args, is_export, comparison)
        predictions, paths, html = destinations(args, splits)
        if not is_export:
            run, checkpoint = run_checkpoint(
                directory, best=getattr(args, "best", False)
            )
            definition = read_definition(run)
            missing = (
                [split for split in splits if split not in definition["data"]]
                if not args.data
                else []
            )
            if missing:
                available = ", ".join(definition["data"])
                raise ValueError(
                    f"no recorded {', '.join(missing)} split. Available splits: {available}. "
                    "Select one with --split or supply labeled JSONL with --data FILE"
                )
            base = run_base(definition, args.base, verify_weights=args.verify_weights)
        if (
            comparison
            and not (comparison.expanduser() / "decision_config.json").is_file()
        ):
            raise ValueError("--compare must name a Puzuo export directory")
        if human:
            print(heading("Evaluate", ", ".join(splits)))
            if args.data:
                print(fields("Data", location(args.data)))
            sys.stdout.flush()
        with staged_reports(paths) as staged:
            with redirect_stdout(sys.stderr), quiet_progress():
                if is_export:
                    report = evaluate_exports(
                        args,
                        directory,
                        staged.get(predictions.get("external")),
                        comparison,
                    )
                else:
                    with using_components(run_components(run, definition)):
                        report = evaluate_run(
                            args,
                            splits,
                            run,
                            checkpoint,
                            definition,
                            base,
                            predictions,
                            staged,
                        )
            if args.output:
                report["saved_at"] = datetime.now(timezone.utc).isoformat(
                    timespec="microseconds"
                )
            if html:
                from .reports import html_report

                staged[html].write_text(html_report(report), encoding="utf-8")
            result = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
            if args.output:
                staged[args.output].write_text(result + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))
    if args.output and run is not None:
        try:
            record_evaluation(run, args.output)
        except OSError as exc:
            print(
                f"Saved {args.output}; could not index it for runs show: {exc}",
                file=sys.stderr,
            )
    if human:
        print_evaluation(report, args.output)
    else:
        print(result)


def print_evaluation(report, output):
    present_results(report)
    if other := report.get("comparison"):
        print(section("Comparison"))
        present_results(other)
        print(section("Answer agreement"))
        table(
            ["Task", "Count", "Agreement", "Mean abs. change"],
            [
                (
                    kind,
                    f"{values['count']:,}",
                    f"{values['answer_agreement']:.2%}",
                    f"{values.get('mean_absolute_top_probability_change', values.get('mean_absolute_prediction_change')):.4f}",
                )
                for kind, values in other["agreement"].items()
            ],
            numeric=("Count", "Agreement", "Mean abs. change"),
        )
    if output:
        print(section("Saved report"))
        print(fields("JSON", location(output)))


def present_results(report):
    if "model" in report:
        print(
            fields(
                "Export",
                location(report["model"]),
                report["quantization"] or "unquantized",
            )
        )
        peak = report["peak_allocated_bytes"]
        print(
            fields(
                "Resources",
                memory(report["weight_bytes"]) + " weights",
                f"{report['elapsed_seconds']:.2f}s",
                f"{memory(peak)} peak GPU" if peak else None,
            )
        )
        if report["calibration_overlap"]:
            print(fields("Warning", "Evaluation data matches the calibration data"))
    else:
        print(fields("Checkpoint", location(report["checkpoint"])))
    print(
        fields(
            "Runtime",
            report["device"],
            report["attention_backend"],
            f"head {report['head']}",
            report["choice_strategy"],
        )
    )
    splits = report["splits"] if "splits" in report else {report["split"]: report}
    for split, result in splits.items():
        print(section(split))
        metric_table(result["metrics"], result["temperature"])
        if order := result.get("choice_order"):
            print(
                fields(
                    "Choice order",
                    f"{order['flip_rate']:.2%} flips",
                    f"mean JS {order['mean_js']:.4f}",
                )
            )
        if predictions := result.get("predictions"):
            print(fields("Predictions", location(predictions["path"])))


def evaluate_exports(args, directory, prediction_file, compare):
    path = args.data.expanduser().resolve()
    digest = file_sha256(path)
    with TemporaryDirectory(prefix="puzuo-evaluate-export-") as temp:
        root = Path(temp)
        primary = prediction_file or (root / "primary.jsonl" if compare else None)
        report = evaluate_export(
            directory, path, digest, args, root / "primary", primary
        )
        if compare:
            other = root / "comparison.jsonl"
            comparison = evaluate_export(
                compare.expanduser().resolve(),
                path,
                digest,
                args,
                root / "comparison",
                other,
            )
            report["comparison"] = {
                **comparison,
                "agreement": compare_answers(primary, other),
            }
    if prediction_file:
        report["predictions"] = {
            "path": str(args.predictions.resolve()),
            "source": str(path),
            "source_sha256": digest,
        }
    return report


def evaluate_export(directory, path, digest, args, temp, predictions):
    from .artifacts.deployment import INTEGRITY_FILE, export_provenance
    from .inference import DecisionModel

    started = monotonic()
    device = runtime_device(args.device)
    if device.type == "cuda":
        torch.cuda.init()
        # Frozen backbones may reach this point before allocating a CUDA tensor.
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)
    model = DecisionModel(
        directory,
        device=str(device),
        attention_backend=args.attention_backend,
        trust_export_code=getattr(args, "trust_export_code", False),
    )
    prompt = model.prompt
    spec = prompt.spec
    head_rows = {
        kind: [prompt.row_of[code] for code in codes]
        for kind, codes in prompt.view_labels.items()
    }
    plan = SimpleNamespace(template=prompt, spec=spec, head_rows=head_rows)
    content = encode_spec(spec)
    header = prepared_header(plan, directory, content)
    temperatures = {"default": 1.0, **model.temperatures}
    integrity = directory / INTEGRITY_FILE
    metadata = export_provenance(directory) if integrity.is_file() else {}
    calibration = metadata.get("calibration", spec.get("calibration", {}))
    report = {
        "model": str(directory),
        "split": "external",
        "source": str(path),
        "source_sha256": digest,
        "artifact_id": file_sha256(integrity)
        if integrity.is_file()
        else calibration.get("checkpoint"),
        "choice_strategy": model.choice_strategy,
        "attention_backend": model.backbone.config._attn_implementation,
        "device": str(model.device),
        "head": head_config(spec)["type"],
        "quantization": spec["deployment"].get("quantization"),
        "temperature": temperatures,
        "calibration_sha256": calibration.get("source_sha256"),
        "calibration_overlap": digest == calibration.get("source_sha256"),
    }
    options = {
        **DATA_DEFAULTS,
        "choice_strategy": model.choice_strategy,
        "group_material": False,
    }
    with using_components(model._component_code):
        prepared = temp / "data.jsonl"
        prepare_file(
            path,
            prepared,
            temp / "spec.json",
            prompt,
            content,
            header,
            options,
            source_sha256=digest,
        )
        _, rows = read_prepared(prepared, expected=header)
        evaluate_split(
            report,
            rows,
            model.backbone,
            model.scorer,
            prompt.tokenizer,
            model.device,
            args.batch_size,
            header,
            prompt.view_tasks,
            predictions,
        )
    report["elapsed_seconds"] = monotonic() - started
    report["weight_bytes"] = sum(
        file.stat().st_size for file in directory.glob("*.safetensors")
    )
    report["peak_allocated_bytes"] = (
        torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    )
    return report


def compare_answers(primary, other):
    totals: defaultdict[str, list[float]] = defaultdict(lambda: [0, 0, 0.0])
    scalar = set()
    keys = ("source_sha256", "line", "question_id", "candidate_id", "type", "targets")
    with primary.open(encoding="utf-8") as left, other.open(encoding="utf-8") as right:
        for a_text, b_text in zip(left, right, strict=True):
            a, b = json.loads(a_text), json.loads(b_text)
            if (
                any(a[key] != b[key] for key in keys)
                or a.get("probabilities", {}).keys()
                != b.get("probabilities", {}).keys()
            ):
                raise ValueError(
                    "exports did not evaluate the same questions and options"
                )
            tally = totals[a["type"]]
            tally[0] += 1
            tally[1] += a["prediction"] == b["prediction"]
            if "probabilities" in a:
                tally[2] += abs(
                    max(a["probabilities"].values()) - max(b["probabilities"].values())
                )
            else:
                scalar.add(a["type"])
                tally[2] += abs(a["prediction"] - b["prediction"])
    return {
        kind: {
            "count": count,
            "answer_agreement": matches / count,
            (
                "mean_absolute_prediction_change"
                if kind in scalar
                else "mean_absolute_top_probability_change"
            ): difference / count,
        }
        for kind, (count, matches, difference) in totals.items()
    }


@cache_session()
def evaluate_run(
    args, splits, directory, checkpoint, definition, base, predictions, staged
):
    strategy = definition["decision"]["deployment"]["choice_strategy"]
    prepared = definition["prepared_header"]
    calibration = definition["data"].get("calibration", {})
    sources = {}
    for split in splits:
        if args.data:
            path = args.data.expanduser().resolve()
            digest = file_sha256(path)
            options = split_data_options(
                definition["data_options"],
                definition["decision"]["deployment"],
                training=False,
            )
            cached = prepare_run_data(
                directory, definition, path, digest, options, base
            )
        else:
            cached = run_split(directory, definition, split, evaluation=True, base=base)
            source = definition["data"][split]
            path, digest = source["source"], source["sha256"]
        sources[split] = (str(Path(path).resolve()), digest, cached)

    device = runtime_device(args.device)
    backend = args.attention_backend or "sdpa"
    model, head, _ = load_checkpoint_model(
        checkpoint, definition, device, base, attention_backend=backend
    )
    tokenizer = local_tokenizer(base)
    tasks = resolve_tasks(prepared["head_rows"])
    identity = {
        "run": str(directory),
        "checkpoint": str(checkpoint),
        "artifact_id": checkpoint_id(checkpoint, definition),
        "choice_strategy": strategy,
        "attention_backend": backend,
        "device": str(device),
        "head": head_config(definition["decision"])["type"],
        "trainable": definition["training"]["trainable"],
        "backbone_tuning": definition["training"]["backbone_tuning"],
        "lora_options": lora_options(definition["training"]),
    }
    temperatures = {"default": 1.0}
    calibration_digest = calibration.get("sha256")
    if calibration_digest and any(
        digest != calibration_digest for _, digest, _ in sources.values()
    ):
        path = run_split(
            directory, definition, "calibration", evaluation=True, base=base
        )
        temperatures = calibration_temperatures(
            path,
            model,
            head,
            tokenizer,
            device,
            args.batch_size,
            prepared,
            tasks,
            strategy,
        )
    reports = {}
    for split, (source, digest, cached) in sources.items():
        calibrated = calibration_digest is not None and digest != calibration_digest
        temps = temperatures if calibrated else {"default": 1.0}
        report = {
            **identity,
            "split": split,
            "source": source,
            "source_sha256": digest,
            "temperature": temps,
            "calibration_sha256": calibration_digest if calibrated else None,
        }
        _, rows = read_prepared(cached, expected=prepared)
        destination = predictions.get(split)
        if destination:
            report["predictions"] = {
                "path": str(destination.resolve()),
                "source": source,
                "source_sha256": digest,
            }
        evaluate_split(
            report,
            rows,
            model,
            head,
            tokenizer,
            device,
            args.batch_size,
            prepared,
            tasks,
            staged.get(destination),
        )
        reports[split] = report
    if len(splits) == 1:
        return reports[splits[0]]
    return {
        **identity,
        "temperature": temperatures,
        "calibration_sha256": calibration_digest,
        "splits": reports,
    }


def prediction_rows(data, rows, tasks, temperatures, paired, source):
    logits, counts, targets, kinds = data
    for start in range(0, len(rows), 128):
        indices = range(start, min(start + 128, len(rows)))
        by_kind = defaultdict(list)
        probabilities: dict[int, list[float]] = {}
        for index in indices:
            by_kind[kinds[index]].append(index)
        for kind, members in by_kind.items():
            temp = temperatures.get(kind, 1.0)
            scores = tasks[kind].probabilities(logits[members] / temp, counts[members])
            probabilities.update(zip(members, scores.tolist()))
        for index, row in zip(indices, rows.__getitems__(indices)):
            origin, keys = row.get("origin"), row.get("option_keys")
            if origin is None or keys is None:
                raise ValueError("prepared rows lack question IDs or option keys")
            accepted = [keys[i] for i in targets[index].nonzero().flatten().tolist()]
            scores = dict(zip(keys, probabilities[index][: len(keys)]))
            if any(not math.isfinite(score) for score in scores.values()):
                raise ValueError(f"nonfinite probabilities at {origin}")
            winner = max(scores, key=scores.__getitem__)
            result = {
                "source_sha256": source,
                **origin,
                "type": row["type"],
                "stage": row.get("stage"),
                "targets": accepted,
                "prediction": winner,
                "confidence": scores[winner],
                "tokens": rows.metadata[index].length,
                "probabilities": scores,
                "correct": winner in accepted,
            }
            output_kind = getattr(tasks[row["type"]], "output_kind", "categorical")
            if output_kind == "scalar":
                value = next(iter(scores.values()))
                truth = float(targets[index, 0])
                result.update(
                    prediction=value, targets=truth, absolute_error=abs(value - truth)
                )
                for field in ("probabilities", "confidence", "correct"):
                    result.pop(field)
            elif output_kind == "multilabel":
                selected = [k for k, p in scores.items() if p >= 0.5]
                result.update(
                    prediction=selected,
                    correct=set(selected) == set(accepted),
                    confidence=min(max(p, 1 - p) for p in scores.values()),
                )
            if index in paired:
                mapping = row["choice_pair"]["original_to_paired"]
                pair_key = keys[mapping.index(paired[index])]
                result.update(
                    reordered_prediction=pair_key, order_flipped=pair_key != winner
                )
            yield result


def confidence_coverage(probabilities, targets):
    top, winners = probabilities.max(dim=-1, keepdim=True)
    errors = ~targets.gather(1, winners).squeeze(1)
    thresholds = (0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
    selected = top >= top.new_tensor(thresholds)
    accepted = selected.sum(0).tolist()
    failures = (selected & errors[:, None]).sum(0).tolist()
    return [
        {
            "threshold": threshold,
            "accepted": count,
            "coverage": count / len(top),
            "error_rate": failure / count if count else None,
        }
        for threshold, count, failure in zip(
            thresholds, accepted, failures, strict=True
        )
    ]


def evaluate_split(
    report,
    rows,
    model,
    head,
    tokenizer,
    device,
    batch_size,
    prepared,
    tasks,
    prediction_file,
    *,
    score_batch=None,
):
    strategy, temperatures = report["choice_strategy"], report["temperature"]
    data, rows = collect_questions(
        model,
        head,
        rows,
        tokenizer,
        device,
        batch_size,
        prepared,
        tasks,
        strategy,
        score_batch=score_batch,
    )
    evaluations = {}
    for kind, logits, counts, targets in groups(data):
        temp = temperatures.get(kind, 1.0)
        task = tasks[kind]
        entry = metrics(logits, counts, targets, temp, task)
        if getattr(task, "output_kind", "categorical") == "categorical":
            entry["confidence_coverage"] = confidence_coverage(
                task.probabilities(logits / temp, counts), targets.bool()
            )
        if task.report_by_options:
            by_count = {}
            upper = max(255, len(prepared["head_rows"][kind]))
            for low, high in ((1, 4), (5, 16), (17, 64), (65, 128), (129, upper)):
                mask = (counts >= low) & (counts <= high)
                if mask.any():
                    by_count[f"{low}-{high}"] = metrics(
                        logits[mask], counts[mask], targets[mask], temp, task
                    )
            entry["by_option_count"] = by_count
        evaluations[kind] = entry
    report["metrics"] = evaluations
    from collections import Counter

    report["lengths"] = {
        str(k): v for k, v in sorted(Counter(r.length for r in rows.metadata).items())
    }
    indices = [i for i, row in enumerate(rows.metadata) if row.pair_length]
    paired_predictions: dict[int, int] = {}
    if indices:
        paired = PairedRows(rows, indices)
        other, paired_counts, _, paired_kinds = collect(
            model,
            head,
            paired,
            tokenizer,
            device,
            batch_size,
            prepared,
            score_batch=score_batch,
        )
        logits, counts, _, _ = data
        order = paired.alignment(logits.shape[1])
        primary = mask_inactive(logits[indices], counts[indices])
        alternate = mask_inactive(other, counts[indices])
        winners = primary.argmax(dim=-1, keepdim=True)
        corresponding = order.gather(1, winners).squeeze(1)
        alternate_winners = alternate.argmax(dim=-1)
        if prediction_file:
            for kind in dict.fromkeys(paired_kinds):
                members = [i for i, value in enumerate(paired_kinds) if value == kind]
                temp = temperatures.get(kind, 1.0)
                probs = tasks[kind].probabilities(
                    other[members] / temp, paired_counts[members]
                )
                pair_winners = (
                    mask_inactive(probs, paired_counts[members]).argmax(dim=-1).tolist()
                )
                paired_predictions.update(
                    (indices[i], winner) for i, winner in zip(members, pair_winners)
                )
        report["choice_order"] = {
            "count": len(paired),
            "flip_rate": (corresponding != alternate_winners).float().mean().item(),
            "mean_js": choice_consistency_loss(
                primary, alternate, counts[indices], order
            )
            .mean()
            .item(),
        }
    stages = sorted({row.stage for row in rows.metadata if row.stage})
    if stages:
        logits, counts, targets, kinds = data
        report["by_stage"] = {}
        for stage in stages:
            mask = torch.tensor([row.stage == stage for row in rows.metadata])
            subset = (
                logits[mask],
                counts[mask],
                targets[mask],
                [k for k, keep in zip(kinds, mask.tolist()) if keep],
            )
            report["by_stage"][stage] = {
                kind: metrics(z, n, y, temperatures.get(kind, 1.0), tasks[kind])
                for kind, z, n, y in groups(subset)
            }
    if prediction_file:
        with prediction_file.open("w", encoding="utf-8") as stream:
            for row in prediction_rows(
                data,
                rows,
                tasks,
                temperatures,
                paired_predictions,
                report["source_sha256"],
            ):
                stream.write(
                    json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                )


if __name__ == "__main__":
    main()
