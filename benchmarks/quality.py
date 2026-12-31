"""Train on deduplicated public data and score a held-out split. See README.md."""

import argparse
import math
from collections import Counter
import csv
from hashlib import sha256
import json
import os
import re
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

from puzuo.recipe.formatting import recipe_yaml
from puzuo.recipe.fingerprints import versions, package_digest
from puzuo.runs.inspect import last_event

WNUT = "https://raw.githubusercontent.com/leondz/emerging_entities_17/master/"
FILES = {
    "sms.zip": (
        "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
        "1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3",
    ),
    "hotel.csv": (
        "https://raw.githubusercontent.com/SophonPlus/ChineseNlpCorpus/master/datasets/ChnSentiCorp_htl_all/ChnSentiCorp_htl_all.csv",
        "1d414b9c65caf3a836abdb4efded621968502ad3338e1a9d885ae131c86083f0",
    ),
    "wnut17train.conll": (
        WNUT + "wnut17train.conll",
        "731820e13f71af324c6b55a1575ec2ce59fbaa2a0806f8f0400b98d56cd6a7a5",
    ),
    "emerging.test.annotated": (
        WNUT + "emerging.test.annotated",
        "2aa79b764e56ec9264a1b30fdd9b70195bd00ff400b62edd8f399d5f13c178f0",
    ),
}
INPUTS = {
    "sms": ["sms.zip"],
    "endurance": ["sms.zip"],
    "hotel": ["hotel.csv"],
    "wnut": ["wnut17train.conll", "emerging.test.annotated"],
    "wnut-independent": ["wnut17train.conll", "emerging.test.annotated"],
    "wnut-balanced": ["wnut17train.conll", "emerging.test.annotated"],
    "wnut-focal": ["wnut17train.conll", "emerging.test.annotated"],
    "wnut-crf": ["wnut17train.conll", "emerging.test.annotated"],
}


def dataset(root, name, download):
    path = root / name
    url, checksum = FILES[name]
    if not path.exists() and download:
        with urlopen(url, timeout=60) as response:
            content = response.read()
        if sha256(content).hexdigest() != checksum:
            raise ValueError(f"Unexpected content at {url}")
        root.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as file:
            file.write(content)
    if not path.exists() or sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError(
            f"Missing or changed dataset {path}. Use --download in an empty directory."
        )
    return path


def fingerprint(text):
    return sha256(" ".join(text.casefold().split()).encode()).hexdigest()


def classify(case, path):
    if case == "sms":
        with ZipFile(path) as file:
            rows = [
                line.split("\t", 1)
                for line in file.read("SMSSpamCollection").decode().splitlines()
                if line
            ]
        question = ("Is this message spam?", "Regular message", "Spam")
    else:
        with path.open(encoding="utf-8-sig") as file:
            rows = list(csv.reader(file))[1:]
        question = ("这条酒店评论的情感是正面的吗？", "负面", "正面")
    splits = {"train": [], "test": []}
    seen = set()
    for label, text in rows:
        text = text.strip()
        key = fingerprint(text)
        if not text or len(text) > 350 or key in seen:
            continue
        seen.add(key)
        split = "test" if int(key, 16) % 5 == 0 else "train"
        splits[split].append(
            {
                "state": text,
                "questions": {
                    "label": {
                        "type": "noul",
                        "instructions": question[0],
                        "criteria": {"false": question[1], "true": question[2]},
                    }
                },
                "targets": {"label": label in {"spam", "1"}},
            }
        )
    return splits


def tagging(train, test):
    seen = set()
    splits = {}
    for split, path, count in (("train", train, 512), ("test", test, 256)):
        records = {}
        for sentence in re.split(
            r"\n[ \t]*\n", path.read_text(encoding="utf-8").strip()
        ):
            pairs = [
                line.rsplit("\t", 1) for line in sentence.splitlines() if line.strip()
            ]
            if not pairs:
                continue
            tokens, tags = zip(*pairs)
            key = fingerprint(" ".join(tokens))
            if key not in seen:
                records[key] = {
                    "tokens": tokens,
                    "labels": {"O": "outside", "ENT": "named entity"},
                    "tags": ["O" if tag == "O" else "ENT" for tag in tags],
                }
                seen.add(key)
        splits[split] = [records[k] for k in sorted(records)[:count]]
    return splits


def prepare(case, files, work, weights, seed):
    decoder = case.removeprefix("wnut-") if case.startswith("wnut-") else None
    if decoder:
        case = "wnut"
    endurance = case == "endurance"
    if endurance:
        case = "sms"
    splits = tagging(*files) if case == "wnut" else classify(case, files[0])
    data = {}
    stats = {}
    for split, records in splits.items():
        path = work / f"{split}.jsonl"
        path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
            encoding="utf-8",
        )
        data[split] = path.name
        stats[split] = {
            "records": len(records),
            "views": sum(len(r.get("tokens", [1])) for r in records),
            "sha256": sha256(path.read_bytes()).hexdigest(),
        }
    model = "bge-small-zh-v1.5" if case == "hotel" else "Qwen3-0.6B"
    recipe = dict(
        name=case,
        backbone={"path": str(weights / model)},
        types=["sequence" if case == "wnut" else "noul"],
        data=data,
        output=str(work / "runs"),
        readout="question-mean" if case == "hotel" else "question-last",
        training=dict(
            seed=seed,
            epochs=2,
            batch_size=32,
            gradient_accumulation=1,
            lora_lr=1.5e-4,
            head_lr=8e-4,
            gradient_checkpointing=False,
            bf16_autocast=True,
            logging_steps=20,
            save_steps=None,
        ),
    )
    if case == "wnut":
        data["processors"] = ["token-labels"]
        recipe["loss"] = {"name": "focal", "gamma": 2}
    if decoder:
        recipe["decoder"] = {
            "name": "crf" if decoder == "crf" else "independent",
            "tags": ["O", "ENT"],
        }
        recipe["backbone"]["attention"] = "bidirectional"
        recipe["training"]["batch_size"] = 8
        recipe.pop("readout")
        if decoder == "balanced":
            counts = Counter(tag for row in splits["train"] for tag in row["tags"])
            recipe["loss"] = {
                "name": "class-balanced",
                "counts": [counts["O"], counts["ENT"]],
                "beta": 0.9999,
            }
        elif decoder == "focal":
            recipe["training"].update(batch_size=4, lora_lr=5e-5)
        else:
            recipe.pop("loss")
    if endurance:
        model = "Qwen3-4B"
        recipe["backbone"]["path"] = str(weights / model)
        recipe["training"].update(
            batch_size=8, logging_steps=1, save_steps=250, lora_lr=5e-5, head_lr=2e-4
        )
    (work / "model.yaml").write_text(recipe_yaml(recipe, sort_keys=True))
    return stats, model


def scores(predictions, positive):
    tp = fp = tn = fn = 0
    for row in predictions:
        actual = positive in row["targets"]
        predicted = row["prediction"] == positive
        tp += actual and predicted
        fp += not actual and predicted
        tn += not actual and not predicted
        fn += actual and not predicted
    total = tp + fp + tn + fn
    return dict(
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        accuracy=(tp + tn) / total,
        majority=max(tp + fn, tn + fp) / total,
        precision=tp / max(tp + fp, 1),
        recall=tp / max(tp + fn, 1),
        f1=2 * tp / max(2 * tp + fp + fn, 1),
    )


def stability(log, steps):
    """Check every optimization step and scheduled save, including the final short batch."""
    events = [
        json.loads(line)
        for line in log.with_name("events.jsonl").read_bytes().splitlines()
    ]
    samples = [e for e in events if e["event"] == "train"]
    saves = [e["step"] for e in events if e["event"] == "checkpoint_saved"]
    if (
        [e["step"] for e in samples] != list(range(1, steps + 1))
        or saves != [*range(250, steps, 250), steps]
        or not all(
            math.isfinite(e[key]) for e in samples for key in ("loss", "grad_norm")
        )
    ):
        raise RuntimeError("Missing steps, checkpoints or nonfinite values")
    return dict(
        finite_steps=len(samples),
        checkpoint_steps=saves,
        warnings=dict(Counter(e["code"] for e in events if e["event"] == "warning")),
        allocated_bytes=[e["allocated_bytes"] for e in samples[99::100]],
        mean_loss_by_100=[
            sum(e["loss"] for e in samples[i : i + 100]) / 100
            for i in range(0, steps - 99, 100)
        ],
    )


def trial(args, case, files, seed, work):
    stats, model = prepare(case, files, work, args.weights.resolve(), seed)
    cli = [sys.executable, "-m", "puzuo"]
    subprocess.run(
        [*cli, "train", str(work / "model.yaml"), "--device", "cuda"], check=True
    )
    (log,) = (work / "runs").glob("*/logs/metrics.jsonl")
    summary = last_event(log, "training_summary")
    extra = {}
    if case == "endurance":
        steps = 2 * math.ceil(stats["train"]["records"] / 8)
        if summary["step"] != steps:
            raise RuntimeError(f"Expected {steps} steps, found {summary['step']}")
        extra["stability"] = stability(log, steps)
    if summary["status"] != "completed" or summary["run_questions"] != (
        stats["train"]["views"] * 2
    ):
        raise RuntimeError(f"Training incomplete {summary['run_questions']} views")
    path = work / "predictions.jsonl"
    subprocess.run(
        [
            *cli,
            "evaluate",
            str(log.parents[1]),
            "--split",
            "test",
            "--predictions",
            str(path),
            "--batch-size",
            "32",
            "--device",
            "cuda",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    preds = [json.loads(line) for line in path.read_bytes().splitlines()]
    if len(preds) != stats["test"]["views"]:
        raise RuntimeError("Missing test predictions")
    return dict(
        **extra,
        case=case,
        model=model,
        seed=seed,
        data=stats,
        epochs=2,
        steps=summary["step"],
        training_seconds=summary["training_seconds"],
        views_per_second=summary["questions_per_second"],
        peak_bytes=max(summary["peak_allocated_bytes_by_rank"]),
        test=scores(preds, "ENT" if case.startswith("wnut") else "true"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument(
        "--cases", choices=INPUTS, nargs="+", default=["sms", "hotel", "wnut"]
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch

    os.environ["HF_HUB_OFFLINE"] = "1"
    result = dict(
        device=torch.cuda.get_device_name(),
        packages=versions(("torch", "transformers", "peft", "puzuo")),
        package_digest=package_digest(),
        trials=[],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.touch(exist_ok=False)
    for case in args.cases:
        files = [dataset(args.data, name, args.download) for name in INPUTS[case]]
        for seed in args.seeds:
            with TemporaryDirectory() as directory:
                work = Path(directory)
                os.environ["PUZUO_CACHE"] = str(work / "cache")
                result["trials"].append(trial(args, case, files, seed, work))
                args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
