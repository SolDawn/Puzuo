"""Create an isolated CPU workbench using randomly initialized local weights."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import yaml


def make_checkpoint(destination):
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3Model

    # A small fixed byte vocabulary keeps the example entirely offline.
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {s: i for i, s in enumerate(["[PAD]", "[UNK]", *alphabet])}
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]"
    )
    fast.save_pretrained(destination)
    torch.manual_seed(17)
    config = Qwen3Config(
        vocab_size=len(vocab),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        pad_token_id=0,
        bos_token_id=None,
        eos_token_id=None,
    )
    Qwen3Model(config).save_pretrained(destination)


def create(root):
    repo = Path(__file__).resolve().parents[1]
    root.mkdir(parents=True, exist_ok=False)
    shutil.copytree(repo / "data/example", root / "data")
    from puzuo.cli.terminal import cli_diagnostics

    with cli_diagnostics():
        make_checkpoint(root / "weights/mini")
    for source, name in [("assembly", "triage"), ("dual-tower", "matching")]:
        folder = root / "recipes" / name
        folder.mkdir(parents=True)
        original = repo / "recipes" / source
        cfg = yaml.safe_load((original / "model.yaml").read_text())
        cfg.pop("extends")
        cfg.update(name=name, backbone={"path": "../../weights/mini"})
        if name == "triage":
            cfg["data"] = {
                "train": "../../data/train.jsonl",
                "validation": "../../data/validation.jsonl",
            }
        else:
            for filename in cfg["data"].values():
                shutil.copyfile(original / filename, folder / filename)
        cfg["training"].update(
            seed=17,
            epochs=3,
            batch_size=2,
            eval_steps=3,
            logging_steps=1,
            gradient_accumulation=1,
            attention_backend="sdpa",
            gradient_checkpointing=False,
            bf16_autocast=False,
        )
        (folder / "model.yaml").write_text(
            yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8"
        )
    example = json.loads((root / "data/validation.jsonl").read_text().splitlines()[0])
    example.pop("targets")
    (root / "request.json").write_text(json.dumps(example, indent=2) + "\n")


def run(root):
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        PUZUO_CACHE=str(root / ".cache"),
    )

    def cli(*args):
        subprocess.run(
            [sys.executable, "-m", "puzuo", *args], cwd=root, env=env, check=True
        )

    for name in ("triage", "matching"):
        recipe = f"recipes/{name}/model.yaml"
        path = f"outputs/{name}/v1"
        cli("check", recipe)
        cli("train", recipe)
        cli("evaluate", path, "--split", "validation")
        cli("export", path, "--verify")
    cli("infer", "--model", "outputs/triage/v1/export", "--request", "request.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new project directory")
    parser.add_argument(
        "--run", action="store_true", help="exercise both recipes on CPU"
    )
    args = parser.parse_args()
    root = args.directory.absolute()
    if root.exists():
        parser.error(f"choose a new directory, {root} already exists")
    create(root)
    if args.run:
        run(root)
    print(f"Open {root} with puzuo dashboard. Random weights are for testing only.")


if __name__ == "__main__":
    main()
