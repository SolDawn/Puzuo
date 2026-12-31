"""Prepare a local embedding-only checkpoint without loading the encoder."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory


KEYS = (
    "model.language_model.embed_tokens.weight",
    "language_model.embed_tokens.weight",
    "model.embed_tokens.weight",
    "embed_tokens.weight",
    "bert.embeddings.word_embeddings.weight",
    "embeddings.word_embeddings.weight",
)


def table(source):
    from safetensors import safe_open

    index = source / "model.safetensors.index.json"
    path = source / "model.safetensors"
    matches = None
    if index.is_file():
        files = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        matches = [key for key in KEYS if key in files]
        if len(matches) != 1:
            raise ValueError(
                "expected a single input embedding tensor in the weight index"
            )
        path = source / files[matches[0]]
        if path.resolve().parent != source.resolve() or path.suffix != ".safetensors":
            raise ValueError("the embedding shard must be a local safetensors file")
    with safe_open(path, framework="pt", device="cpu") as file:
        keys = [key for key in KEYS if key in file.keys()]
        if len(keys) != 1 or (matches is not None and keys != matches):
            raise ValueError("expected a single input embedding tensor in the shard")
        return file.get_tensor(keys[0])


def extract(source, output):
    from transformers import AutoTokenizer, __version__
    from safetensors.torch import save_file

    if output.exists() or output.is_symlink():
        raise ValueError(f"destination already exists: {output}")
    meta = json.loads((source / "config.json").read_text(encoding="utf-8"))
    text = meta.get("text_config", meta)
    tokenizer_path = (
        source / "tokenizer-compat" if meta.get("model_type") == "qwen4_moe" else source
    )
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path, local_files_only=True, trust_remote_code=False
    )
    weight = table(source)
    if not weight.is_floating_point() or list(weight.shape) != [
        text["vocab_size"],
        text["hidden_size"],
    ]:
        raise ValueError(
            "expected floating-point embeddings with the configured vocabulary size and width"
        )
    if not all(0 <= idx < len(weight) for idx in tokenizer.get_vocab().values()):
        raise ValueError("tokenizer IDs exceed the embedding vocabulary")
    config = dict(
        model_type="token_table",
        transformers_version=__version__,
        hidden_size=weight.size(1),
        vocab_size=len(weight),
        source_model_type=meta["model_type"],
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        pending = Path(directory) / "table"
        tokenizer.save_pretrained(pending)
        save_file({"embed_tokens.weight": weight}, pending / "model.safetensors")
        (pending / "config.json").write_text(
            json.dumps(config, indent=2) + "\n", encoding="utf-8"
        )
        pending.rename(output)
    return output


def main(args, prog):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args(args)
    try:
        print(extract(options.checkpoint, options.output))
    except (KeyError, ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))
