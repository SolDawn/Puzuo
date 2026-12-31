# Image and text models

[Documentation](README.md) · [Multi-input networks](networks.md) · [Component catalog](catalog.md) · [Configuration](reference.md) · [Commands](commands.md) · [简体中文](../zh/vision.md)

> [Local checkpoints](#local-checkpoints) · [Preparing inputs](#preparing-inputs) · [Independent embeddings](#independent-embeddings) · [Extension contract and scope](#extension-contract-and-scope)

The examples use eight training pairs and four validation pairs to check whether the image matches the caption. Replace the synthetic color swatches with labeled data before measuring quality.

| Goal | Recipe | Data flow |
| --- | --- | --- |
| Reuse the pretrained multimodal model | [Native Qwen3.5](../../recipes/vision-language/model.yaml) | The visual tower and merger supply a visual prefix to the language model with native multidimensional rotary positions |
| Index images independently | [Image retrieval](../../recipes/image-retrieval/model.yaml) | Project the BGE text and Qwen3.5 image towers to 64 dimensions and train with InfoNCE and hard negatives |
| Attend to visual regions | [Vision fusion](../../recipes/vision-fusion/model.yaml) | Text queries attend to visual keys and values, then a gate combines text and attended features |

## Local checkpoints

Use a complete local `weights/Qwen3.5-2B` with tokenizer, model weights, config and `preprocessor_config.json`. The two independent recipes also use `weights/bge-small-zh-v1.5`. Set `backbone.path` and the independent stream's `checkpoint` to the actual directories. Relative paths resolve from the declaring YAML file. Native context shares the main checkpoint and omits `checkpoint`.

```bash
puzuo check recipes/vision-language/model.yaml --set backbone.path=/path/to/Qwen3.5-2B
puzuo train recipes/vision-language/model.yaml --set backbone.path=/path/to/Qwen3.5-2B
puzuo evaluate outputs/vision-language/v1 --split validation
puzuo export outputs/vision-language/v1 --verify
```

Use the run path printed by training. The native Puzuo export contains visual weights, preprocessing settings and integrity hashes. The vision tower is frozen. Train language LoRA and the scoring head, plus any graph projections and fusion layers.

## Preparing inputs

```python
import json
from pathlib import Path
from puzuo.media import image_input
from puzuo.inference import DecisionModel

request = {
    "state": {"image": image_input("sample.png"), "caption": "A yellow square."},
    "questions": {
        "relevant": {"type": "matching", "criteria": "The image matches the caption."}
    },
}
record = {**request, "targets": {"relevant": True}}
Path("one.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
model = DecisionModel("outputs/vision-language/v1/export", device="cuda:0")
print(model.predict(request)["answers"]["relevant"])
```

The client helper reads the local file and embeds a data URI. The model accepts single-frame PNG and JPEG up to 8 MiB and 16,777,216 pixels. It never resolves paths or URLs from requests. Protect datasets and job records like the original images. RGB preprocessing applies EXIF orientation and resizes to a square, which can distort aspect ratios. The example uses a fixed 128-pixel side and produces 16 image tokens. Use multiples of 32 for Qwen3.5.

On the canvas choose a native, retrieval or fusion preset. Edit the stream to set its source, size, mode and checkpoint. Select tasks, training settings and data separately. In the Playground, use **Image example** and attach a single image. For batches, embed the image in each record.

## Independent embeddings

```python
model = DecisionModel("outputs/image-retrieval/v1/export", device="cuda:0")
q = model.embed_tower("q", [request["state"]["caption"]])[0]
d = model.embed_tower("d", [request["state"]["image"]])[0]
print(sum(a * b for a, b in zip(q, d)))
```

This is the cosine score before classification. Native image-text context requires both inputs. Batch negatives are local to each rank and microbatch. Identical embedded images are deduplicated, different compressions can count as separate candidates.

## Extension contract and scope

Register a transform with `modality`, `validate_input` and `batch` in `components/transforms`. Implement the matching encoder in `components/encoders` with `profile`, `load`, `encode` and `save`. Return a serializable profile with width, token count and settings. Save weights as `model.safetensors` in the assigned folder. Optional `build` supports parameter estimates. Native context also requires `native_backbone` and `integrate`.

A `FeatureStream` contains tokens shaped `[B,L,D]`, a boolean mask `[B,L]`, modality, optional positions and metadata. Blocks can use `forward_streams(streams)` for spatial coordinates or keep their tensor and mask interface. Images travel separately from text IDs. The visual prefix counts toward the prompt budget.

This release covers independent text and still-image decisions, with one image per native stream and native Puzuo exports. Audio, video, image-text distillation, vision fine-tuning and open-ended generation remain outside this implementation. See [local verification results](../../benchmarks/results/vision-h100.json).
