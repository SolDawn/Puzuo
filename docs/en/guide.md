# Guide

[Documentation](README.md) · [Recipes](../../recipes/README.md) · [Component catalog](catalog.md) · [Configuration](reference.md) · [Commands](commands.md) · [简体中文](../zh/guide.md)

Train a review model with a local Qwen3-0.6B checkpoint and three training records, then evaluate, export and request your first prediction. Without pretrained weights, start with the [offline demo](../../README.md#quick-start).

---

## Contents

- [1. Prerequisites](#1-prerequisites)
- [2. Installation](#2-installation)
- [3. Prepare backbone weights](#3-prepare-backbone-weights)
- [4. The example recipe](#4-the-example-recipe)
- [5. Prepare data](#5-prepare-data)
- [6. Run the full pipeline](#6-run-the-full-pipeline)
- [7. Common errors](#7-common-errors)

---

## 1. Prerequisites

| Item | Requirement |
| --- | --- |
| Python | 3.11 minimum, 3.12 recommended |
| Operating system | Use a platform with a compatible PyTorch build. Multi-GPU CUDA examples use Linux. |
| GPU | Optional. Small models (0.6B class) can run the whole pipeline on CPU |
| Backbone weights | A **local** directory of unquantized text-model weights; supply the checkpoint before running Puzuo |
| Disk | Weights + a merged export copy + data caches; budget 3x the size of the weights |

---

## 2. Installation

Use a new virtual environment. On Linux or macOS, run the following commands. On Windows PowerShell activate with `.venv\Scripts\Activate.ps1`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Choose one PyTorch build for your machine, then choose one installation method for Puzuo.

### CPU-only setup

For a Linux or Windows CPU environment, install the CPU wheel before Puzuo to avoid downloading GPU dependencies.

```bash
python -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
```

On a CPU-only machine Puzuo selects CPU automatically. On a GPU machine, pass `--device cpu` to run on CPU.

### GPU setup

Install PyTorch 2.13 or 2.14 for your hardware using the [PyTorch installation guide](https://pytorch.org/get-started/locally/). For NVIDIA GPUs, confirm the runtime can see the device before starting training.

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
```

A CUDA setup should report `True` and at least one device. Check the active Python environment, driver and selected PyTorch build if it reports `False`.

### Get the examples and source

This walkthrough uses the repository's `recipes/`, `data/` and `examples/`. Run the remaining commands from the checkout. If you already installed a matching wheel, skip the editable install.

```bash
git clone https://github.com/SolDawn/Puzuo.git
cd Puzuo
python -m pip install -e .
```

For development, use `python -m pip install -e '.[dev]'` to add build, coverage, type checking and lint tools.

### Install from PyPI

For just the CLI and library, install a wheel **instead of the editable checkout**. This guide needs 1.0.0 or later. If the [package index](https://pypi.org/project/puzuo/) only offers 0.x, use the source instructions above.

```bash
python -m pip install "puzuo>=1.0.0"
```

Create your own recipe with `puzuo init`. The wheel excludes the sample files.

<details>
<summary><b>Upgrading an existing environment</b></summary>

Move from Python 3.10 to a fresh environment with Python 3.11 or later. Use TorchAO 0.18, Transformers 5.25.1 through 5.27.x and PEFT 0.21 or 0.22. Older PEFT releases call a removed TorchAO API during VeRA training. Reinstall optional native extensions such as FlashAttention for the selected PyTorch and CUDA versions.

Full CI tests [pinned dependencies](../../.github/ci-constraints.txt) and the newest versions permitted by [the package metadata](../../pyproject.toml). Run `puzuo check` on the actual recipe to validate the selected checkpoint and adapter.

</details>

### Verify the installation

```bash
python -m pip check
puzuo --help
puzuo components list
puzuo components show candidate-last
puzuo components compatible --readout candidate-last --type choice
```

The help lists the available commands. The component listing shows framework support and available components without loading weights. Use `show` to inspect a component and `compatible` to narrow the choices.

---

## 3. Prepare backbone weights

Download the [official Qwen3-0.6B checkpoint](https://huggingface.co/Qwen/Qwen3-0.6B) from the repository root. The example recipe already points to this directory.

```bash
hf download Qwen/Qwen3-0.6B --local-dir weights/Qwen3-0.6B
```

### Supported models

Puzuo supports Qwen2/Qwen2.5, dense Qwen3, Qwen3.5, Qwen3 MoE, Llama 3.x, Mistral, Phi-3/Phi-4, Gemma 3 and BERT. Use `puzuo components list --kind backbones` to see the `model_type` values recognized by your installation. The [checkpoint reference](reference.md#supported-checkpoints) lists the supported attention modes and notes architecture-specific LoRA behavior.

To try BERT on the same data, point `backbone.path` at a local BERT checkpoint and omit `backbone.attention`. Independent questions default to `prefix` with the `question-mean` readout. For joint questions, set `question_layout: joint`. The bundled template marks each question with `[SEP]` and the layout selects `question-anchor`.

### Requirements the weights must meet

- Use an unquantized checkpoint and its tokenizer files. Puzuo loads weights from the local directory supplied in `backbone.path`.
- The checkpoint's `config.json` must declare a supported `model_type` and text configuration. For composite Gemma 3 and Qwen3.5 checkpoints, Puzuo loads the text decoder.
- Templates that call `chat()` use the tokenizer's chat template. The bundled layouts for BERT, Mistral, Phi-3/Phi-4 and Gemma 3 use plain text.
- To use `candidate-last`, choose a causal decoder, fast tokenizer, and template with candidate-end markers. For the other readouts, follow the [template and readout requirements](reference.md#readout--readout).

With independent questions, `prefix` and `blocks` can share the material when the recipe uses SDPA and a packed-capable readout such as `question-mean` or `question-last`. For causal models with sliding windows, keep separate sequences to preserve the checkpoint's window. [Attention modes](reference.md#attention-modes)

---

## 4. The example recipe

[recipes/example/model.yaml](../../recipes/example/model.yaml) points to the downloaded weights and the bundled dataset. It uses the independent template, `question-mean` readout, and `linear` head.

```yaml
name: review
backbone:
  path: ../../weights/Qwen3-0.6B
data:
  train: ../../data/example/train.jsonl
  validation: ../../data/example/validation.jsonl
training:
  epochs: 1
```

Use the example as is for the walkthrough. To build your own recipe, run [`puzuo init recipes/my-model`](commands.md#init--build-a-recipe-interactively). Choose your checkpoint and labeled data, pick compatible components, then review and confirm the YAML. To try another head, set `head: mlp`. Use `puzuo components list` to look up other names.

Omitting `types` selects `choice` for candidate readouts. The independent readouts use the same independent template. Only `question-last` inserts a final scoring anchor. Run `check` with the target tokenizer.

### Path rules

- Relative paths in `model.yaml` are resolved against **the directory containing `model.yaml`**
- Keep Jinja prompts in a single file. In Python component packages, use relative imports for helpers and locate resources relative to `__file__`.
- Relative paths on the command line, such as `--output`, are resolved against **the current working directory**

### Where the output directory defaults to

Recipes under `recipes/` write to the project's `outputs/<name>/`. The example writes to `outputs/review/` and creates `outputs/review/v1/` on the first run. Passing the recipe directory or its `model.yaml` selects the same location. [Output path rules](artifacts.md)

---

## 5. Prepare data

Keep project data under `data/<name>/` so several recipes can use the same JSONL files. Set the split paths in `data:` relative to the recipe. For example, `recipes/review/model.yaml` can set `data.train` to `../../data/order/train.jsonl`.

Change only the learning rate and run `puzuo train` again to reuse the cached tokenized data automatically. Editing only the validation file also leaves the training split reusable. [Split reuse rules](artifacts.md#prepared-splits-and-shared-cache)

<div align="center">
<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="../../.github/assets/puzuo-data.svg#still">
  <img src="../../.github/assets/puzuo-data.svg" alt="One JSONL dataset referenced by several models with different scoring heads" width="100%">
</picture>
</div>

### Structure of a JSONL line

```json
{
  "state": "material text",
  "questions": {
    "question-id": {"type": "question type", "instructions": "question", "criteria": "option definitions"}
  },
  "targets": {"question-id": "annotation"},
  "stage": "optional stage tag"
}
```

| Field | Required | Description |
| --- | --- | --- |
| `state` | Yes | The material. May be a string, object, array, or `null`. Non-string values are serialized into JSON text before entering the prompt |
| `questions` | Yes | Question ID → question object; at least one question |
| `targets` | Yes | The key set must match `questions` **exactly** |
| `stage` | No | A string. Evaluation reports metrics grouped by stage |

A question object allows only the three keys `type`, `instructions`, and `criteria`; extra fields are an error. Duplicate keys in JSON are also an error. Blank lines are skipped.

### The three example question types

These are the defaults for whole-question scoring. [Targets and data](assembly.md#targets-and-data) also covers multilabel, regression, ranking and sequence labeling.

**`noul` · yes/no questions** (fixed at two options)

```json
{"state":"The bill of quantities requires a waterstop.",
 "questions":{"q":{"type":"noul","instructions":"Apply the waterstop installation item?",
                   "criteria":{"false":"Do not apply","true":"Apply"}}},
 "targets":{"q":true}}
```

`criteria` must provide both `false` and `true`. The annotation is a boolean. The output is the probability of true.

**`choice` · choose one option** (the answer-code table sets the limit, up to 255 with `standard`)

```json
{"state":"The customer asks to cancel an order that has not shipped yet.",
 "questions":{"action":{"type":"choice","instructions":"How should the order be handled?",
                        "criteria":{"dispatch":"Schedule shipment","cancel":"Cancel the order"}}},
 "targets":{"action":"cancel"}}
```

`criteria` maps option IDs to their text. The annotation is an option ID or an array of acceptable alternatives. The model returns one selected option and the probability distribution over all options.

**`score` · ordinal rating questions** (ordered, up to 10 levels with `standard`)

```json
{"state":"Thirty minutes remain before the submission deadline.",
 "questions":{"urgency":{"type":"score","instructions":"How urgent is this request?",
                         "criteria":["Low","Medium","High"]}},
 "targets":{"urgency":2}}
```

`criteria` is an array of level texts ordered **from low to high**. The annotation is a level index (an integer starting at 0). The output is the expected level (a float) plus the probability of each level.

### Mixed question types

A recipe declaring `types: [noul, choice, score]` accepts all three types against a shared state.

```json
{"state":"Two attached documents list different reference numbers.",
 "questions":{
   "needs_review":{"type":"noul","instructions":"Does this request need manual review?",
                   "criteria":{"false":"No review needed","true":"Manual review needed"}},
   "next_action":{"type":"choice","instructions":"What is the next action?",
                  "criteria":{"process":"Process","return":"Return","review":"Send for review"}},
   "priority":{"type":"score","instructions":"How urgent is this request?",
               "criteria":["Low","Medium","High"]}},
 "targets":{"needs_review":true,"next_action":"review","priority":2}}
```

The bundled [data/example/](../../data/example/) uses exactly this structure and can be run as is.

### Data splits

| Split | Purpose |
| --- | --- |
| `train` | Required. Training |
| `validation` | In-training validation (`eval_steps`) and the default evaluation set |
| `calibration` | Fits the temperature. With it configured, `evaluate` calibrates automatically and `export` carries the temperature automatically |
| `test` | Used only by `evaluate --split test` |

**Different splits must not point to the same file, nor have identical content** — Puzuo checks both file identity and SHA-256, and reports `data.duplicate_split` on a hit.

### Inspect before you train

```bash
puzuo inspect recipes/review
```

Without loading weights, it computes statistics straight from the raw JSONL: counts per question type, annotation distribution, option-count distribution, material-length quantiles, duplicate records, duplicate questions, **annotation conflicts** (the same material and the same question given different answers), and material/question overlap between splits.

---

## 6. Run the full pipeline

Run the commands below from the repository root with the bundled `recipes/example/model.yaml`.

### Step 1 · Check

Use this optional preview to inspect the assembled recipe before committing to a training run.

```bash
puzuo check recipes/example/model.yaml
```

No training and no full weight loading. It does four things:

1. Parses `model.yaml` and locates the actual file for every component
2. Compares the capability declarations of the components to find combinations that do not fit
3. Checks LoRA injection on the meta device when selected and passes synthetic hidden states through the readout and head on CPU
4. Renders all configured splits and displays token counts and scoring positions for the first three training records.

The output looks roughly like this:

```
Puzuo  /  Check  /  review
  Result        Passed  |  scope train  |  model shapes verified
  Recipe        recipes/example/model.yaml
  Output        outputs/review
  Backbone      weights/Qwen3-0.6B  |  qwen3
  Layout        independent  |  causal
  Tasks         noul, choice, score

Components
  Component               Origin     Selection
  heads/linear            component  default
  readouts/question-mean  core       default
  ...

Training preview
  Sample  Question      Tokens  Readout
       1  needs_review      60  mean [0, 60)
  ...
```

For example, `candidate-last` returns one vector per candidate and `mlp` expects one per question. Both `check` and the preflight for a new training run stop with exit code `2`. The line numbers identify the two settings so you can choose which one to keep.

```text
Puzuo  /  Check  /  1 conflict
  Recipe        recipes/review/model.yaml

1  [head.candidate_scores] the readout returns one vector per candidate [B, C, H], but the head expects one per question [B, H]
  line 9        head: mlp
  line 8        readout: candidate-last
  Needs         readout.question_features
```

To keep the per-candidate readout, run `puzuo components compatible --type choice --readout candidate-last` to see available heads and reasons for disabled options. Make your choice, then run `puzuo check` again.

To preview the first line of your validation set:

```bash
puzuo check recipes/example/model.yaml --split validation --line 1
```

### Step 2 · Train

```bash
puzuo train recipes/example/model.yaml
```

Training prepares the data and prints the absolute path to the new version. The commands below use the first version, `outputs/review/v1`. For a later run, use the version printed by training. [Command manual](commands.md)

### Step 3 · Evaluate

```bash
puzuo evaluate outputs/review/v1 --output outputs/review/v1/reports/validation.json
```

This evaluates the saved validation split and writes the report used by `runs show`. For per-question results, add `--predictions outputs/review/v1/reports/predictions.jsonl` to the same invocation. If your run only has training data, pass a separate labeled file with `--data holdout.jsonl`. You can go straight to export when you only need the deployed model.

### Step 4 · Export

```bash
puzuo export outputs/review/v1 --verify --bundle --sample recipes/example/request.json
```

The default export merges the LoRA adapter into the backbone and saves it with the scoring head in `outputs/review/v1/export/`. `--verify` compares checkpoint and reloaded predictions on validation data for each task. `--bundle` adds a model card, dependency list and the example supplied with `--sample`. See [delivery files](artifacts.md#files-to-deliver-after-verification) for the reports.

If you only have a training split, omit `--verify`. With a calibration split, export fits temperatures for the selected checkpoint. To reuse the report from step 3, add `--evaluation outputs/review/v1/reports/validation.json`. The checkpoint, deployment policy and calibration data must match. Use `--uncalibrated` for unit temperatures.

### Step 5 · Infer

![Illustration of the three result types: a review probability, a selected action, and an expected priority level.](../../.github/assets/puzuo-inference.svg)

```bash
puzuo infer --model outputs/review/v1/export \
  --request recipes/example/request.json
```

`--request` points to a JSON file whose content is `{"state": ..., "questions": {...}}`; **`targets` is not needed**.

Output:

```json
{
  "model": "review",
  "answers": {
    "needs_review": {"noul": 0.618, "type": "noul"},
    "next_action": {
      "choice": "review",
      "probabilities": {"process": 0.127, "return": 0.283, "review": 0.590},
      "confidence": 0.385,
      "type": "choice"
    },
    "priority": {
      "score": 1.436,
      "legend": {"0": "Low", "1": "Medium", "2": "High"},
      "probabilities": {"0": 0.200, "1": 0.164, "2": 0.636},
      "confidence": 0.154,
      "type": "score"
    }
  },
  "usage": {"input_tokens": 213, "answered_questions": 3}
}
```

The example shows rounded values from one run. Probabilities can vary with the training run. For `choice`, confidence measures the winning probability’s lead over a uniform distribution. For `score`, it measures how closely the distribution clusters around its most probable level.


---

## 7. Common errors

| Error | Cause | Fix |
| --- | --- | --- |
| `set backbone.path to your local checkpoint directory` | The weights path is still `null` | Fill in `backbone.path` |
| `unsupported backbone model_type` | Puzuo has no adapter for this checkpoint type | Use a supported checkpoint or contribute an adapter to the framework |
| `expected an unquantized backbone` | The selected training weights are quantized | Switch to an unquantized checkpoint with a supported text backbone |
| `missing LoRA target modules ...` | The checkpoint lacks layers required by the framework adapter | Verify the checkpoint family and report the missing layers if it is supported |
| `data.duplicate_split` | Two splits point to the same file or have identical content | Use genuinely independent data |
| `training.eval_steps requires data.validation` | In-training validation is enabled but no validation set is configured | Configure `data.validation` or turn off `eval_steps` |
| `candidate scoring requires a fast tokenizer` | The tokenizer is not the fast version | Use weights that ship a `tokenizer.json` |
| `render option.end after each candidate's text` | A custom candidate template missed an anchor | Render `option.end` once at the end of every candidate |
| `resume definition differs in: ...` | Weights, data, components, or training settings changed when resuming | Start a new version as suggested; do not force a resume |
| `base weights differ from the run definition` | The weight files were modified or the path changed | Point `--base` at the new location, or re-verify with `--verify-weights` |

`puzuo check recipes/example/model.yaml --json` returns structured conflict codes, related fields and missing capabilities.

---

## Next steps

- Tune training parameters or swap the scoring head → [Configuration Reference](reference.md)
- Look up the full arguments of a command → [Command Manual](commands.md)
- Write a custom template, readout, or scoring head → [Components & Extensions](components.md)
- Understand the output directory and integrate other inference runtimes → [Artifacts & Deployment](artifacts.md)
