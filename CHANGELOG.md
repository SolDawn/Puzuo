# Changelog

## 0.2.0

### Upgrading from 0.1.0

- Deployments use `format_id: "puzuo-decision-v1"`. Generate a fresh export from a compatible run or checkpoint. Keep the original environment for older runs that depend on removed interfaces.
- Custom templates use the documented Jinja context. Configure prompt markers in `model.yaml`. Select core readouts in the recipe and put heads, templates, and labels in the project root's `components/`.

### Changes

- Split deployable assets in `export/` from training and calibration provenance. Store answer rows once, export the prompt separately, and verify tokenizer files, the backbone weight index and shards, and the scoring-head weights.
- Use one registration interface for all heads. Save the selected implementation with the training run and record its fingerprint in the export. Python source can be attached explicitly and requires an explicit trust decision at load time.
- Validate material boundaries for prefix and blocks attention and scoring anchors for readouts that use them. Omit unused standalone candidate markers from supported exported option loops and keep them for `candidate-last`.
- Store logs in `logs/` and keep prepared splits in the shared cache by default. Set `data.snapshot_prepared: true` to save a copy with the run.
- Use Python 3.10-compatible metadata access when checking installed head extensions.

## 0.1.0

Puzuo's first official release provides a complete workflow for assembling, training, evaluating, and exporting text decision models from labeled JSONL. One model can answer yes/no questions (`noul`), choose an option (`choice`), and predict an ordered level (`score`).

### Model recipes and components

- Assemble a model in `model.yaml` by choosing its backbone, attention mode, question types, template, answer labels, readout, and scoring head. Customize templates, label tables, readouts, and heads in the project `components/` directory and select them by name. The built-in answer labels use `standard`.
- Choose `independent` for one question per prompt or `joint` for multiple questions about the same material. The built-in readouts are `question-mean`, `question-last`, `candidate-last`, and `question-anchor`. Use `puzuo check` to validate the combination and preview scoring positions before training.

### Scoring heads

- Choose `linear`, `mlp`, `cosine`, or `gated-mixture` for whole-question classification, `candidate-linear`, `candidate-mlp`, or `candidate-set` for per-candidate scoring, and `ordinal` for ordered score levels. Heads can use each question's valid option count in training and inference.

### Backbones

- Puzuo recognizes Qwen2/2.5, Qwen3 dense, and Qwen3.5 text checkpoints from their configurations. Decoder backbones support `causal`, `prefix`, `blocks`, and `bidirectional` attention, subject to the recipe's layout and readout.
- Llama 3.x text checkpoints can use the bundled independent and joint templates with the existing readouts and heads. Both templates select their scoring token from the Jinja header and use the Instruct tokenizer's chat format. Llama supports shared-prefix training for independent questions and cross-chunk KV reuse for causal joint inference.
- Add Mistral, Phi-3/Phi-4 text, Gemma 3 text, Qwen3 MoE and BERT. The bundled templates define scoring anchors for the corresponding tokenizers. BERT defaults to prefix attention for independent questions and supports joint questions with a plain-text prompt.
- Preserve checkpoint sliding windows in causal mode. For models with sliding windows, use `prefix` or `blocks` for shared-prefix training.

### Training strategies and acceleration

- Distribute scheduled validation across GPU workers, estimate CUDA microbatch limits from the selected preset, and record the chosen batch settings for resume.
- Skip padding in supported bidirectional joint training, balance multi-GPU batches by estimated work, and split uncached Head feature extraction across compatible GPUs on one host.
- Gather layer-sharded FSDP transformer parameters in BF16 when the training preset enables it, batch activation recomputation decisions across ranks, and report peak GPU allocations per rank.
- Weight training losses by original question type and report per-type counts, mean losses, and end-to-end timings.
- Evaluate standalone exports against labeled JSONL, compare two exports on the same data, and report confidence coverage and error rates.
- Choose which weights to train with `training.trainable` (`all`, `backbone`, or `head`). Choose LoRA or full updates for a trainable backbone. Head-only experiments can share cached readout features when the backbone, data, and feature settings match. Cache-hit batches read supervision alongside the features and skip prompt-token collation.
- Configure LoRA+ learning rates, DoRA magnitude updates, rsLoRA scaling, and PiSSA initialization. PiSSA uses PEFT’s public APIs and saves the initial factors for resume and export. PiSSA reconstructs residual weights in blocks on the weight device.
- Select `training.optimize_for` (`memory`, `balanced`, or `speed`) to tune batching, mixed precision, attention, and activation recomputation. Shared-prefix training now supports the default `question-mean` readout and weighs prefix reuse against padding for each batch.

### Multi-GPU training and checkpoints

- The balanced and speed presets can overlap intermediate FSDP checkpoint writes with training when host memory and time between saves allow it.
- Multi-GPU full tuning under `torchrun` defaults to FSDP2, sharding weights, gradients, and AdamW state. Full tuning on CUDA checks the minimum memory needed for persistent state before loading the weights.
- Resume a sharded training checkpoint with the same number of GPU workers and access to the shared training directory. Evaluate or export the checkpoint from a single process. [Checkpoint layout](docs/en/artifacts.md)

### Evaluation and export

- Export a standalone model with its tokenizer and scoring head for loading through `puzuo infer` or the Python API. Evaluate a recorded split or a new labeled JSONL file and optionally save per-question predictions. Pass an evaluation report to export to reuse its temperatures, or let export fit them from the run's calibration split.
- Export a smaller standalone model with `puzuo export --quantization int8`. Backbone linear weights use INT8, scoring heads retain their precision, and export can fit temperatures on the quantized model with the recorded calibration split. FSDP exports restore full weights directly from the training shards on CPU before quantization. [Export options](docs/en/artifacts.md)

### Runtime and diagnostics

- Verify pinned and latest supported training dependencies in CI, including the packaged example workflow. Support the Transformers cache rollback contract and the newer Qwen3.5 kernel dispatch.
- Distinguish missing dependencies from model shape conflicts, explain why suggested recipe edits could not be verified, and guide inference users to the export directory.
- Release dynamically loaded component packages when their cached and live instances are gone.

### Experiment workflow

- Recipe checks replay suggested YAML edits with the same scope and inputs. When multiple verified alternatives exist, the smallest edits appear first.
- The bundled example recipe runs after downloading its checkpoint to the documented directory. Copy the recipe and adjust its relative paths when starting a separate project. Use `puzuo components init` to copy bundled components for customization.
- Training can reuse tokenized splits from the shared cache. Each training version saves its component sources, prepared splits, and checkpoints. With matching base weights and runtime, recorded-split evaluation, calibrated export, and snapshot resume can use these files after moving the source data or clearing the shared cache.
- Frozen-feature caches use batched reads and writes. Set `PUZUO_CACHE` to choose the cache directory. Training records effective optimization settings, throughput, memory, and PiSSA stage timings. `puzuo runs show` displays the latest recorded loss and throughput.
- Install from source with `pip install -e .` for the `puzuo` CLI and Python package. Contributors can use `pip install -e '.[dev]'` to add development tools.
- Recipes under `recipes/` write versioned runs to the project root's `outputs/<name>/vN/`. Track optimizer progress in the terminal and compare training and validation in each version’s `metrics.jsonl`. Use `training.export_on_finish: true` or `puzuo export outputs/review/v1` to create `outputs/review/v1/export/`.
- Train and serve multiple questions about one material in a single forward pass per chunk with `question_layout: joint`. All built-in text backbones support joint scoring with the default `backbone.attention: bidirectional`. Decoders can also use `backbone.attention: causal`. Independent and joint templates declare their scoring token with `score_anchor` and place it with `question.set_score_anchor()`.
- Organize templates under `templates/independent/` and `templates/joint/`. Each layout ships one template with the same public name. Independent prompts use the same question body for all three readouts and add the final anchor only with `question-last`. Use `components new template NAME --layout joint` to create a joint template.

[Example recipe](recipes/example/model.yaml) · [Getting started](docs/en/guide.md) · [中文指南](docs/zh/guide.md)
