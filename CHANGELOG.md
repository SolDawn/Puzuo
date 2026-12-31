# Changelog

## 1.0.0

Puzuo is a framework for model assembly and training. This release brings dual-encoder retrieval, image–text matching and multi-task decision models into the same YAML workflow.

### Fixes and diagnostics

- Keep PCGrad projections consistent across microbatches by tracking shared parameters and using a fixed task order. Preserve sentence boundaries during online CRF distillation.
- Set an independent regression tolerance with `export.verify.max_prediction_drift`. Show affected recipe fields in more diagnostics and list available components once per name.

### Documentation and CLI

- Add bilingual installation paths and a standalone PyPI guide. Keep the CLI focused on actionable diagnostics by filtering known TorchAO docstring and enum registration notices.

### Dependencies, offline loading and exporters

- Require Python 3.11+, PyTorch 2.13 or 2.14, TorchAO 0.18, PEFT 0.21 or 0.22 and Transformers 5.25.1–5.27. Reinstall compiled CUDA extensions when changing PyTorch versions. See the [upgrade notes](docs/en/guide.md#2-installation).
- Keep local model loading, INT8 export and Hugging Face verification offline by disabling automatic Hub kernel downloads. Explicit local attention backends remain available.
- Register native, portable and checkpoint exporters through one catalog. Select project exporters from recipes, CLI, Python and the dashboard. Verify portable logits before publishing.
- Extend HF and ONNX classification export to BERT, DistilBERT, ELECTRA, RoBERTa and XLM-R, joint anchors, MLP heads and sequential projections. Add a [TorchScript example](examples/exporter/components/exporters/traced.py).

### Training execution and encoders

- Pack shared prefixes using the resolved attention backend. Add optional Triton mask construction, memory-oriented SDPA splitting and [reproducible H100 measurements](benchmarks/README.md#training-execution--训练执行优化).
- Reuse identical text streams on an evaluation-mode encoder, estimate graph output memory and reduce frozen-feature cache reads.
- Respect padded token budgets and balance estimated work across ranks. Check training-state integrity before automatic recovery and avoid splitting batch-dependent objectives on OOM.
- Add ELECTRA and DistilBERT encoders. Reuse unchanged weight digests within a single export.

### Multimodal models, graphs and checks

- Add typed feature streams, input transforms and frozen modality encoders. Train, export and evaluate native Qwen3.5 image-text decisions, dual-tower image retrieval and cross-modal fusion. Edit image inputs and attach a PNG or JPEG in the workbench.
- Add RoPE, grouped-query attention, SwiGLU, convolution and gated fusion blocks with graph checks. Include TextCNN, GQA encoder and local/global fusion recipes.
- Train shared towers with multi-positive InfoNCE, hard negatives and pairwise contrastive losses. Compare retrieval and cross-encoder scoring on the same matching data.
- Batch similar streams on shared encoders and accelerate selective scans with optional Triton kernels. Extract a compact frozen embedding table from local safetensors, including Qwen4 MoE with its compatibility tokenizer.
- Add causal Qwen2 MoE, Qwen3-Next and Qwen3.5 MoE text adapters, plus RoBERTa and XLM-R encoders.
- Build dual towers, cross-model attention and hybrid stacks in YAML or on the assembly canvas. Validate connections and widths, share or repeat blocks, and encode individual towers from native exports.
- Breaking change. Check reports no longer include `alternatives` or `coverage.alternative_verification`. Read `conflicts` for diagnostics. Component discovery exposes `compatible`, `unavailable` and `diagnostics` without generating edits.
- Preview unsaved drafts in the workbench, distinguish direct conflicts from downstream effects and jump to the affected YAML lines. Training checks the draft before asking to save changes.
- Check training and export compatibility before allocating model weights. Report missing averaging state, insufficient checkpoint retention and unsupported adapter formats.
- Preserve scientific notation and caller-owned recipe settings across checks and overrides. Reject conflicting parent and child overrides.
- Count unique overlaps for each pair of splits and compare targets using the selected task implementation.
- Honor explicit verification and bundle overrides in the CLI, Python and workbench. Run bundled samples once and roll back export provenance if publication fails.

### Reporting, tagging and package tools

- Group repeated loss spikes in the terminal while retaining every event and reporting counts in the training summary.
- Inspect unsaved architectures with tensor widths, per-stage parameter counts, memory estimates and an SVG diagram.
- Add single-pass word tagging, independent and linear-chain CRF decoders, exact marginal probabilities and optional Viterbi decoding.
- Browse a local release index, verify pinned wheels and check installed packs for compatible upgrades.
- Add full-run Qwen3-4B stability checks and native word-tagging comparisons.

### Workbench, component packs and benchmarks

- Edit layer selection, reorder projectors and connect per-task heads and losses in the dashboard with live validation and undo.
- Build, inspect and install trusted component wheels locally with SHA-256 verification and recipe source pins.
- Add reproducible two-seed training and held-out evaluation for SMS spam, Chinese hotel sentiment and WNUT binary token detection.

### Networks, tasks and training options

- Compose intermediate layers, frozen auxiliary backbones, fusion, ordered projectors, per-task heads and losses. Export normalized embeddings and ordered sequence tags.
- Train multilabel, regression, ranking, pairwise, matching, anomaly and sequence tasks. Add weighted sources, ordered parallel preprocessing, streaming, loss feedback and online or offline distillation.
- Select LoRA projections and layers, low-bit training, adaptive or frozen adapters, independent learning rates and schedules. Install the optional `lowbit` or `deepspeed` extras only when needed.
- Launch from the GPU picker, `--gpus` or recipe devices. Add explicit FSDP2 LoRA, CPU offload, ZeRO stages 1 and 2, and recovery from complete checkpoints across worker restarts.

### Components, runs and automation

- Assemble 31 component groups from bundled implementations, local files and explicitly selected installed packages. Test contracts, snapshot resume and exported predictions with `puzuo components test`.
- Inspect a trusted recipe with `puzuo plan` in the CLI, Python or dashboard. Use the shared declarations to generate parameter forms, JSON Schema and a component index.
- Combine weighted losses, train selected parameters with `ParameterTuner` and choose a data reader, attention backend, packing policy, prefix cache and inference runtime.
- Invalidate prepared data and frozen features when their selected implementations change. Check cached artifacts with `puzuo doctor --verify-cache`.
- Compose YAML with `extends` and `--set`. Inspect the effective configuration, schema, environment, model geometry and measured performance.
- Browse, split, convert and validate datasets. Inspect calibration, per-class metrics and disagreements in the CLI and dashboard.
- Verify checkpoints, preview archival and retention, recover trashed runs, register model versions and serve batched local predictions.
- Include twenty-five focused recipes, an installable component pack and an offline benchmark runner. Start fresh runs after upgrading. The component manifests and checkpoint checksums have changed.
- Track runs, annotate versions, compare conditions and export JSON, CSV or Markdown reports with `puzuo runs`.
- Select and retain the best validation checkpoint, configure weighted metrics and early stopping, and pass `--best` to resume, evaluate or export. This version uses `puzuo-run-v12` and `puzuo-training-state-v5`. Start new runs for these formats.
- Search component and training choices with `puzuo sweep`, including preflight, seeded sampling, per-device queues, retries, recovery, ranking and export.
- Launch `puzuo dashboard` for live observability, visual recipe editing, job control, comparisons and batch prediction in Chinese and English.
- Automate the workflow through `puzuo.api`. Ship experiment and event schemas, offline tests and a browser smoke test.

### Initialization, diagnostics and export

- Create a checked `model.yaml` with `puzuo init`. The wizard detects local checkpoints, reads question types and option counts, filters compatible components and previews the recipe before saving.
- Explore component purposes, limits and recipe fragments with `puzuo components show`. Filter complete combinations with `puzuo components compatible`. Discovery reads declarations without importing project Python or loading weights.
- Report conflicting values, YAML line numbers and missing capabilities in `check` and training preflight with explicit overrides.
- Show the assembled model, live training progress and a final resource summary. Follow `logs/events.jsonl` for training, validation, checkpoints, export and failures. The existing metrics stream now includes rolling loss, gradient norm and CUDA allocation.
- Use consistent terminal summaries for `check`, `train`, `evaluate`, `export` and `runs`. Use `evaluate --json` or redirect stdout for the complete evaluation report.
- Export a standalone deployment directory with a versioned decision configuration, a separate Jinja template specialized for builtin models, one explicit answer-row table and tokenizer verification. Save training and calibration provenance beside the export.
- Resolve builtin components from the installed package. Exporting and loading embedded custom Python now require separate opt-ins.
- Declare prompt markers and pointwise display text in the recipe. New training runs store logs under `logs/` and can opt out of copying prepared views into the run.
- Validate prompt boundaries only for prefix and blocks attention, and scoring anchors only for readouts that use them. Existing prompt text is preserved.
- Resolve readouts and other implementations through the registry. A project can supply only the files it customizes. Pin installed component packs in `sources`.
- Verify exported backbone weights, including the index and each referenced shard. Keep prepared splits in the shared cache by default.

## 0.2.0

See the [v0.2.0 release notes](https://github.com/SolDawn/Puzuo/releases/tag/v0.2.0) for migration instructions and changes to exports, templates, scoring heads and validation.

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
