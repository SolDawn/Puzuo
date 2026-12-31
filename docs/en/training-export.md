# Training plans and export checks

[Documentation](README.md) · [Recipes](../../recipes/README.md) · [Component catalog](catalog.md) · [Configuration](reference.md) · [Commands](commands.md) · [简体中文](../zh/training-export.md)

> [Planning and recovery](#planning-and-recovery) · [Check training performance](#check-training-performance) · [Training controls](#training-controls) · [Routing and shared weights](#routing-and-shared-weights) · [Supported artifacts](#supported-artifacts)

Start with the [base recipe](../../recipes/example/model.yaml). Merge these fields into the existing `training` and `export` sections. Keep the local backbone and separate training and validation splits.

```yaml
training:
  strategy: auto
  objective: balanced
  memory_utilization: 0.90
  oom_retries: 2
  save_steps: 100
  save_total_limit: 3
  eval_steps: 100
export:
  bundle: true
  verify:
    enabled: true
    split: validation
    min_agreement: 0.99
    max_f1_drop: 0.01
    max_probability_drift: 0.05
```

Run from the repository root. If you edited another recipe, change both the recipe and request paths.

```bash
recipe=recipes/example/model.yaml
puzuo analyze "$recipe" --json
run=$(puzuo train "$recipe")
puzuo export "$run" --sample recipes/example/request.json
```

The recipe enables verification and packaging. You can also turn them on at export time with `--verify --bundle`. The bundle stores the supplied sample request and response, so only use shareable data. Set `export.on_finish: true` for automatic export and skip the manual export command in that case.

## Planning and recovery

`training.strategy: auto` checks device and component support for variable-length attention, BF16, prefix sharing, frozen features, bucketing and recomputation. Explicit settings take priority. Actual memory use can exceed the `memory_utilization` target. Inspect `reports/planning.json` for the chosen settings. Use `distributed.devices` or `--gpus` to launch multiple ranks.

On a new single-device run, set `plan_trials` to 1–6 to measure candidates. Each trial runs for `plan_steps` steps, three by default. Allow for extra startup and compilation time. Use the [tuning commands](commands.md#analyze--profile--tune) to compare learning rates separately.

| `objective` | How trials are ranked |
| --- | --- |
| `balanced` | Consider both throughput and memory use |
| `speed` | Favor throughput |
| `memory`, `stable` | Favor low peaks. `stable` also uses more conservative automatic batch sizes |
| `quality` | Compare final short-run training loss. Confirm quality on independent validation data |

- Set `prefetch_factor` with positive `workers` and adjust `bucket_window` for length sorting. Enabling `compile` uses `torch.compile` with dynamic shapes. Account for compilation overhead when benchmarking. Compilation, dynamic task optimization, EMA and SWA currently require a single device.
- DeepSpeed stage 3 uses FP32 master parameters and disables gradient checkpointing. Budget for full parameters during initialization, validation and checkpoint publication. The normal FSDP2 and DDP policies remain available.
- Single-device OOM recovery checks retained checkpoint files before restoring optimizer state and splits logical batches into smaller units while preserving joint questions and the saved cursor. Training stops on OOM for feedback sampling, embedding training and retrieval losses because splitting can change the training objective. A new run with no resumable state can retry from initial weights. Multi-rank launches retain elastic recovery.

## Check training performance

Start with `strategy: auto` and its default `balanced` objective. If memory is tight, try the same recipe with a one-run override. The recipe file stays unchanged.

```bash
puzuo train recipes/example/model.yaml --set training.strategy=auto --set training.objective=memory
```

### Compare the plan with the run

1. In the run directory, open `reports/planning.json`. Check the resolved `backend`, whether `shared_prefix_training` is enabled, the per-rank `batch_size` and the token budget `max_batch_tokens`. Explicit settings take priority.
2. Check the terminal's `shared prefix` line or `shared_prefix_batches` in the last entry of `logs/metrics.jsonl`. A zero count can be normal for the short base example. Check that several questions about one document share a batch and that the readout supports packing. For example, `question-mean` supports it. The `attention-pooling` readout processes questions separately.
3. Hold inputs, update count, batch size and precision fixed when comparing the metrics below. If you change the batch size, also compare questions per update and validation results.

| Summary field | Interpretation |
| --- | --- |
| `questions_per_second` | Question views per second of training, excluding validation and checkpoint saves. For short jobs also compare full command wall time. |
| `peak_allocated_bytes_by_rank` | Peak PyTorch allocation per process in bytes. Take the largest value and divide by 2³⁰ for GiB. CPU runs can report null. |
| `forward_tokens` | Prefix packing can reduce this count. Graphs count logical inputs, so reusing encoder outputs can leave the count unchanged. |

### What changes throughput and memory

- **Prefix packing**. Variable-length attention follows the resolved backend's packing rules. Dense SDPA requires fewer padded token slots without increasing the total number of attention matrix elements. When the full group fails that check, manual prefix sharing with no optimization objective or the `memory` objective can split the widest group by suffix length. This can lower both peak memory and throughput.
- **Mask construction**. With Triton on NVIDIA GPUs of compute capability 8.0 or newer, packed masks with at least 1,048,576 elements can use a fused kernel. Smaller masks and CPU workloads use PyTorch.
- **Batches and devices**. Automatic batching can widen the bucketing window for uneven lengths and preserves an explicit `bucket_window`. Ordered sampling checks the longest input in a batch against the padding budget. Unordered distributed training groups similar costs per step and balances cumulative work across ranks.
- **Graphs**. Two branches can reuse outputs from the same encoder in evaluation mode on identical inputs. Different documents of equal length still require separate encodings. See [graph execution](networks.md).

[Reproduce the four comparisons](../../benchmarks/README.md#training-execution--训练执行优化) · [Raw trials](../../benchmarks/results/execution-h100.json)

### Checkpoint recovery

Automatic recovery skips failed file checks and checkpoints without training-state checksums. The `oom_retries` limit applies across the launch. Keep the original environment when upgrading because resume checks runtime and component fingerprints. See [multiple GPUs and recovery](assembly.md#multiple-gpus-and-recovery).

## Training controls

```yaml
training:
  parameter_groups:
    backbone.layers.0-3: {trainable: false}
    backbone.layers.4-7: {start_step: 101, learning_rate: 2e-5}
    projector: {learning_rate: 2e-4, weight_decay: 0.01}
    heads.choice: {learning_rate: 1e-4}
  multi_task: pcgrad
  diagnostics: true
  ema_decay: 0.995
  swa_start: 500
callbacks:
  - {name: tracker, backend: tensorboard}
```

Use only selectors that match trainable parameters. Blocks are zero-based and optimizer steps start at one. Both ends of a range are inclusive. Diagnostics copy parameters to the CPU and record gradient norms and relative updates in `logs/events.jsonl`. Groups and diagnostics require unsharded gradients.

The default task mode is `static`. PCGrad accumulates gradients over the optimizer step and projects conflicts in a fixed task order. It uses the parameters shared by each pair of task routes, preserving gradients for their private heads. GradNorm balances gradients by relative loss changes. Uncertainty learns task log variances. These modes store task gradients and do not support distillation. EMA and SWA store FP32 averages on the host with resumable state. Export with `--average ema`, `--average swa` or `--average last:3`. The last option requires three retained checkpoints and additional host memory.

The `quality` section of `analyze` reports repeated processed inputs, split overlap, conflicting labels and class counts. Consider sampling weights when investigating repeats. Inspect validation changes alongside training loss and use `puzuo errors` to review saved predictions.

`duplicate_questions` counts occurrences after the first within each split. `cross_split_questions` counts distinct shared questions for each pair of splits. A question present in train, validation and test counts once for each of the three pairs. Puzuo compares encoded targets by option key so equivalent answers survive option reordering. `conflicts` lists up to 20 examples with split names and line numbers.

Callbacks receive `step` by default. Declare `lifecycle = True` for `start`, `step`, `validation`, `save` and `end`. The `tracker` uses rank zero and local storage. Install the SDK for tensorboard, wandb (offline), mlflow (local database) or swanlab (local mode).

## Routing and shared weights

```yaml
projector:
  - {name: residual, hidden_size: 64}
  - {share: 0, from: input, add: 0, when: [choice]}
heads:
  choice: linear
  score: linear
  noul: linear
```

Use `from` to select an earlier layer or `input`. The default is the preceding layer. Use `share` to reuse a module and `add` to sum equal-width outputs. With per-task heads, `when` selects the result for named tasks and passes through the input for others. Both paths are computed. References are zero-based and must point backwards. Every layer must contribute to the final result.

## Supported artifacts

| Format | Requirements and output |
| --- | --- |
| `merged` | Native directory. The `--quantization` options include `bf16`, `fp16` and `int8`. |
| `adapter` | Unsharded PEFT adapter, head, decision settings and base fingerprints. Requires the original base. Excludes optimizer state. Incompatible with PiSSA, averaging, verification and quantization. |
| `sharded` | Native package with a `max_shard_bytes` target of 1,000,000,000 bytes by default. A single tensor cannot be split. |
| `hf` | Adds a Transformers `AutoModelForSequenceClassification` directory at `hf/`. |
| `onnx` | Adds `onnx/model.onnx` and `onnx/interface.json`. Install with `pip install -e '.[onnx]'`. |

### Choose a portable format

HF and ONNX support single-stream text classifiers on Llama, Qwen2, Qwen3, BERT, DistilBERT, ELECTRA, RoBERTa and XLM-R. Use `question-mean`, `question-last` or joint `question-anchor` with a `linear` or `mlp` head. Sequential `linear`, `layernorm`, `rmsnorm` and `dropout` projectors are supported. Attention must match the backbone and layout. Use `merged` for multiple backbones, conditional routing, skip connections, layer fusion, sequence decoding and custom graphs. Allow extra CPU memory for conversion and reloading.

Read `interface.json` in the target subdirectory. All inputs use int64 and zero-based indices. Right-pad sequences. The classifier returns uncalibrated logits. Slice by task using `rows` and apply the temperatures from the native package before task normalization.

| Input | Shape | Meaning |
| --- | --- | --- |
| `input_ids`, `attention_mask` | [batch, tokens] | Use mask 1 for valid tokens and 0 for padding |
| `prefix_lengths` | [batch] | Required for `prefix` and `blocks`. Count the document prefix tokens in each rendered prompt |
| `anchors` | [questions, 2] | Required for `question-anchor`. Each pair gives a batch index and token position. This mode requires dynamic ONNX shapes and excludes AWQ/GPTQ |

HF uses the standard classifier for causal `question-last` with a direct bias-free linear head and a pad token. Other supported structures include a standalone `hf/modeling_puzuo.py` that needs only PyTorch and Transformers. If `requires_custom_code` is true in `interface.json`, inspect that file and confirm its origin before explicitly setting `trust_remote_code=True`. The native Puzuo package still accepts request dictionaries.

### Discover and extend formats

Run `puzuo check` before training. The workbench's Artifacts tab lists discovered formats, parameters and statically known conflicts. Exporters can apply additional checks to the resolved recipe. Defaults come from the training snapshot. A one-run override leaves the recipe intact. See [writing an exporter](components.md#write-an-exporter).

```bash
puzuo components list --kind exporters
puzuo components compatible --with exporters/hf --backbone bert
puzuo export outputs/review/v1 --format hf --verify
puzuo export outputs/review/v1 --format sharded --format-options '{"max_shard_bytes":536870912}'
```

### ONNX quantization and verification

```yaml
export:
  format: onnx
  precision: int4
  dynamic_axes: true
  exclude: ["/head/"]
  verify: true
  bundle: true
```

ONNX precision choices are `fp32`, `fp16`, `int8`, `int4`, `awq` and `gptq`. Set `export.precision` or pass `--precision` with `--format onnx`. Use `export.exclude` with ONNX node name substrings to retain original precision. INT4, AWQ and GPTQ preserve the head by default. AWQ and GPTQ require `data.calibration`. AWQ searches activation-aware channel scales before 32-weight block quantization. GPTQ uses the ONNX Runtime weight-only module. For a static batch of one set `dynamic_axes` to `false` with `sequence_length` (default 512). Oversized verification inputs fail.

Verification compares reloaded outputs to checkpoint predictions on `validation` or `test`. It checks agreement, available F1 scores and the largest absolute probability change across all options for each task. For scalar tasks, set `export.verify.max_prediction_drift` to a finite nonnegative limit in the units of the target. When omitted, the absolute prediction change uses `max_probability_drift` as its limit. Any violation cancels publication. Reports include `verification.json`, `evaluation.json` and `benchmark.json`. Timing includes evaluation and prediction file I/O. Enable `bundle` for a model card, dependency list and usage instructions. See `manifest.json` for file checksums.

During one export, the integrity record and delivery manifest can reuse SHA-256 digests of unchanged `.safetensors` weights. Independent verification reads the files again.
