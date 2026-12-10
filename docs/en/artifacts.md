# Training Artifacts and Deployment

[Guide](guide.md) · [Configuration](reference.md) · [Command Manual](commands.md)

Recipes under `recipes/` default to `outputs/<name>/` next to the `recipes/` directory. For recipes elsewhere, the default is `../outputs/<name>/` relative to the recipe directory. Set `output` in `model.yaml` to use a different location. Passing a recipe directory or its `model.yaml` selects the same location.

```text
outputs/order-review/v1/
├── logs/
│   ├── train.log
│   └── metrics.jsonl
├── run.yaml
├── components/
├── prepared/                            # With data.snapshot_prepared: true
├── checkpoints/
│   └── step-00000500/
│       ├── adapter_config.json
│       ├── adapter_model.safetensors
│       ├── decision_head.safetensors
│       └── training_state.pt
├── provenance/
│   └── export.json
└── export/                              # Created by automatic merge or export
```

The tree shows a LoRA checkpoint. Single-GPU and DDP full tuning write the FP32 decoder to `backbone.safetensors`. FSDP writes model and, for resumable checkpoints, optimizer shards under `checkpoints/step-*/shards/`. All ranks publish one checkpoint on a shared filesystem. Resume with the original rank count. A single CPU or GPU can read the model shards for evaluation or standalone export. Head-only checkpoints store the head, and the run records the frozen backbone by content fingerprint. Evaluation, resume and export use the same commands for all three modes.

A PiSSA run also contains `pissa-initial.safetensors` with the initial A/B factors and each layer’s scale. Each checkpoint verifies that file against `pissa-initial.sha256`. Evaluation, resume and export reconstruct the residual from the original base weights and those factors. The raw checkpoint adapter expects that residual. For deployment from the original base, use Puzuo’s merged export. Move the whole version directory when relocating a run. A resumed version gets its own copy of the factors. The final `export/` is standalone. The `pissa_setup_seconds` field in `training_summary` measures initialization or restore time. `pissa_stage_seconds` breaks this down into projection copies, PEFT initialization, factor extraction and I/O, residual reconstruction, adapter installation and checksum. Residual reconstruction runs in bounded FP32 tiles on the device holding the weights. Evaluation reports include the selected `lora_options`.

The version directory’s `run.yaml` is a run snapshot with weight and data fingerprints. Use `puzuo train --resume outputs/order-review/v1` to continue the run, or edit the original recipe to start a new experiment.

An interactive terminal shows completed and total optimizer steps, loss, learning rates by parameter group, questions and forward tokens per second, and ETA on one line. Redirecting stderr or submitting a batch job produces one line per log interval. Rank zero reports the global counters in distributed training.

| File | Contents |
| --- | --- |
| `logs/train.log` | Text log starting at training model load, including the training settings summary, validation results, checkpoint paths and automatic export result |
| `logs/metrics.jsonl` | One JSON object per line with a UTC timestamp and global optimizer step, for comparing runs or plotting curves |

A `train` event records the current optimizer step’s loss, the learning rates used by group (for example `lora_A`, `lora_B` and `head` for LoRA+), cumulative question count, and forward tokens. Each version records its first and last completed steps and every `training.logging_steps` steps. Throughput and ETA use the wall time since this version started stepping. Resuming continues global steps and counters and measures elapsed time and throughput for the new version.

With `training.eval_steps` enabled, each validation adds a `validation` event with the actual choice strategy and metrics grouped by question type. Separate reports from `evaluate --output` go to the requested path.

A run saves the selected head's Python source and assets in `components/`. Evaluation, resume and export use this snapshot and verify its fingerprint. The run definition embeds the template, labels and backbone settings derived from framework code. Resume, evaluation and export verify the saved backbone settings against the installed adapter.

Use `puzuo runs list` from the project root to find versions and `puzuo runs show outputs/order-review/v1` to inspect their saved artifacts.

### Compatibility across versions

- **Shared cache.** Fresh training automatically prepares a new entry when the tokenizer, recipe, preparation code or relevant dependency fingerprint changes. Set `data.snapshot_prepared` to keep the prepared splits with the run.
- **Training checkpoints.** Resume checks the recorded package versions and a fingerprint of the training code. Use the original training environment if either changes. Evaluation and export check the saved formats, matching base weights, and the recorded adapter and extensions.
- **Standalone exports.** Inference checks the saved configuration, component code and backbone requirements. Keep the exporting environment with important models. If a later release rejects an artifact format, load or export it with the matching Puzuo release and environment.

The final `training_summary` separates preparation, model setup, frozen feature preparation, batching, optimizer steps, validation, checkpoint writes, and optional export. It includes total wall time and `by_task` counts and mean unweighted losses over the training views processed by this run. Pointwise views are counted under the original question type.

Scheduled multi-GPU validation divides batches among workers, gathers results in chunks, and computes one report in dataset order. It gathers on the CPU when Gloo is available. With FSDP and the `balanced` or `speed` preset, intermediate checkpoints can write in the background when there is enough RAM and training time between saves to overlap the write. Training waits for one pending save at most, and publishes checkpoints only after the complete write. The final checkpoint completes before training exits or starts automatic export. `checkpoint_seconds` measures the time training spent staging, saving synchronously, or waiting for a write.

## Checkpoints

```yaml
training:
  save_steps: 500
  save_total_limit: 1
  export_on_finish: false
```

Checkpoints are saved at the configured optimizer-step interval and when training finishes successfully. If the final step falls on the interval, it is saved once. The oldest checkpoint in the current run is pruned after the new one has been fully saved. Keep three with `save_total_limit: 3`.

Set `save_steps: null` to save a resumable checkpoint only at the end. Set `save_total_limit: 0` to save only the final model weights for testing or export. Resuming requires `training_state.pt`.

```bash
puzuo train --resume outputs/order-review/v1 --max-steps 1200
puzuo evaluate outputs/order-review/v1 --split test
puzuo export outputs/order-review/v1 --device cpu
```

These commands select the latest checkpoint when given the run directory. Pass a path such as `outputs/order-review/v1/checkpoints/step-00000500` to select an exact step. Resuming creates a new run version. `--max-steps` includes completed optimizer steps. Tests print metrics by default. Use `--output` for a summary file and `--predictions` for per-question results.

## Merge and deployment

Set `training.export_on_finish: true` to write `vN/export/` from the final checkpoint after successful training. You can also run `puzuo export` later and choose the destination with `--output`. A failed merge can be retried from the saved checkpoint.

A default export contains the backbone weights, tokenizer, scoring head, `prompt.jinja`, `decision_config.json`, and `integrity.json`. Copy the export alone for serving. Keep the adjacent `provenance/<export-name>.json` with the run for reproducibility. Each export has its own provenance record, including INT8 exports. The export preserves the recipe’s attention mode, template and scoring positions. Inference defaults to SDPA. An explicit `--attention-backend` must support the saved attention mode. Exports from composite Gemma 3 and Qwen3.5 checkpoints store the text backbone.

Merging LoRA into a BF16 backbone rounds the updated weights to BF16. Option probabilities can shift slightly compared with checkpoint evaluation, and two closely scored options can exchange ranks.

`decision_config.json` describes the deployed backbone, question types, scoring head, ordered answer rows, rendering contract, and temperatures. [Deployment JSON schema](../../puzuo/schemas/decision.schema.json)

Serving frameworks can use `format_id: "puzuo-decision-v1"` to recognize the Puzuo deployment format and select its parser. The `name` comes from the training recipe and is returned as `model` in inference responses. When upgrading the deployment format, export again from the training checkpoint.

Every answer code is stored once in `head.rows`. Each task reads an ordered range (`start` and `count`) or explicit `indices` from that table. A bundled prompt is exported with the chosen backbone and scoring layout already resolved. The export fixes the choice policy, so changing it requires a new export.

`provenance/<export-name>.json` records checkpoint identity, training and component settings, dependency fingerprints and calibration method and source. `integrity.json` verifies the tokenizer, template, configuration, head, and backbone weights. It covers the single weights file or the shard index and every referenced shard. Put experiment launch scripts, scheduler logs and comparisons under `experiments/<name>/` and keep framework-owned logs under the run's `logs/`.

By default the export records `head.type` and `head.implementation_sha256`. Puzuo looks up that name in the serving project's `components/`, or in the package's defaults when the project has no component directory, and checks the fingerprint. To carry the selected head's source with the export, use `--include-component-code` or set `training.export_include_component_code: true` for automatic export. Load an export with attached source using `infer --trust-export-code`, `evaluate --trust-export-code`, or `DecisionModel(..., trust_export_code=True)` only when you trust its source. External runtimes need an equivalent inference implementation for the exported head type.

```bash
puzuo infer --model outputs/order-review/v1/export --request ./request.json --device cpu
```

### INT8 export

```bash
puzuo export outputs/review/v1 --quantization int8
puzuo infer --model outputs/review/v1/export-int8 --request recipes/example/request.json
```

INT8 export accepts LoRA checkpoints (including PiSSA), head-only checkpoints, and full-tuning checkpoints from a single process or FSDP. The exporter checks the quantization dependencies before loading model weights.

Puzuo restores the backbone and merges any adapter before storing eligible linear weights as symmetric per-output-channel INT8 tensors using the Transformers torchao safetensors format. Embeddings, normalization layers and the separate scoring head keep their original precision. Fused expert weights may also remain in their original format. The exported configuration selects INT8 automatically when loaded. For FSDP full-tuning checkpoints, the exporter restores the FP32 backbone from the shards on CPU and quantizes on the selected device. Allow host memory for the complete FP32 backbone. Weight-only quantization reduces weight storage and resident memory. Measure inference latency on the target device.

With a calibration split, export fits temperatures using the quantized backbone. Passing `--evaluation` explicitly reuses the supplied checkpoint report’s temperatures. To measure quantization alone, export both versions from the same checkpoint with identical temperatures and compare their answers on a separate validation split.

Use `puzuo evaluate EXPORT --data validation.jsonl --compare EXPORT_INT8` to evaluate and compare standalone exports. The report records weight size and peak CUDA allocations alongside the metrics. With different saved temperatures, the comparison reflects each artifact's final behavior.

## Prepared splits and shared cache

Runs keep prepared views in the shared cache by default (`data.snapshot_prepared: false`). After eviction, resume, evaluation, and calibration can rebuild them from the original JSONL, matching weights, and recorded preparation environment.

Set `data.snapshot_prepared: true` to save `prepared/<split>.jsonl` with the run. When preparation differs between training and evaluation, `prepared/train-evaluation.jsonl` holds the evaluation view. Snapshot runs can use these files after the original JSONL moves or the cache is pruned.

Start a new experiment with `puzuo train`. It reads each source JSONL file and looks up its contents and effective preparation settings in the shared cache. The table assumes the previous entries are still cached and everything else stays the same. Even when a change calls for rebuilding a split, Puzuo can reuse a matching entry from another experiment.

| What changed in this experiment? | Which splits can be reused? |
| --- | --- |
| Learning rate, batch size, epoch count, or LoRA rank | All splits |
| Switching from `linear` to `mlp` with the same whole-question readout | All splits if the answer row count and label token IDs used for head initialization stay the same |
| Moving a JSONL file and updating its path, or editing only the validation file | Files with identical bytes can be reused. Editing only the validation file rebuilds only that split |
| Switching backbone checkpoints | Changing only the weights allows reuse if `config.json` and the tokenizer files are identical. A change to the backbone configuration or tokenizer files rebuilds all splits |
| Editing the prompt template body, label contents, enabled question types, readout, attention mode, or prompt token limit | All splits are rebuilt because these settings contribute to model inputs or scoring positions |
| Changing the choice strategy or data seed | Reuse follows the settings used for each training or evaluation view. Changing only the training strategy leaves validation and test reusable if the evaluation strategy stays the same. `data.seed` defaults to `training.seed`, so changing the effective data seed rebuilds all splits |

Cache entries also identify the preparation code and relevant dependency versions, including `tokenizers`. When an upgrade changes this fingerprint, the next fresh training run looks up data under the new fingerprint.

By default the prepared split cache lives at `${XDG_CACHE_HOME:-~/.cache}/puzuo/prepared/`. Setting `PUZUO_CACHE` places it under `$PUZUO_CACHE/prepared/`. On a filesystem that supports hard links, several runs and the cache can share one split’s disk space. When enabled, snapshots copy the files across filesystems or when hard links are unavailable. Treat prepared files as read-only. `runs show` reports the logical size of each saved view. `cache size` and `cache prune` operate on shared entries across projects. Pruning leaves snapshotted splits readable. The next fresh training run rebuilds missing entries from the source JSONL. Disk space occupied by a hard-linked file is released when its last link is removed.

Head-only training stores FP32 readouts under `features/` alongside the prepared cache. Training and scheduled validation use separate entries. On one host, compatible GPU workers split an uncached extraction by whole batches and publish one complete cache entry. When you switch heads, a cache hit supplies the features, targets and option mappings for that split. Batches skip the backbone forward pass and avoid reading and padding prompt tokens. The final `training_summary` records cache hits by split, total feature preparation time, effective backend, recomputed and shared-prefix microbatches, throughput and peak allocated GPU bytes by rank.
