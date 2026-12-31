# Model composition and distributed training

[Documentation](README.md) · [Dual towers and graphs](networks.md) · [Component catalog](catalog.md) · [Configuration](reference.md) · [Commands](commands.md) · [简体中文](../zh/assembly.md)

> [Run a complete example](#run-a-complete-example) · [Targets and data](#targets-and-data) · [Tuning and optimization](#tuning-and-optimization) · [Distillation](#distillation) · [Multiple GPUs and recovery](#multiple-gpus-and-recovery)

## Run a complete example

Run these commands from the repository root. The base recipe reads `weights/Qwen3-0.6B`. To use an existing checkpoint, edit `backbone.path` in [example/model.yaml](../../recipes/example/model.yaml) or pass `--set backbone.path=/absolute/path` to commands that read the recipe. Relative paths resolve against the file that declares them.

```bash
recipe=recipes/assembly/model.yaml
puzuo plan "$recipe"
puzuo check "$recipe"
puzuo analyze "$recipe"
run=$(puzuo train "$recipe" --max-steps 2 --save-steps 1)
puzuo evaluate "$run" --split validation
puzuo export "$run"
puzuo infer --model "$run/export" --request recipes/assembly/request.json
puzuo infer --model "$run/export" --request recipes/assembly/request.json --embeddings
```

[This recipe](../../recipes/assembly/model.yaml) uses the last valid token to attend over valid positions in each of the last two blocks. It learns a weighted mixture of the pooled vectors, applies a 128-dimensional projection, RMSNorm and a residual block, then routes each question to one of three heads. LoRA updates the Q and V projections in the last two blocks. Inspect `graph` in `plan --json` for the ordered transforms and their settings. Use `analyze` for the module tree and parameter counts.

![Pool each of the last two layers, mix the vectors and project to 128 dimensions. Route binary questions to a linear head, choices to an MLP and scores to an ordinal head.](../../.github/assets/puzuo-routing.svg)

| Operation | Field | Behavior |
| --- | --- | --- |
| Select layers | `features.layers: [-1, -2]` | Zero-based block indices. Negative indices count from the end. Resolved indices must be distinct. Custom backbones implement `forward_layers`. |
| Pool tokens | `readout` | `question-mean`, `question-last`, `question-max`, `weighted-mean` and `attention-pooling` return one vector per question. Positional weights increase from one and ignore padding. |
| Combine features | `features.fusion` | `mean`, `weighted-sum` and `attention` preserve width. `concat` joins vectors in order and increases downstream parameter counts. |
| Add a backbone | `features.backbones: [../../weights/second]` | Frozen auxiliary models contribute their final block. They share token IDs and attention mode with the main model. Linear projections align different widths. Exports include their weights. |
| Stack transforms | `projector` | Entries run in order. Repeated layers have separate parameters. Choose from `linear`, `rmsnorm`, `layernorm`, `activation`, `dropout` and `residual`. |
| Route by task | `heads`, `task_losses` | Provide one head for every enabled type and use listwise question readout. Omit `heads` for a shared `head`. Task objectives replace the primary term and retain global auxiliary losses. |

Frozen runs can cache pooled features while training fusion, projectors and heads. Each auxiliary model increases per-device memory and export size. `DecisionModel.embed(request)` returns projected vectors by question ID. Pass `normalize=False` to disable L2 normalization. Candidate readouts return vectors by option ID. Keep the prompt template consistent when comparing embeddings.

## Targets and data

The [mixed decision recipe](../../recipes/mixed-decisions/model.yaml) trains multilabel, regression and ranking heads together. Its [records](../../recipes/mixed-decisions/train.jsonl) show each target format. Default types remain `noul`, `choice` and `score`.

| Type | Target per question | Interpretation |
| --- | --- | --- |
| `choice` | One option ID or a list of acceptable IDs | Any listed answer counts as correct. |
| `multilabel` | Independent label IDs, including `[]` | Sigmoid with a 0.5 threshold, F1 and Hamming loss. |
| `regression` | A finite number, with units described in `criteria` | Scalar prediction, MSE or Huber loss, MAE and RMSE. |
| `ranking` | One relevant ID or a list, leaving at least one negative | Pairwise relevance, MRR and NDCG. Order within the list is ignored. |
| `pairwise` | One winning ID from two options | Pairwise preference. |
| `matching`, `anomaly` | Boolean, with a criterion string | Match and anomaly decisions. |
| `sequence` | One tag per position | Ordered token classifications and probability distributions. |

The [sequence recipe](../../recipes/sequence/model.yaml) uses `data.processors: [token-labels]` with `tokens`, a `labels` description map and aligned `tags`. It expands each position into a question with full context. Measure token use before applying this to long sequences. Supervised contrastive training finds peers with the same task and target ID within each local microbatch. Examples without a positive peer contribute only to the primary loss. The `contrastive` and `triplet` losses operate on candidate scores within one question.

```bash
run=$(puzuo train recipes/sequence/model.yaml)
puzuo export "$run"
puzuo infer --model "$run/export" --request recipes/sequence/request.json --sequence
```

### Encode a sentence once

The [word-level recipe](../../recipes/sequence/native.yaml) accepts the same JSONL. Each supplied word is tokenized separately, then a single bidirectional pass over the concatenated pieces produces a vector at each final subword. Batch size counts sentences. Loss is normalized by valid words. Split overlong inputs at sentence boundaries. Tag IDs must match `decoder.tags`, which fixes class order. Descriptions are excluded from the input.

- `decoder: {name: independent, tags: [O, PER, LOC]}` classifies each position independently.
- `decoder: {name: crf, tags: [O, PER, LOC]}` learns start, end and transition scores using sequence likelihood. Use a shared head and `loss: nll`. Evaluation and default inference choose the highest marginal probability at each position. To select the highest-scoring path for a sentence, pass `decoding="viterbi"`. Probabilities remain word marginals. The model learns transitions without hard BIO constraints.

For imbalanced data try `loss: {name: class-balanced, counts: [900, 60, 40], beta: 0.9999}` with independent decoding. Replace the illustrative counts with word frequencies from the training split in `decoder.tags` order. See the [held-out comparison](../../benchmarks/README.md).

```bash
run=$(puzuo train recipes/sequence/native.yaml)
puzuo export "$run"
puzuo infer --model "$run/export" --request recipes/sequence/request.json --sequence
```

```python
from puzuo.api import load_model

model = load_model("outputs/native-sequence/v1/export")
result = model.tag(["Mina", "visits", "Cairo"], decoding="viterbi")
print(result["tags"], result["probabilities"])
```

Decoder factories under `components/decoders/` implement `build(size, options)`. Return a PyTorch module mapping contiguous word emissions `[N, K]` and sentence lengths to scores of the same shape. With `structured = True`, implement `nll(emissions, targets, lengths)` returning N additive loss terms. Optional `best_path(emissions)` returns tag indices for one sentence.

Combine training files as follows. Validation, calibration and test splits also accept ordered lists without weights.

```yaml
data:
  train:
    - {path: main.jsonl, weight: 3}
    - {path: extra.json, source: json, weight: 1}
  preprocess_workers: 4
  sampler: online-hard
```

- Unweighted inputs concatenate in order. Setting any file weight distributes the total original record count across files in proportional integer quotas. Readers interleave and may cycle through shorter files. A record's `weight` separately scales its loss.
- Concurrent rendering preserves order. Stateful processors run sequentially. Choice shuffling, paired augmentation and preview callbacks use serial rendering to preserve seeded views.
- `curriculum` and `hard-examples` use nonnegative record `difficulty`. `online-hard` prioritizes batches by the previous epoch's observed primary losses, preserving batch counts. Recovery restores feedback. Distributed runs synchronize these observations.
- `sampler: {name: streaming, buffer_size: 512}` validates prepared data once, then streams each epoch with bounded shuffle. Resume replays and skips consumed batches. Use independent questions, a trainable backbone, `training.workers: 0` and no prefix packing. JSON array readers, deduplication and validation may still scale with dataset size.

## Tuning and optimization

```yaml
tuner:
  name: lora
  target_modules: [q_proj, k_proj, v_proj]
  exclude_modules: [k_proj]
  layers: {last: 4}
  rank: 8
  rank_pattern: {q_proj: 16}
  alpha_pattern: {v_proj: 32}
  lr_pattern: {q_proj: 8e-5}
optimizer: {name: adamw, layer_decay: 0.9}
scheduler: {name: cosine-restarts, cycles: 2, steps: 100}
```

- Use projection suffixes from the actual model. Select explicit blocks with `layers: {indices: [0, 2]}`. `modules_to_save: [embed_tokens]` updates and stores the entire module, potentially increasing checkpoint size. It cannot be combined with PiSSA.
- `lora-fa` freezes A. Specify total `steps` for `adalora`. Other update strategies include `ia3`, `vera`, `bitfit`, `norm` and `layers`. BitFit requires bias parameters.
- Keep the complete export directory for `prompt-tuning`, `prefix-tuning` and `adapter`. These require runtime updates. Virtual tokens require unpacked causal attention with SDPA or eager mode. Prefix tuning also requires full attention in each block.
- Install `pip install -e '.[lowbit]'` for low-bit training. On CUDA, combine `tuner: {name: qlora, quant_type: nf4, double_quant: true}` with `optimizer: adamw8bit`. QLoRA requires default initialization. Allow extra memory and disk space for dense merge and export.
- Optimizers include `adafactor`, `lion`, `muon` and `galore`. Schedules include `polynomial`, `wsd`, `onecycle`, `multistage` and `plateau`. Plateau requires validation data and updates on validation. Set the full schedule length before a short run that will be resumed.

## Distillation

```yaml
distillation:
  name: kl
  teachers:
    - {path: ../../outputs/teacher-a/v1/export, weight: 2}
    - {path: ../../outputs/teacher-b/v1/export, weight: 1}
  temperature: 2.0
  weight: 0.4
  hidden_weight: 0.1
  cache: true
```

Use local Puzuo exports with matching vocabulary IDs, layout, scoring positions and answer codes. The weighted mean of teacher losses mixes with supervised loss. Hidden supervision requires matching pooled feature shapes. Cache hits skip teacher forward passes. Run `puzuo doctor --verify-cache` to inspect cached tensors.

For offline distillation, omit `teachers` and add `teacher_logits` by question ID to each training record, for example `{"q1":{"accept":1.8,"reject":-0.4}}`. Use option IDs when shuffling choices. Add `teacher_hidden` for hidden supervision. Use offline signals when training on frozen features.

## Multiple GPUs and recovery

```bash
puzuo train recipes/assembly/model.yaml --gpus 0,1 --save-steps 1 --max-restarts 1
puzuo train recipes/multi-gpu/model.yaml --gpus auto
```

GPU indices refer to visible devices. With `CUDA_VISIBLE_DEVICES=3,6`, indices `0,1` select physical devices 3 and 6. `auto` selects all visible devices. Use the dashboard picker or Python's `train(recipe, gpus=[0, 1])`. Omit `--gpus` when invoking `torchrun` yourself.

```yaml
distributed:
  devices: [0, 1]
  strategy: fsdp
  cpu_offload: true
```

Multi-GPU full tuning defaults to FSDP2 when supported. Standard LoRA and head-only training default to DDP. Compatible LoRA variants can explicitly opt into FSDP2. CPU offload uses host memory and additional transfers. Install `pip install -e '.[deepspeed]'` to use `distributed: {devices: [0, 1], strategy: deepspeed, zero_stage: 2}` with ZeRO stages 1, 2 or 3 (disable gradient checkpointing for stage 3). Keep the same device count, strategy, data and dependencies when resuming with `puzuo train --resume RUN --gpus 0,1`.

`analyze` uses recipe devices to estimate per-rank memory, activations and effective batch size. It reports CPU shards separately. Measure initialization peaks, communication buffers, teachers, fragmentation and I/O on your target hardware with `profile`.

For multiple hosts use shared paths and output storage. On each host, substitute the rank, reachable address and a unique job ID. Use the same job ID and local GPU count on all hosts.

```bash
puzuo train recipes/assembly/model.yaml --nodes 2 --node-rank 0 \
  --master-addr train-host-0 --master-port 29500 --gpus 0,1 \
  --run-id review-001 --max-restarts 2 --save-steps 1
```

Use `--node-rank 1` on the second host. On restart Puzuo looks for the latest complete training state from that job and resumes into a new run version. Keep at least one resumable checkpoint. Without one, the job starts from its original inputs. Recovery requires available hosts and a working rendezvous service. Verify networking and shared storage across your physical hosts before relying on recovery.
