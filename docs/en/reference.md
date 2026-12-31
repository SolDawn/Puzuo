# Configuration Reference

[Documentation](README.md) · [Recipes](../../recipes/README.md) · [Component catalog](catalog.md) · [Commands](commands.md) · [简体中文](../zh/reference.md)

Choose the layout, readout and heads for your tasks, then configure training and export. The tables cover common fields. See the [component catalog](catalog.md) for implementation-specific options.

The example recipe includes a YAML language server comment for editor completion and validation. When copying the recipe, update the relative path to the [model recipe schema](../../puzuo/schemas/model.schema.json).

---

## Contents

- [Top-level fields](#top-level-fields)
- [Component reference syntax](#component-reference-syntax)
- [backbone · weights](#backbone--weights)
- [Question types in the recipe](#question-types-in-the-recipe)
- [template · template](#template--template)
- [readout · readout](#readout--readout)
- [head · scoring head](#head--scoring-head)
- [data · data](#data--data)
- [training · training](#training--training)
- [attention modes](#attention-modes)
- [Answer codes](#answer-codes)

---

## Top-level fields

Use `extends` to inherit from a recipe. Relative paths resolve against the file that declares them. Unknown keys raise an error.

| Field | Required | Default | Description |
| --- | --- | --- | --- |
| `name` | No | YAML filename stem (folder name for `model.yaml`) | Model name. Used for the output directory and in inference responses. Must be a single directory name, with no `/`, `\`, or control characters |
| `backbone` | No | See below | Backbone weights and adaptation |
| `question_layout` | No | `independent` | `joint` renders one material and all its questions together |
| `types` | No | Selected by readout | Enabled question types |
| `labels` | No | `standard` | Answer-code table for the enabled question types |
| `template` | No | Selected by layout | Prompt template |
| `readout` | No | Layout dependent | `question-mean` for independent, `question-anchor` for joint |
| `head` | No | `linear` | Scoring head |
| `network` | No | None | [Multiple streams, cross-model interaction and hybrid stacks](networks.md) |
| `features` | No | Last block | Layers, auxiliary backbones and fusion |
| `projector` | No | None | Ordered transforms, [skip connections and weight sharing](training-export.md#routing-and-shared-weights) |
| `heads`, `task_losses` | No | Shared head and global loss | Route by task as in the [assembly recipe](../../recipes/assembly/model.yaml) |
| `decoder` | No | None | Decoding for [sequence labeling](assembly.md#encode-a-sentence-once) |
| `tuner`, `optimizer`, `scheduler` | No | Training settings | [Tuning and optimization](assembly.md#tuning-and-optimization) |
| `distributed` | No | Launch settings | [Device selection and parallelism](assembly.md#multiple-gpus-and-recovery) |
| `export` | No | Manual merge | [Automatic export, formats, checks and packaging](training-export.md#supported-artifacts) |
| `data` | **Yes** | — | Must contain at least `data.train` |
| `training` | No | See the table below | Training parameters |
| `output` | No | `outputs/<name>` for recipes under `recipes/` | Training output directory. [Path rules](artifacts.md) |
| `deployment.choice_strategy` | No | Derived from training | `listwise` or `pointwise` for evaluation and serving |

**Duplicate keys in YAML are an error** (including explicit keys present before a merge is expanded).

This example shows a custom recipe at `recipes/review/model.yaml` with its own data and component directory. To run with the bundled data, follow the [quick start](../../README.md#quick-start).

```yaml
name: review

backbone:
  path: ../../weights/Qwen3-0.6B
  attention: causal

types: [noul, choice, score]
labels: standard
template: independent

readout: question-mean

head:
  name: mlp
  options:
    hidden_size: 128
    dropout: 0.1

data:
  train: ../../data/order/train.jsonl
  validation: ../../data/order/validation.jsonl
  calibration: ../../data/order/calibration.jsonl
  max_prompt_tokens: 4096
  shuffle_choice: true
  choice_pair_fraction: 0.5

training:
  epochs: 3
  batch_size: 4
  gradient_accumulation: 4
  lora_rank: 16
  lora_lr: 5e-5
  head_lr: 1e-4
  eval_steps: 50
  save_steps: 100
  choice_consistency_weight: 0.1
```

---

## Joint questions

Set `question_layout: joint` on any built-in text backbone. Keep the same JSONL with `state`, ordered `questions` and per-ID `targets`.

When switching an existing recipe, remove explicit independent selections such as `template: independent` or `readout: question-last` to select the joint defaults. Select a custom joint template by its public name.

```yaml
question_layout: joint
backbone:
  path: ./weights/Qwen3.5-4B
data:
  train: ./train.jsonl
```

Each JSONL record is a separate group. Each chunk contains the material and a group of questions. The scoring head reads the hidden vector at each question marker. Loss is normalized by the number of questions. Batch sizes count chunks. Bidirectional attention lets the full-attention layers see all valid tokens in the same chunk through SDPA. On Qwen3.5, the recurrent layers still process tokens in their natural order. Select `backbone.attention: causal` for left-to-right visibility on a supported decoder.

During causal inference, consecutive chunks of the same request can reuse the backbone state for an identical prefix of token IDs. With eager or SDPA, Llama reuses the prefix for `default` and `llama3` rotary embeddings. The first chunk fills the cache. With SDPA, two short remaining question tails can share one forward pass with isolated attention and separate positions. Qwen adapters support prefix reuse with default rotary embeddings when a full-attention layer is present. Bidirectional inference computes the material in the context of each chunk’s questions. Training reads tokenized chunks from the prepared split on each epoch.

The default template and readout are `joint` and `question-anchor`. Declare `prompt.score_anchor` in the recipe and place `question.anchor` once per question. Use a marker that round-trips through the tokenizer as one token. A joint prompt needs no material separator. [Template variables](components.md#templates)

```jinja
{{ input.material }}
{% for question in questions %}
{{ question.text }}
{% for option in question.options %}{{ option.label }}. {{ option.text }}{% endfor %}
{{ question.anchor }}
{% endfor %}
```

## Component reference syntax

![Read each branch as a separate model recipe. Qwen3 with score, independent, question-last, and mlp predicts an ordered level. Qwen3 with choice, independent, candidate-last, and candidate-linear picks an option. Both use standard answer labels.](../../.github/assets/puzuo-assembly.svg)

Select components by public name. A project directory can contain only additions. `head` also accepts a mapping with `name` and parameters. See [configuration and contracts](platform.md).

Training views use `data.choice_strategy`. Validation, evaluation, calibration and exported inference share `deployment.choice_strategy`. Pointwise training defaults to pointwise deployment. Listwise and mixed (`both`) training default to listwise deployment. Set `deployment: {choice_strategy: pointwise}` to override. Metrics and predictions count each original question once.

```yaml
template: independent
head:
  name: mlp
  options:
    hidden_size: 128
```

Tasks share a template, readout and attention mode. Use `head` for a shared scorer or specify `heads` for every enabled task with a whole-question readout and listwise scoring. The per-candidate and whole-question readouts shown above require separate recipes. Both can use the same checkpoint.

---

## backbone · weights

```yaml
backbone:
  path: ../../weights/Qwen3-0.6B
  attention: causal
```

| Field | Default | Description |
| --- | --- | --- |
| `path` | `null` | Local weights directory. **Required**; when it is `null`, any command that loads the model fails |
| `attention` | Joint: `bidirectional`. Independent: `causal` for decoders, `prefix` for BERT | `causal` / `prefix` / `blocks` / `bidirectional`; must be supported by the framework adapter |

### Supported checkpoints

Puzuo reads `model_type` from `config.json` under `backbone.path`. Choose `backbone.adapter` explicitly to disambiguate. `backbone.attention` chooses visibility and the top-level `attention` selects the mask component.

| Checkpoint `model_type` | Family | Attention modes |
| --- | --- | --- |
| `llama` | Llama 3.x text | causal, prefix, blocks, bidirectional |
| `qwen2` | Qwen2 | causal, prefix, blocks, bidirectional |
| `qwen3` | Qwen3 | causal, prefix, blocks, bidirectional |
| `qwen3_5`, `qwen3_5_text` | Qwen3.5 text | causal, prefix, blocks, bidirectional |
| `qwen3_moe` | Qwen3 MoE | causal, prefix, blocks, bidirectional |
| `mistral` | Mistral | causal, prefix, blocks, bidirectional |
| `phi3` | Phi-3 / Phi-4 text | causal, prefix, blocks, bidirectional |
| `gemma3_text`, `gemma3` | Gemma 3 text | causal, prefix, blocks, bidirectional |
| `qwen2_moe`, `qwen3_next` | Qwen2 MoE and Qwen3-Next | causal |
| `qwen3_5_moe`, `qwen3_5_moe_text` | Qwen3.5 MoE text | causal |
| `roberta`, `xlm-roberta` | RoBERTa and XLM-R encoders | prefix, blocks, bidirectional |
| `token_table` | [Frozen embeddings](networks.md) for embedding streams only | causal setting, no encoder |
| `distilbert` | DistilBERT encoder | prefix, blocks, bidirectional |
| `electra` | ELECTRA encoder | prefix, blocks, bidirectional |
| `bert` | BERT encoder | prefix, blocks, bidirectional |

Qwen3.5's LoRA targets additionally include `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b` and `out_proj`. Qwen3 MoE LoRA targets attention projections. Its routed experts use fused parameters. BERT can use the default `question-mean` for classification and scoring, or `question_layout: joint` for per-question readout. Its prompt limit is the smaller of the checkpoint's position limit and `data.max_prompt_tokens`. Candidate readout and initialization from language-model output embeddings require a compatible decoder.

---

## Question types in the recipe

Set the top-level `types` field in `model.yaml` to select question types. When omitted, a candidate readout enables `choice`. A whole-question readout enables `noul`, `choice` and `score`. An explicit list must be nonempty and contain each selected type once.

```yaml
types: [noul, score]
template: independent
labels: standard
```

This recipe accepts boolean questions and ordinal scores. Another recipe can reuse the same template with a different selection. With `candidate-last`, you can omit `types`.

The answer-code table defaults to `standard` and must cover every enabled type. Its list lengths determine option limits, with exactly two codes for `noul`. [Core question types](../../components/tasks/categorical.py)

---

## template · template

`template` accepts the public name declared by a template in the component directory. Each layout defaults to its namesake template, `independent` or `joint`.

```yaml
template: independent
```

The rendered file is the complete prompt. Write role tags, visible separators, and scoring anchors in the file. Use a `{% call chat() %}` block in the file to apply the tokenizer’s chat format.

Set `prompt.score_anchor` and `prompt.material_separator` in the recipe to override the bundled defaults. `score_anchor` may be a string or a mapping keyed by `model_type` with an optional `default`. `prompt.binary_text` defines the display labels for generated pointwise binary questions. [Prompt configuration and template variables](components.md#templates)

## readout · readout

![Four readouts. Independent prompts can pool all valid tokens, read the final anchor, or read each option end. Joint prompts use one anchor per question.](../../.github/assets/puzuo-compose.svg)

```yaml
readout: question-mean
```

| Name | Scoring position | Supports shared-prefix training | Used for |
| --- | --- | --- | --- |
| `question-last` | The last token of the entire prompt | Yes | Whole-question scoring; requires `score_anchor` in the template |
| `question-anchor` | The marked token for each question in the chunk | No | Joint layout, with a template-declared `score_anchor` per question ID |
| `question-mean` | The mean representation of the prompt's valid tokens | Yes | Whole-question scoring |
| `question-max` | Maximum over valid tokens in each dimension | No | Whole-question scoring |
| `weighted-mean` | Mean with linearly increasing position weights | No | Whole-question scoring |
| `attention-pooling` | Last valid token attends to all valid positions | No | Whole-question scoring |
| `candidate-last` | The token at the end of each candidate | No | Per-candidate scoring |


Hard prerequisites for per-candidate readouts (`check` verifies each one):

- The question type can only be `choice`
- `attention` must be `causal`
- The tokenizer must be the fast version (token offsets are needed)
- The template must anchor every candidate
- The scoring head must support candidate scoring

---

## head · scoring head

```yaml
head: mlp
# or
head:
  name: mlp
  options:
    hidden_size: 128
    dropout: 0.1
```

| Name | Configurable options and defaults | Readout requirement | Description |
| --- | --- | --- | --- |
| `linear` | `bias: false` | Whole-question or per-candidate | For per-candidate scoring, uses a separate weight row per position |
| `candidate-linear` | `bias: false` | Per-candidate **only** | All candidates share one weight row; the output row count is fixed at 1 |
| `mlp` | `hidden_size: 256` (positive integer), `dropout: 0.0` (`0 ≤ x < 1`) | Whole-question only | Linear → GELU → Dropout → Linear |
| `candidate-mlp` | `hidden_size: 256`, `dropout: 0.0` | `candidate-last` | Scores each candidate with the same nonlinear network |
| `candidate-set` | `hidden_size: 256`, `dropout: 0.0` | `candidate-last` | Scores each candidate alongside the mean of the valid candidate representations |
| `cosine` | None | Whole-question readouts | Compares normalized question and answer-code vectors with a learned scale initialized at 10 and bounded between 1 and 100 |
| `gated-mixture` | `experts: 4` (integer ≥ 2) | Whole-question readouts | Uses question-dependent weights to combine expert logits |
| `ordinal` | None | Whole-question readout for the `score` branch or a score-only recipe | Predicts whether to advance to the next level, conditional on reaching the current one |

Whole-question heads work with `question-mean`, `question-last` and joint `question-anchor`. For `ordinal`, list levels from lowest to highest in each question. A question with K levels uses its first K−1 conditional thresholds and assigns the remaining probability to its last level. The head returns log probabilities to the usual categorical loss and temperature calibration. For `gated-mixture`, the final answer label supervises the experts jointly.

The three heads named `candidate-*` share their scorer across options. The `candidate-set` aggregation excludes padding. Reordering a fixed set of input vectors reorders their scores correspondingly. Reordering the prompt can also change the vectors produced by the causal backbone.

The input dimension comes from the backbone's `hidden_size`; the output dimension is determined jointly by the question type's code layout and the scoring head.

### Weight initialization

```yaml
head:
  name: linear
  options:
    initialization: token
```

| Value | Default | Description |
| --- | --- | --- |
| `random` | Yes | Random initialization |
| `token` | — | Initializes from the rows of the backbone's output embedding that correspond to the answer codes |

Prerequisites for `token` initialization: the scoring head must be a `torch.nn.Linear` (among the built-ins, only `linear` qualifies), and **every answer code must tokenize as a single token**, otherwise an error is raised.

### Whether it is updated during training

Set `training.trainable: backbone` to freeze the scoring head. Use `training.head_lr` to set the learning rate of a trainable head.

Write learning rates as unquoted numbers, for example `head_lr: 1e-4`. Puzuo also accepts `0.0001`. For tools such as PyYAML’s `safe_load`, use `1.0e-4` to avoid parsing the value as a string.

---

## data · data

The paths below are relative to the directory containing `recipes/review/model.yaml`.

```yaml
data:
  train: ../../data/order/train.jsonl
  validation: ../../data/order/validation.jsonl
  calibration: ../../data/order/calibration.jsonl
  test: ../../data/order/test.jsonl
  seed: null
  shuffle_choice: false
  choice_pair_fraction: 0.0
  evaluation_pair_fraction: 0.0
  choice_strategy: listwise
```

| Field | Default | Description |
| --- | --- | --- |
| `train` | **Required** | Training JSONL |
| `validation` | `null` | Validation set. `training.eval_steps` depends on it |
| `calibration` | `null` | Temperature calibration set. With it configured, `evaluate` fits the temperature automatically and `export` carries it automatically |
| `test` | `null` | Test set, used only by `evaluate --split test` |
| `seed` | `null` | Data-side random seed. When `null`, falls back to `training.seed` |
| `shuffle_choice` | `false` | Shuffles the option order of choice questions. Requires the question type to support `reorder` |
| `choice_pair_fraction` | `0.0` | The fraction of choice questions for which an extra reordered view is generated, used for the consistency loss. `0`–`1` |
| `evaluation_pair_fraction` | `0.0` | The fraction of reordered views generated in the evaluation set, used to measure sensitivity to option order |
| `choice_strategy` | `listwise` | `listwise` scores the whole question / `pointwise` splits it into per-candidate yes/no questions / `both` keeps both |
| `max_prompt_tokens` | `8192` | Maximum token count for the final prompt |

Constraints:

- The four splits **must not point to the same file, nor have identical content** (checked by both file identity and SHA-256)
- When `choice_strategy` is not `listwise`, an enabled question type must support pointwise, and the framework encodes its binary candidate views internally. A `types: [choice]` recipe can train, evaluate and serve pointwise choices
- `pointwise` discards the original choice questions, so it conflicts with `shuffle_choice` and reordered views; use `both` to keep the originals
- Fraction fields must be finite numbers in `0`–`1`

### Reordered views and the consistency loss

When `choice_pair_fraction > 0`, the prepare stage renders an extra prompt with a different option order for each eligible choice question and records the mapping from the original order to the new one. During training, `choice_consistency_weight > 0` penalizes the distribution difference between the two views; during evaluation, `choice_order.flip_rate` (the fraction where the winning option changes after reordering) and `mean_js` (the mean JS divergence) are reported.

---

## training · training

To compare tuning methods, change one setting at a time. This example freezes the head, initializes the adapter with PiSSA and trains it with LoRA+. Set `trainable` to `all` to update the head too. Rank-stabilized scaling works with each method. The recipe checker flags DoRA combined with PiSSA or LoRA+. These four optional fields apply only when updating backbone LoRA adapters.

```yaml
training:
  trainable: backbone
  backbone_tuning: lora
  lora_init: pissa_niter_4
  lora_lr: 5e-5
  lora_plus_lr_ratio: 8
```

Full tuning keeps FP32 parameters, gradients and both AdamW moments (about 16 bytes per updated parameter). With `torchrun` and multiple GPUs, full tuning defaults to PyTorch FSDP2 and shards these tensors across ranks. LoRA and head-only runs default to DDP. Set `training.parallelism: ddp` to replicate a full model explicitly. A single GPU uses ordinary training. Before loading full weights, Puzuo compares a lower bound for persistent state to the least available GPU memory. Allow additional room for activations, all-gathers and optimizer workspaces. FSDP loads the base on CPU before distributing it, so budget host memory for each worker.

FSDP groups native transformer blocks by the boundaries declared by the backbone. Conditional paired-view forwards and packed hybrid recurrent layers use the enclosing model’s forward pass as the gather boundary, which can need more working memory. Resume uses the original world size to preserve the batch order and per-rank random state.

PiSSA uses PEFT’s public initialization and adapter state APIs. Puzuo stores the initial A/B factors and scaling once per training version and verifies their SHA-256 when rebuilding the residual for resume, evaluation or export. The supported PEFT range is `>=0.21.0,<0.23`. CI exercises the lower and upper supported releases.

For head-only training, `backbone.path` selects the frozen weights. Point it at an earlier run’s `export/` to use a trained backbone. The first run stores indexed FP32 readout vectors in the shared cache. Changing the head, learning rate or epochs can reuse those vectors. Changing the backbone weights, data, tokenizer, template, readout implementation, attention backend, device type or execution precision invalidates the entry. After pruning, Puzuo can rebuild it from the prepared split and original backbone. A cache-only run can rebuild an evicted split from its source JSONL.

`optimize_for` applies during training. The framework selects shared prefixes when the components support them and BF16 on capable CUDA devices. With a compatible GPU and flash-attn installation, Llama, Qwen2 and dense Qwen3 can skip padding for supported causal or bidirectional attention. BERT supports this path for bidirectional attention with absolute positions. Each joint chunk keeps its own position IDs and attention boundaries. Other combinations use the usual backend. The training summary shows the backend in use.

`memory` recomputes activations. `balanced` and `speed` select recomputation using available memory, model dimensions and batch length, with a larger activation budget for `speed`. Explicit backend, BF16, prefix-sharing and checkpointing settings take precedence. When a preset enables BF16 on a layer-sharded FSDP model, transformer blocks gather BF16 parameters for computation, while gradient reduction, optimizer state and the scoring head keep their original precision. Compare validation metrics as well as elapsed time and peak memory.

When a preset is set and `batch_size` is omitted, CUDA backbone training estimates a microbatch limit from available memory, model size and input length. Short inputs can share a batch while long inputs use smaller batches. An explicit `max_batch_tokens` still caps the estimate. Automatic multi-GPU batching splits uneven batches to retain every example. If the selected limits prevent an even assignment, it uses the recipe's original batching policy. If `gradient_accumulation` is also omitted, Puzuo adjusts it to approximate the default number of examples per optimizer step. The exact number of updates can change. Resume reuses the saved batch plan. Set `batch_size` explicitly to control the microbatch limit yourself.


All default values:

| Field | Default | Description |
| --- | --- | --- |
| `seed` | `42` | Global random seed |
| `epochs` | `2` | Number of training epochs |
| `max_steps` | `null` | Cap on the total number of optimizer steps. `null` means run through the epochs |
| `batch_size` | `1` | Samples per step |
| `gradient_accumulation` | `8` | Gradient accumulation steps |
| `lora_plus_lr_ratio` | omitted | Positive finite B/A learning rate ratio for LoRA+. A uses `lora_lr` and the head uses `head_lr` |
| `lora_variant` | `standard` | `dora` trains magnitude and direction using the default initialization and a single adapter learning rate |
| `lora_init` | `default` | `pissa` uses exact SVD. `pissa_niter_4` uses four iterations of approximate SVD. The iteration count accepts any positive integer |
| `lora_scaling` | `standard` | Scale by alpha/r by default, or by alpha/√r with `rslora` |
| `lora_rank` | `16` | LoRA rank |
| `lora_alpha` | `32` | LoRA scaling |
| `lora_dropout` | `0.0` | LoRA dropout |
| `lora_lr` | `5e-5` | LoRA learning rate |
| `head_lr` | `1e-4` | Scoring head learning rate |
| `trainable` | `all` | Update the backbone and head, or choose `backbone` or `head` to train only one |
| `backbone_tuning` | `lora` | Use the top-level `tuner` field to select a strategy and parameters. See [tuning options](assembly.md). |
| `parallelism` | `auto` | Multi-GPU full tuning prefers `fsdp`. Other multi-GPU runs default to `ddp`. Set `distributed.strategy` to `ddp`, `fsdp` or `deepspeed`. FSDP2 requires at least two ranks with full tuning or compatible LoRA. |
| `backbone_lr` | `1e-5` | Backbone learning rate for full fine-tuning |
| `optimize_for` | Omitted | `memory`, `balanced`, `speed`, `stable` or `quality` |
| `strategy` | Omitted | `auto` enables [planning](training-export.md#planning-and-recovery). For parallelism use `distributed.strategy` |
| `objective` | `optimize_for` or `balanced` | Requires `strategy: auto`. Must match `optimize_for` if both are set |
| `memory_utilization` | `0.90` with auto planning | Budget target from 0.01 to 1. Actual peak memory can exceed it |
| `plan_trials`, `plan_steps` | No trials, 3 steps per trial | With auto planning, request 1 to 6 trials on a new single-device run |
| `parameter_groups`, `multi_task` | No groups, `static` | [Layer-specific rates, task gradients and diagnostics](training-export.md#training-controls) |
| `gradient_checkpointing` | `true` | Gradient checkpointing, saves GPU memory |
| `attention_backend` | `sdpa` | Transformers attention implementation |
| `task_weights` | omitted | Positive training loss multipliers by original question type. Omitted types use `1` |
| `ordinal_loss_weight` | `0.0` | Extra penalty weight for ordinal question types (score) |
| `choice_consistency_weight` | `0.0` | Weight of the reorder consistency loss |
| `shared_prefix_training` | `false` | Train with shared material prefixes and automatically retain material group IDs during training data preparation |
| `shared_prefix_max_tokens` | `4096` | Target token limit per packed stream |
| `keep_all_examples` | `false` | Keep all examples |
| `bf16_autocast` | `false` | BF16 automatic mixed precision |
| `fused_adamw` | `false` | Fused AdamW |
| `weight_decay` | `0.01` | Weight decay |
| `max_grad_norm` | `1.0` | Gradient clipping |
| `logging_steps` | `1` | Optimizer steps between text and JSONL training records (also records the first and last step of each version) |
| `best_model` | Off | Set `metric`, `mode` and task `weights`. Requires validation. [Example](workbench.md) |
| `early_stopping` | Off | Set `patience` in validation checks and optional `min_delta` (default 0). Enables selection |
| `save_total_limit` | `1` | Number of resumable checkpoints kept. `0` saves only the final weights |
| `save_steps` | `500` | Save every N optimizer steps. `null` disables periodic saves. Final and selected checkpoints still save |
| `export_on_finish` | `false` | Merge the final checkpoint into `vN/export/` after training |
| `eval_steps` | `null` | Validate every N steps; requires `data.validation` |
| `eval_batch_size` | `1` | Validation batch size |

Three optional fields (omitting them means the feature is off):

| Field | Description |
| --- | --- |
| `max_batch_tokens` | Cap for dynamic batching by total token count |
| `cosine_warmup_ratio` | Warmup fraction of the cosine schedule; the scheduler is enabled only if this is set |
| `cosine_schedule_steps` | Total steps of the cosine schedule; must be ≥ the step cap of this run |

For mixed question types, `training.task_weights: {score: 2.0}` increases the loss contribution of score questions. Pointwise views retain their original `choice` weight. Ordinal and consistency penalties follow their question’s weight. Each optimizer step still divides the total loss by the number of training views. Evaluation uses the original questions and its usual metrics.

### Parameter validation rules

- Positive-integer fields: `epochs`, `batch_size`, `gradient_accumulation`, `lora_rank`, `shared_prefix_max_tokens`, `max_batch_tokens`, `logging_steps`, `eval_batch_size`
- Positive integers that may be `null`: `max_steps`, `save_steps`, `eval_steps`
- Non-negative finite numbers: `ordinal_loss_weight`, `choice_consistency_weight`
- Booleans: `shared_prefix_training`, `gradient_checkpointing`, `keep_all_examples`, `bf16_autocast`, `fused_adamw`

### Combination constraints

| Constraint | Trigger |
| --- | --- |
| `eval_steps` requires `data.validation` | A positive integer `eval_steps` is set but no validation set is configured |
| `choice_consistency_weight` requires `choice_pair_fraction > 0` | The consistency loss is enabled but no reordered views are generated |
| `shared_prefix_training` requires a readout that supports packed | Use `question-mean` or `question-last` with independent questions |
| With non-causal attention or a shared prefix, `attention_backend` can only be `sdpa` | Exception: Qwen2 + `blocks` can use `flash_attention_2` |
| `ordinal_loss_weight` requires an enabled ordinal question type | Only `score` is ordinal |

`flash_attention_2` is experimental and requires CUDA plus a `flash-attn` build matching your current PyTorch/CUDA. On CPU, use the default `sdpa`.

Set `training.batch_size` to at least 2 so a microbatch can contain questions with a common prefix. Gradient accumulation alone cannot share computation between microbatches. For mean pooling, the readout adds the shared prefix sum to each question’s tail sum and divides by its full valid length. The sampler estimates how many prefix tokens each material can share. It groups similar question lengths within a material and similar packed widths across materials. Remaining questions are batched by length. The collator makes the final packing decision using the actual token IDs. With SDPA, valid and padded token counts must both decrease and the total dense attention mask area must not grow.

If the backbone or its LoRA adapters use dropout, questions sharing a prefix also share the dropout samples for those tokens. Disable dropout when comparing gradients with independent training.

---

## attention modes

| Mode | Material part | Question part | Supported backbones |
| --- | --- | --- | --- |
| `causal` | Left to right | Left to right | All decoders |
| `prefix` | **Bidirectional** | Left to right | All decoders and encoders |
| `blocks` | **Bidirectional** | **Bidirectional** (within a single question) | All decoders and encoders |
| `bidirectional` | Bidirectional | Bidirectional across all questions in the chunk | All built-in text backbones (SDPA) |

`prefix` and `blocks` split attention after the text selected as `prompt.material_separator`. Mistral, Phi-3/4 and Gemma 3 preserve any checkpoint sliding window in `causal` mode. With sliding windows, `causal` keeps separate sequences and the default SDPA backend. `prefix` and `blocks` use explicit masks and support shared prefixes.

On Qwen3.5, `causal` runs the native Transformers decoder. For `prefix` and `blocks`, full-attention layers implement bidirectional visibility while Gated DeltaNet layers retain their causal convolution and recurrence. With either mode, set `training.shared_prefix_training: true` and use a packed-capable readout such as `question-last` to share the material. Each question starts from its own copy of the material's convolution and recurrent state. Both modes use SDPA.

---

## Answer codes

All three task types use `A`, `B`, `C` in option order by default. Enabled types share scoring head rows for the same letters.

The built-in `labels/standard.json`:

| Question type | Codes | Count |
| --- | --- | --- |
| `choice` | `A`–`Z`, `AA`–`JT` (easily confused combinations skipped) | 200+ |
| `noul` | `A`, `B` | 2 |
| `score` | `A`–`J` | 10 |

`choice` returns the selected business option ID and per-option probabilities. For `noul`, `A` maps to `false` and `B` to `true`, and the API returns the probability of `B`. `score` returns level probabilities and the expected score using indices `0, 1, 2, ...`. The request supplies option descriptions through `criteria`. Each `noul` question requires both `false` and `true` descriptions.

```yaml
types: [choice]
template: independent
labels: my-labels
```

Select answer codes through `labels`. The JSON file declares its public name and maps each question type to an array of codes under `labels`.

```json
{"name": "my-labels", "labels": {"choice": ["A", "B", "C"]}}
```

Rules:

- Codes must be distinct and non-empty
- The number of codes determines the maximum option count for that question type
- For mixed question types, provide one list for each enabled question type
- With `token` initialization, every code must tokenize as a single token
- Run and export snapshots record the resolved codes and the answer-code table's public name and SHA-256

---

## Related documentation

- The full arguments of each command → [Command Manual](commands.md)
- How to write component interfaces → [Components & Extensions](components.md)
- How the configuration is fingerprinted into the artifacts → [Artifacts & Deployment](artifacts.md)
- Schema for a training JSONL record → [puzuo/schemas/training.schema.json](../../puzuo/schemas/training.schema.json)
