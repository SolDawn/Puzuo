# Recipe component index

Generated from declarations by `puzuo components docs`. An asterisk marks required parameters.

## Backbones · `backbone.adapter`

`components/backbones/` · v1 · `config()`, `profile()`, `load()`, `forward_hidden()`, `validate()`

| Name | Source | Parameters | Requires |
| --- | --- | --- | --- |
| `bert` | bundled | — | template.token_ids |
| `distilbert` | bundled | — | template.token_ids |
| `electra` | bundled | — | template.token_ids |
| `gemma3` | bundled | — | template.token_ids |
| `gemma3_text` | bundled | — | template.token_ids |
| `llama` | bundled | — | template.token_ids |
| `mistral` | bundled | — | template.token_ids |
| `phi3` | bundled | — | template.token_ids |
| `qwen2` | bundled | — | template.token_ids |
| `qwen2_moe` | bundled | — | template.token_ids |
| `qwen3` | bundled | — | template.token_ids |
| `qwen3_5` | bundled | — | template.token_ids |
| `qwen3_5_moe` | bundled | — | template.token_ids |
| `qwen3_5_moe_text` | bundled | — | template.token_ids |
| `qwen3_5_text` | bundled | — | template.token_ids |
| `qwen3_moe` | bundled | — | template.token_ids |
| `qwen3_next` | bundled | — | template.token_ids |
| `roberta` | bundled | — | template.token_ids |
| `token_table` | bundled | — | template.token_ids |
| `xlm-roberta` | bundled | — | template.token_ids |

## Readouts · `readout`

`components/readouts/` · v1 · .py

| Name | Source | Parameters | Requires |
| --- | --- | --- | --- |
| `attention-pooling` | bundled | — | backbone.hidden_states |
| `candidate-last` | bundled | — | backbone.attention.causal, backbone.hidden_states, task.choice_only, template.candidate_positions, template.token_offsets |
| `question-anchor` | bundled | — | backbone.hidden_states, template.question_positions |
| `question-last` | bundled | — | backbone.hidden_states |
| `question-max` | bundled | — | backbone.hidden_states |
| `question-mean` | bundled | — | backbone.hidden_states |
| `weighted-mean` | bundled | — | backbone.hidden_states |

## Feature fusion · `features.fusion`

`components/fusions/` · v1 · `build()`

| Name | Source | Parameters | Requires |
| --- | --- | --- | --- |
| `attention` | bundled | — | — |
| `concat` | bundled | — | — |
| `mean` | bundled | — | — |
| `weighted-sum` | bundled | — | — |

## Input transforms · `network.inputs.transform`

`components/transforms/` · v1 · `validate_input()`, `batch()`

| Name | Source | Parameters | Requires |
| --- | --- | --- | --- |
| `rgb` | bundled | `size` (integer) | — |

## Modality encoders · `network.inputs.encoder`

`components/encoders/` · v1 · `profile()`, `load()`, `encode()`, `save()`

| Name | Source | Parameters | Requires |
| --- | --- | --- | --- |
| `qwen3_5-vision` | bundled | — | — |

## Network blocks · `network.nodes`

`components/blocks/` · v1 · `build()`

| Name | Source | Parameters | Requires |
| --- | --- | --- | --- |
| `add` | bundled | — | — |
| `concat` | bundled | — | — |
| `conv1d` | bundled | `kernel` (integer), `dilation` (integer), `depthwise` (boolean), `causal` (boolean) | — |
| `cosine` | bundled | — | — |
| `cross-attention` | bundled | `heads` (integer), `dropout` (number) | — |
| `gated-fusion` | bundled | `bias` (number) | — |
| `gqa` | bundled | `heads` (integer), `kv_heads` (integer), `rope` (boolean), `theta` (number), `causal` (boolean), `dropout` (number) | — |
| `gqa-block` | bundled | `heads` (integer), `kv_heads` (integer), `rope` (boolean), `theta` (number), `causal` (boolean), `dropout` (number), `hidden` (integer) | — |
| `mamba` | bundled | `state_size` (integer), `kernel` (integer), `expand` (integer) | — |
| `moe` | bundled | `experts` (integer), `top_k` (integer), `hidden` (integer) | — |
| `pool` | bundled | `mode` (string) | — |
| `product` | bundled | — | — |
| `project` | bundled | `width` (integer) | — |
| `rope` | bundled | `theta` (number) | — |
| `stack` | bundled | — | — |
| `swiglu` | bundled | `hidden` (integer) | — |
| `transformer` | bundled | `heads` (integer), `hidden` (integer), `dropout` (number) | — |

## Projectors · `projector`

`components/projectors/` · v1 · `build()`

| Name | Source | Parameters | Requires |
| --- | --- | --- | --- |
| `activation` | bundled | `function` (string) | — |
| `dropout` | bundled | `p` (number) | — |
| `layernorm` | bundled | — | — |
| `linear` | bundled | `input_size` (integer), `output_size` (integer), `bias` (boolean) | — |
| `residual` | bundled | `hidden_size` (integer) | — |
| `rmsnorm` | bundled | — | — |

## Sequence decoder · `decoder`

`components/decoders/` · v1 · `build()`

| Name | Source | Parameters | Requires |
| --- | --- | --- | --- |
| `crf` | bundled | `tags` (array)* | — |
| `independent` | bundled | `tags` (array)* | — |

## Scoring heads · `head`

`components/heads/` · v1 · `validate()`, `build()`

| Name | Source | Parameters | Requires |
| --- | --- | --- | --- |
| `candidate-linear` | bundled | `initialization` (string), `bias` (boolean) | readout.candidate_features |
| `candidate-mlp` | bundled | `initialization` (string), `hidden_size` (integer), `dropout` (number) | readout.candidate_features |
| `candidate-set` | bundled | `initialization` (string), `hidden_size` (integer), `dropout` (number) | readout.candidate_features |
| `cosine` | bundled | `initialization` (string) | readout.question_features |
| `gated-mixture` | bundled | `initialization` (string), `experts` (integer) | readout.question_features |
| `linear` | bundled | `initialization` (string), `bias` (boolean) | — |
| `mlp` | bundled | `initialization` (string), `hidden_size` (integer), `dropout` (number) | readout.question_features |
| `ordinal` | bundled | `initialization` (string) | readout.question_features, task.score_only |

## Attention · `attention`

`components/attentions/` · v1 · `mask()`

| Name | Source | Parameters | Requires |
| --- | --- | --- | --- |
| `visibility` | bundled | — | — |

## Attention backend · `backend`

`components/backends/` · v1 · `select()`, `resolve()`

| Name | Source | Parameters | Requires |
| --- | --- | --- | --- |
| `eager` | bundled | — | — |
| `sdpa` | bundled | — | — |
| `transformers` | bundled | `implementation` (string) | — |

## Packing · `packing`

`components/packers/` · v1 · `pack()`

| Name | Source | Parameters | Requires |
| --- | --- | --- | --- |
| `padded` | bundled | — | — |
| `shared-prefix` | bundled | `max_tokens` (integer) | — |

## Prefix cache · `export.cache`

`components/caches/` · v1 · `states()`

| Name | Source | Parameters | Requires |
| --- | --- | --- | --- |
| `auto` | bundled | — | — |
| `disabled` | bundled | — | — |

## Templates · `template`

`components/templates/` · v1 · .jinja

| Name | Source | Parameters | Requires |
| --- | --- | --- | --- |
| `independent` | bundled | — | task.answer_rows, task.options |
| `joint` | bundled | — | task.answer_rows, task.options |

## Tasks · `types`

`components/tasks/` · v1 · `options()`, `target()`, `decode()`, `loss()`, `probabilities()`, `metrics()`

| Name | Source | Parameters | Requires |
| --- | --- | --- | --- |
| `anomaly` | bundled | — | head.option_scores |
| `choice` | bundled | — | head.option_scores |
| `matching` | bundled | — | head.option_scores |
| `multilabel` | bundled | — | head.option_scores |
| `noul` | bundled | — | head.option_scores |
| `pairwise` | bundled | — | head.option_scores |
| `ranking` | bundled | — | head.option_scores |
| `regression` | bundled | — | head.option_scores |
| `score` | bundled | — | head.option_scores |
| `sequence` | bundled | — | head.option_scores |

## Label tables · `labels`

`components/labels/` · v1 · .json

| Name | Source | Parameters | Requires |
| --- | --- | --- | --- |
| `standard` | bundled | — | — |

## Data source · `data.source`

`components/sources/` · v1 · `read()`

| Name | Source | Parameters | Requires |
| --- | --- | --- | --- |
| `csv` | bundled | `delimiter` (string) | — |
| `json` | bundled | — | — |
| `jsonl` | bundled | — | — |
| `parquet` | bundled | `batch_size` (integer) | pyarrow |

## Processing · `data.processors`

`components/processors/` · v1 · `process()`

| Name | Source | Parameters | Requires |
| --- | --- | --- | --- |
| `deduplicate` | bundled | — | — |
| `normalize` | bundled | `form` (string) | — |
| `token-labels` | bundled | — | — |

## Sampling · `data.sampler`

`components/samplers/` · v1 · `order()`

| Name | Source | Parameters | Requires |
| --- | --- | --- | --- |
| `curriculum` | bundled | — | — |
| `hard-examples` | bundled | `strength` (number) | — |
| `length` | bundled | — | — |
| `online-hard` | bundled | — | — |
| `random` | bundled | — | — |
| `streaming` | bundled | `buffer_size` (integer) | — |

## Collation · `data.collator`

`components/collators/` · v1 · `collate()`

| Name | Source | Parameters | Requires |
| --- | --- | --- | --- |
| `dynamic` | bundled | — | — |

## Tuning · `tuner`

`components/tuners/` · v1 · `apply()`

| Name | Source | Parameters | Requires |
| --- | --- | --- | --- |
| `adalora` | bundled | `lr` (number), `layers` (object), `target_modules` (array), `init_rank` (integer), `target_rank` (integer), `alpha` (integer), `steps` (integer)*, `warmup` (integer), `final_steps` (integer), `interval` (integer) | — |
| `adapter` | bundled | `width` (integer), `layers` (object), `lr` (number) | — |
| `bitfit` | bundled | `lr` (number) | — |
| `frozen` | bundled | — | — |
| `full` | bundled | `lr` (number) | — |
| `ia3` | bundled | `lr` (number), `layers` (object), `target_modules` (array), `feedforward_modules` (array) | — |
| `layers` | bundled | `layers` (object)*, `lr` (number), `decay` (number) | — |
| `lora` | bundled | `target_modules` (array), `exclude_modules` (array), `layers` (object), `layers_to_transform` (array), `modules_to_save` (array), `rank_pattern` (object), `alpha_pattern` (object), `lr_pattern` (object), `rank` (integer), `alpha` (integer), `dropout` (number), `lr` (number), `variant` (string), `init` (string), `scaling` (string), `plus_lr_ratio` (number) | — |
| `lora-fa` | bundled | `target_modules` (array), `exclude_modules` (array), `layers` (object), `layers_to_transform` (array), `modules_to_save` (array), `rank_pattern` (object), `alpha_pattern` (object), `lr_pattern` (object), `rank` (integer), `alpha` (integer), `dropout` (number), `lr` (number), `variant` (string), `init` (string), `scaling` (string), `plus_lr_ratio` (number) | — |
| `norm` | bundled | `lr` (number) | — |
| `prefix-tuning` | bundled | `tokens` (integer), `lr` (number) | — |
| `prompt-tuning` | bundled | `tokens` (integer), `lr` (number) | — |
| `qlora` | bundled | `target_modules` (array), `exclude_modules` (array), `layers` (object), `layers_to_transform` (array), `modules_to_save` (array), `rank_pattern` (object), `alpha_pattern` (object), `lr_pattern` (object), `rank` (integer), `alpha` (integer), `dropout` (number), `lr` (number), `variant` (string), `init` (string), `scaling` (string), `plus_lr_ratio` (number), `quant_type` (string), `double_quant` (boolean) | bitsandbytes>=0.49 |
| `vera` | bundled | `lr` (number), `layers` (object), `target_modules` (array), `rank` (integer), `projection_seed` (integer) | — |

## Loss · `loss`

`components/losses/` · v1 · `compute()`

| Name | Source | Parameters | Requires |
| --- | --- | --- | --- |
| `bce` | bundled | `weight` (number), `positive_weight` (number) | — |
| `class-balanced` | bundled | `weight` (number), `counts` (array)*, `beta` (number) | — |
| `consistency` | bundled | `weight` (number) | task.reorder |
| `contrastive` | bundled | `weight` (number), `temperature` (number) | — |
| `dice` | bundled | `weight` (number), `smooth` (number) | — |
| `focal` | bundled | `weight` (number), `gamma` (number) | — |
| `hard-negative` | bundled | `weight` (number), `query` (string), `document` (string), `top_k` (integer), `margin` (number) | readout.question_features, task.matching_only |
| `huber` | bundled | `weight` (number), `delta` (number) | — |
| `info-nce` | bundled | `weight` (number), `query` (string), `document` (string), `temperature` (number), `symmetric` (boolean) | readout.question_features, task.matching_only |
| `label-smoothing` | bundled | `weight` (number), `epsilon` (number) | — |
| `mse` | bundled | `weight` (number) | — |
| `nll` | bundled | `weight` (number) | — |
| `ordinal` | bundled | `weight` (number) | task.ordered |
| `pair-contrastive` | bundled | `weight` (number), `query` (string), `document` (string), `margin` (number) | readout.question_features, task.matching_only |
| `pairwise-ranking` | bundled | `weight` (number) | — |
| `supervised-contrastive` | bundled | `weight` (number), `temperature` (number) | readout.question_features |
| `triplet` | bundled | `weight` (number), `margin` (number) | — |

## Distillation · `distillation`

`components/distillers/` · v1 · `compute()`

| Name | Source | Parameters | Requires |
| --- | --- | --- | --- |
| `kl` | bundled | `teachers` (array), `temperature` (number), `weight` (number), `hidden_weight` (number), `cache` (boolean) | — |

## Optimizer · `optimizer`

`components/optimizers/` · v1 · `build()`

| Name | Source | Parameters | Requires |
| --- | --- | --- | --- |
| `adafactor` | bundled | `lr` (number), `layer_decay` (number), `weight_decay` (number), `decay` (number) | — |
| `adamw` | bundled | `lr` (number), `layer_decay` (number), `weight_decay` (number), `eps` (number) | — |
| `adamw8bit` | bundled | `lr` (number), `layer_decay` (number), `weight_decay` (number), `min_8bit_size` (integer) | bitsandbytes>=0.49 |
| `galore` | bundled | `lr` (number), `layer_decay` (number), `weight_decay` (number), `rank` (integer), `interval` (integer), `scale` (number) | — |
| `lion` | bundled | `lr` (number), `layer_decay` (number), `weight_decay` (number), `beta1` (number), `beta2` (number) | — |
| `muon` | bundled | `lr` (number), `layer_decay` (number), `weight_decay` (number), `momentum` (number), `ns_steps` (integer) | — |
| `sgd` | bundled | `lr` (number), `layer_decay` (number), `weight_decay` (number), `momentum` (number) | — |

## Schedule · `scheduler`

`components/schedulers/` · v1 · `build()`

| Name | Source | Parameters | Requires |
| --- | --- | --- | --- |
| `constant` | bundled | — | — |
| `cosine` | bundled | `warmup_ratio` (number), `steps` (integer) | — |
| `cosine-restarts` | bundled | `warmup_ratio` (number), `steps` (integer), `cycles` (integer) | — |
| `linear` | bundled | `warmup_ratio` (number), `steps` (integer) | — |
| `multistage` | bundled | `warmup_ratio` (number), `steps` (integer), `milestones` (array), `gamma` (number) | — |
| `onecycle` | bundled | `warmup_ratio` (number), `steps` (integer), `div_factor` (number), `final_div_factor` (number) | — |
| `plateau` | bundled | `warmup_ratio` (number), `steps` (integer), `metric` (string), `mode` (string), `patience` (integer), `factor` (number) | — |
| `polynomial` | bundled | `warmup_ratio` (number), `steps` (integer), `power` (number), `end_ratio` (number) | — |
| `wsd` | bundled | `warmup_ratio` (number), `steps` (integer), `decay_ratio` (number) | — |

## Metrics · `metrics`

`components/metrics/` · v1 · `compute()`

| Name | Source | Parameters | Requires |
| --- | --- | --- | --- |
| `accuracy` | bundled | — | — |
| `brier` | bundled | — | — |
| `ece` | bundled | — | — |
| `expected_level_mae` | bundled | — | — |
| `f1` | bundled | — | — |
| `macro_f1` | bundled | — | — |
| `macro_precision` | bundled | — | — |
| `macro_recall` | bundled | — | — |
| `nll` | bundled | — | — |
| `pr_auc` | bundled | — | — |
| `precision` | bundled | — | — |
| `recall` | bundled | — | — |
| `roc_auc` | bundled | — | — |
| `weighted_f1` | bundled | — | — |
| `weighted_precision` | bundled | — | — |
| `weighted_recall` | bundled | — | — |

## Calibration · `calibration`

`components/calibrators/` · v1 · `fit()`

| Name | Source | Parameters | Requires |
| --- | --- | --- | --- |
| `none` | bundled | — | — |
| `temperature` | bundled | `resolution` (integer) | — |

## Callbacks · `callbacks`

`components/callbacks/` · v1 · `on_event()`

| Name | Source | Parameters | Requires |
| --- | --- | --- | --- |
| `loss_limit` | bundled | `limit` (number)* | — |
| `tracker` | bundled | `backend` (string) | — |

## Export · `export.format`

`components/exporters/` · v1 · `save()` / `convert()` / `save_checkpoint()`

| Name | Source | Parameters | Requires |
| --- | --- | --- | --- |
| `adapter` | bundled | — | — |
| `hf` | bundled | — | — |
| `merged` | bundled | — | — |
| `onnx` | bundled | — | — |
| `sharded` | bundled | `max_shard_bytes` (integer) | — |

## Quantization · `export.quantization`

`components/quantizers/` · v1 · `quantize()`

| Name | Source | Parameters | Requires |
| --- | --- | --- | --- |
| `bf16` | bundled | — | — |
| `fp16` | bundled | — | — |
| `int8` | bundled | — | — |

## Inference · `export.runtime`

`components/runtimes/` · v1 · `load()`, `predict()`, `batch()`

| Name | Source | Parameters | Requires |
| --- | --- | --- | --- |
| `native` | bundled | — | — |
| `serial` | bundled | — | — |
