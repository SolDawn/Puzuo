# From components to deployment

[Documentation](README.md) · [Recipes](../../recipes/README.md) · [Component catalog](catalog.md) · [Configuration](reference.md) · [Commands](commands.md) · [简体中文](../zh/platform.md)

> [Check the data and resource budget](#check-the-data-and-resource-budget) · [Compose a recipe](#compose-a-recipe) · [Extend the catalog](#extend-the-catalog) · [Execution plans and component lifecycles](#execution-plans-and-component-lifecycles) · [Data and evaluation](#data-and-evaluation) · [Maintenance and serving](#maintenance-and-serving)

## Check the data and resource budget

```bash
puzuo doctor
puzuo doctor --verify-cache
puzuo plan recipes/example/model.yaml
puzuo components packs --json
puzuo components docs --lang en
puzuo config schema > model.schema.json
puzuo config resolve recipes/lora/model.yaml
puzuo config diff recipes/quickstart/model.yaml recipes/lora/model.yaml
puzuo data inspect recipes/example/model.yaml
puzuo data validate recipes/example/model.yaml
puzuo data preview recipes/example/model.yaml --split validation --line 1
puzuo analyze recipes/lora/model.yaml --set training.batch_size=2
puzuo profile recipes/lora/model.yaml --device cuda --steps 3
puzuo tune recipes/lora/model.yaml --device cuda --steps 3 --trials 4 --margin 0.15
```

`doctor` reports dependency versions, catalog issues, visible GPUs, cache location and free space. `config resolve` includes paths, defaults, selected implementations and hashes. `config diff` compares resolved values. `config schema` adds `x-components` metadata to the editor schema. Repeat `--set` for several dotted paths. Values use YAML types. Snapshot-only resume uses the saved configuration.

`analyze` constructs modules on the meta device. Adapters need a `meta_model` implementation for this feature. Inspect the tree, tensor shapes, trainable parameters, LoRA targets and token counts. FLOPs, peak memory and time are estimates. Set `--tflops` to change the throughput assumption. `profile` and `tune` run real training subprocesses in temporary directories. The search varies microbatch and token limits, accumulation, precision, recomputation, attention, shared prefixes and data loading. Results include failed configurations. The memory margin filters candidates. Verify recommendations on representative inputs before editing the recipe.

## Compose a recipe

Save this as `recipes/review-demo/model.yaml` and run `puzuo check recipes/review-demo/model.yaml`.

```yaml
extends: ../example/model.yaml
name: review-demo
tasks: [noul, choice, score]
head: {name: mlp, hidden_size: 128}
loss: {name: focal, gamma: 2}
tuner: {name: lora, rank: 8, alpha: 16}
optimizer: {name: adamw, lr: 1e-4}
scheduler: {name: linear, warmup_ratio: 0.1}
data:
  processors: [normalize, deduplicate]
  sampler: random
  collator: dynamic
metrics: [f1, brier, ece]
callbacks:
  - {name: loss_limit, limit: 50}
calibration: {name: temperature, resolution: 40}
training:
  eval_steps: 1
  best_model: {metric: f1, mode: max}
  oom_retries: 1
export:
  format: merged
  on_finish: false
```

`extends` takes one parent. Each file resolves paths it declares relative to itself. Maps merge recursively, lists replace previous lists, and changing a named component replaces its settings. Choose either `tasks` or `types`. Use `backbone.attention` for the visibility mode and `attention` for the mask implementation. Keep tuning options in `tuner` and avoid conflicting `training.trainable` settings. Standard evaluation statistics are computed when applicable. Use `metrics` to request additional scalar metrics.

Automatic OOM retries are disabled by default. Eligible single-process runs retry from the original weights with a smaller microbatch in a new version. Resume and distributed runs need manual intervention.

## Extend the catalog

| Directory | Recipe key | Contract |
| --- | --- | --- |
| `backbones` | `backbone.adapter` | Load a checkpoint, select LoRA targets and return hidden states |
| `attentions` | `attention` | Build the visibility mask for an attention mode |
| `backends`, `packers` | `backend`, `packing` | Select the attention backend and sequence packing policy |
| `sources` | `data.source` or per-split `source` | Read numbered input records |
| `caches`, `runtimes` | `export.cache`, `export.runtime` | Control joint prompt prefix reuse and prediction dispatch |
| `tasks` | `tasks` | Encode options and targets, define probabilities, loss and decoding |
| `templates`、`labels` | `template`、`labels` | Render prompts and define answer codes |
| `readouts`、`heads` | `readout`、`head` | Read question or candidate features and produce scores |
| `processors`、`samplers`、`collators` | `data.processors`、`data.sampler`、`data.collator` | Process individual records, order and batch examples |
| `tuners`、`losses` | `tuner`、`loss` | Choose trainable weights and transform per-question losses |
| `optimizers`、`schedulers` | `optimizer`、`scheduler` | Update parameter groups and schedule learning rates |
| `metrics`、`callbacks` | `metrics`、`callbacks` | Compute metrics and respond to events |
| `calibrators` | `calibration` | Fit temperatures |
| `exporters`、`quantizers` | `export.format`、`export.quantization` | Save deployment artifacts and quantize weights |

```bash
puzuo components list --kind backbones
puzuo components show losses/focal
puzuo components compatible --type choice --readout candidate-last --with losses/focal --with metrics/f1
puzuo components new backbone orchard
puzuo components test backbone orchard
```

Edit `components/backbones/orchard.py` to declare the checkpoint's `model_types` and real LoRA targets. Resolve overlapping model types with `backbone.adapter: orchard`. For a Qwen3 adapter declaring `qwen3`, run `puzuo components test backbone orchard --weights weights/Qwen3-0.6B --device cuda`. For any component use `--recipe` to exercise an actual combination. The test saves at step one, resumes to step two, then repeats from scratch. It compares predictions on the first training record after exporting both models. Use a deterministic recipe and allow disk space for temporary checkpoints and exports.

Start with [the public interfaces](../../puzuo/plugins.py) and [the installable example](../../examples/component-pack/README.md). Declare a literal module-level `COMPONENTS` dictionary mapping public names to zero-argument factories. Set `interface_version = 1`. Use a docstring and literal `version`, `parameters`, `requires`, `provides`, `conflicts` and `dependencies` metadata. Parameter rules cover types, defaults, required values, enums and numeric bounds. Raise `ValueError` in `validate(options)` for further constraints. Backbones, tasks, readouts and heads have specialized contracts.

A project can add a single file under `components/` and use the remaining bundled components. To resolve a collision in an unmanaged directory, set `sources: {heads/linear: project}` or choose `bundled`. Installed packages expose a `puzuo.components` entry point and require explicit source selection by `group/name`. Discovery reads declarations and shows supported, conditional, unavailable and unverified states. Commands that check or run a recipe can execute code from that project. Run them only on trusted sources. The wizard narrows choices using data and declared capabilities. A checked preview validates the selected implementations against the local checkpoint.

## Execution plans and component lifecycles

The [bundled catalog](catalog.md) lists recipe fields, required methods, parameters and capabilities. Run `puzuo components docs` to include local declarations. `config schema` emits `x-slots` and parameter constraints for pipeline fields. The Web builder consumes the same declarations. `doctor --verify-cache` checks prepared data, weight inventories and feature databases without modifying files or hashing original weights. Corruption returns exit code 2.

`puzuo plan model.yaml --json` and `puzuo.api.plan(path)` share a compiler. Inspect `execution.parts` for origins, files, interface versions, code hashes, options, ordering and dependency versions. `execution.automatic` identifies runtime decisions. Planning loads selected Python implementations, local model configuration and tokenizer files. Only plan trusted recipes. The fingerprint identifies settings, paths and selected code. Run `check` to validate data and `analyze` to estimate resource use. Training additionally records data and weight hashes.

Save this variant next to `recipes/example/model.yaml`. It updates normalization parameters and the scoring head, then schedules deployment requests serially.

```yaml
extends: model.yaml
name: norm-review
backend: sdpa
packing: padded
tuner: {name: norm, lr: 1e-4}
loss:
  - {name: nll, weight: 0.75}
  - {name: focal, gamma: 2, weight: 0.25}
  - {name: ordinal, weight: 0.1}
export:
  format: {name: sharded, max_shard_bytes: 1000000000}
  quantization: bf16
  runtime: serial
  cache: disabled
```

- `loss` accepts a single component or a list. `losses` is an alias. Terms use the same per-question input and add with positive weights. `ordinal` uses ordered rows. `consistency` requires reorderable tasks and positive `data.choice_pair_fraction`. Include a per-question loss. Legacy auxiliary weights still work. Conflicting settings fail early.
- `puzuo components new tuner small` generates a `ParameterTuner`. Implement `select` to obtain parameter grouping, delta checkpoints, restore and merge for existing tensors. Structural changes can customize `configure`, `apply`, `groups`, `save`, `resume`, `restore` and `merge`. FSDP currently requires the full backbone format. Exercise the lifecycle with `puzuo components test tuner small --recipe PATH`.
- Backbone `prompt_defaults` provide `score_anchor` and system messages for `independent` and `joint` layouts. Recipe `prompt` settings take precedence. Discrete tasks declare `ordered`, `pointwise`, `candidate_scoring` and `consistency` capabilities. Free-text generation requires further engine support.
- `attention` defines visibility, `backend` chooses kernels, `packing` controls training prefix sharing and `export.cache` controls prefix reuse during joint inference. Custom masks require compatible execution paths. `export.runtime` handles loading and single or batch prediction. `bf16` casts the backbone and `int8` uses TorchAO weight quantization. Both preserve the head.
- Splits accept paths or mappings such as `data.train: {path: train.parquet, source: parquet}`. Built-ins infer JSONL, JSON, CSV or Parquet from suffixes. Per-split settings override `data.source`. CSV cells use JSON encoding. Parquet requires `puzuo[parquet]`. Custom `read(path, options)` methods yield increasing positive record numbers and records. JSON arrays load in memory. The remaining built-ins iterate lines or batches.
- Pin a distribution with `sources: {metrics/accepted_mass: lab==1.0.0}`. A plugin can declare `requires_puzuo = ">=1,<2"` and `dependencies = ["torch>=2"]`. To upgrade, inspect `components packs`, adjust pins, then run `plan`, `check` and a component lifecycle test.

## Data and evaluation

```bash
puzuo data browse data/example/train.jsonl --task choice --limit 5
puzuo data convert data/example/train.jsonl --output data/review.csv
puzuo data deduplicate data/example/train.jsonl --output data/clean.jsonl
puzuo data split data/clean.jsonl --validation 0.2 --seed 42 --output data/splits
run=$(puzuo train recipes/example/model.yaml)
puzuo evaluate "$run" --split validation --output "$run/reports/val.json" \
  --predictions "$run/reports/val.jsonl" --html "$run/reports/val.html"
puzuo errors "$run/reports/val.jsonl" --mode wrong --min-confidence 0.8
```

Training reads JSONL. Conversion accepts JSON, JSONL, CSV with JSON-encoded cells and Parquet. Install `pip install '.[parquet]'` for Parquet. Use fresh output paths. Splitting groups identical material to avoid leakage, so the actual fraction can vary. Supply a recipe to `data validate` for custom task behavior and rendering checks.

Reports include accuracy, NLL, Brier, ECE and applicable precision, recall, F1, confusion and curves. Class indices denote option positions. Interpret class scores only when positions have a consistent meaning across examples. AUC needs positive and negative observations. Supply multiple per-question JSONL files to `errors` with `intersection` or `disagreement`. Add `--data data/example/validation.jsonl --output data/review-errors.jsonl` to recover complete labeled records for review.

## Maintenance and serving

```bash
puzuo runs size outputs
puzuo runs verify "$run"
puzuo runs archive "$run" --output archives/review.zip --apply
puzuo runs restore archives/review.zip --output outputs/restored/v1 --apply
puzuo runs delete "$run" --mode optimizer
puzuo runs clean outputs --failed
puzuo export "$run"
puzuo models register "$run/export" --name review --report "$run/reports/val.json"
puzuo models show review/v1
puzuo serve review/v1 --port 8090 --batch-size 8 --wait-ms 5 --concurrency 64
```

Run management uses local files. Preview changes before applying them with `--apply`. Protect valuable runs with `pin` and change their display names with `rename`. `delete --mode optimizer` removes resume state. Mode `best` retains the best checkpoint and `reports` keeps review material. Trash still uses space. Pass the printed trash path to `runs restore` or `runs purge`. Archives exclude external base weights and data. Checksums verify consistency with the supplied manifest.

Registration copies the deployment into a separately versioned directory. Reports must come from that export or its exact checkpoint. The default export checks local implementations and dependency versions. For `--include-component-code`, review the source before enabling `--trust-export-code`.

```bash
curl -s http://127.0.0.1:8090/health
curl -s http://127.0.0.1:8090/predict -H 'Content-Type: application/json' \
  --data-binary @recipes/example/request.json
curl -s http://127.0.0.1:8090/metrics
```

`/batch` accepts an array, and `/docs` describes the API. Binding beyond loopback requires `PUZUO_SERVE_TOKEN`. Clients send `Authorization: Bearer <token>`. Run `puzuo dashboard .` to inspect datasets, edit recipes, profile, monitor training, evaluate, register models and test local services. Grant edit access only in a trusted project. See [security guidance](../../SECURITY.md).
