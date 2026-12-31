# Command Manual

[Documentation](README.md) · [Recipes](../../recipes/README.md) · [Component catalog](catalog.md) · [Configuration](reference.md) · [简体中文](../zh/commands.md)

This guide covers common commands and outputs. Use `puzuo --help` for the full list and `puzuo export --help` for the options of a single command.

---

## Table of contents

- [General conventions](#general-conventions)
- [Command overview](#command-overview)
- [`init` · build a recipe interactively](#init--build-a-recipe-interactively)
- [`components` · manage project components](#components--manage-project-components)
- [`inspect` · raw-data health check](#inspect--raw-data-health-check)
- [`plan` · inspect the execution plan](#plan--inspect-the-execution-plan)
- [`check` · validate recipes and preview prompts](#check--validate-recipes-and-preview-prompts)
- [`analyze` · `profile` · `tune`](#analyze--profile--tune)
- [`train` · training](#train--training)
- [`runs`](#runs)
- [`cache`](#cache)
- [`evaluate` · evaluation and temperature calibration](#evaluate--evaluation-and-temperature-calibration)
- [`export` · export and verification](#export--export-and-verification)
- [`infer` · local inference](#infer--local-inference)
- [Exit codes and error conventions](#exit-codes-and-error-conventions)

---

## General conventions

### Installation

Install once from the repository root to use all commands.

```bash
pip install -e .
```

For Puzuo development, use `pip install -e '.[dev]'` to include the build and code quality tools.

### Path rules

- Pass `check` or `train` a recipe YAML, or pass its directory to select `model.yaml`. Use the filename to select a different recipe in that directory.
- Relative paths inside `model.yaml` are resolved against **the model directory**
- Relative paths on the command line are resolved against **the current working directory**
- Target paths for `--output`, `--predictions`, and `components init` **must not exist**; existing content is never overwritten

### `--json` and standard streams

`check --json` writes human-readable progress to **stderr** and the machine-readable report to **stdout**, so redirection is safe:

```bash
puzuo check ./recipes/review/model.yaml --json > report.json
```

`evaluate` shows a metrics table on a terminal. Use `--json`, a pipe or redirection to get the full JSON report on stdout. `inspect` and `infer` always print JSON. Both `inspect` and `evaluate` support `--output FILE` to save a report. Set `NO_COLOR=1` to disable terminal colors.

### Windows PowerShell

The line-continuation character is a backtick `` ` ``, not a backslash. All examples in this manual use bash syntax; under PowerShell, replace `\` with `` ` ``, or just write everything on one line. Set environment variables with `$env:HF_HUB_OFFLINE="1"`.

---

## Command overview

| Command | One-liner | Needs weights | Needs GPU |
| --- | --- | --- | --- |
| `init` | Choose compatible components and save a checked recipe | Yes | No |
| `components` | Browse, validate, sync, and create component directories | No | No |
| `extract-embeddings` | [Extract a local vocabulary table and tokenizer](networks.md) | Yes | No |
| `inspect` | Label-distribution and duplicate statistics for raw JSONL | No | No |
| `data` | Inspect, render, split and convert datasets | No | No |
| `plan` | Resolve components, options and execution paths | Config and tokenizer | No |
| `analyze` | Inspect data, parameters, shapes and resource estimates | Config and tokenizer | No |
| `config` | Resolve, compare or inspect recipe schemas | No | No |
| `profile`, `tune` | Measure and compare short training runs | Yes | Recommended |
| `doctor` | Inspect environment, devices, components and storage | No | No |
| `check` | Validate component compatibility; preview real prompts and scoring positions | Yes | No |
| `train` | Train the selected parameters | Yes | Recommended |
| `runs list/show` | Discover runs and inspect saved artifacts | No | No |
| `runs tag/compare/report` | Annotate, compare and export run reports | No | No |
| `sweep` | Plan, schedule and rank trials | For execution | Optional |
| `dashboard` | Start the web workbench | For model operations | Optional |
| `models` | Register and inspect versioned local deployment copies | No (uses the export directory) | No |
| `serve` | Serve a local model with bounded dynamic batching | No (uses the export directory) | No |
| `errors` | Filter predictions and compare errors across models | No | No |
| `cache size/prune` | Measure or clean the local cache | No | No |
| `evaluate` | Compute metrics, fit temperatures, export predictions | Yes | Recommended |
| `export` | Export a model or adapter with optional checks and packaging | Yes | No |
| `infer` | Run one request against a merged model | No (uses the merged directory) | No |

For a first run, use the bundled `recipes/example/model.yaml` after downloading the checkpoint in the [quick start](../../README.md#quick-start). Run these commands from the repository root.

```
check → train → evaluate → export → infer
```

Optional steps include `inspect` for label statistics, and `evaluate` to measure a checkpoint. Training prepares its own data. `data`, `config`, `doctor`, `models` and `serve` are introduced in [platform.md](platform.md).

---

## `init` · build a recipe interactively

```bash
puzuo init
# Or specify the destination directory
puzuo init recipes/review
puzuo train recipes/review/model.yaml
```

1. Choose a recipe directory. The default is `recipes/my-model`. Its last directory name becomes the model name. An existing `model.yaml` is never overwritten.
2. Select a checkpoint under `weights/` or enter a local directory containing the config, tokenizer and unquantized weights. The wizard does not download models. The wizard checks the tokenizer’s chat template, scoring tokens and offset support. It explains any exclusions under `Unavailable`.
3. Enter the training JSONL and optionally a validation JSONL. Input paths are relative to the working directory. The saved paths are relative to the recipe directory.
4. The wizard scans both splits for question types and maximum option counts. You can enable additional types. Each choice narrows the remaining templates, readouts, scoring heads, attention modes and answer codes. Each step lists available options and explains unavailable ones. Only available options accept a number or name. Confirm with Enter even when there is just one choice.
5. Review the YAML and component directory. Type `y` to run the same preflight as `puzuo check`. This executes selected Python components, so use a trusted project. The wizard saves the file only when checks pass. It sets one training epoch. You can revise your choices if a check fails.

Use ↑ ↓ and Enter in an interactive terminal, or type a number or component name. Tab completes paths. Type `b` to revisit the previous manual choice or `q` to cancel. Enter at the final confirmation cancels. Prompts go to stderr. On success, stdout contains only the absolute path of the new file.

For example, with only `choice` questions, choosing `independent` and `candidate-last` allows `linear`, `candidate-linear`, `candidate-mlp` and `candidate-set`. The wizard lists `mlp` under `Unavailable` because it needs one vector per question. Confirm `causal` at the next step. If validation also includes `score`, the readout step explains why `candidate-last` is unavailable.

Named components whose declarations cannot be resolved appear under `Unavailable`. Run `puzuo components check` to investigate missing entries. The separate `puzuo components init` command copies component files and is optional.

---

## `components` · manage project components

The component CLI manages all 31 groups.

```bash
puzuo components --help
puzuo components packs --json
puzuo components docs --lang en
puzuo config schema > model.schema.json
puzuo doctor --verify-cache
```

### Sharing a pack

Run `puzuo components pack examples/component-pack --output dist` to build a wheel. Use `puzuo components inspect PACK.whl --json` to check declarations and obtain source pins without importing the plugin. Install a trusted wheel offline with `puzuo components install PACK.whl --sha256 EXPECTED_DIGEST`. See the [pack walkthrough](../../examples/component-pack/README.md).

### Project root

The component commands use the project root’s `components/`. When that directory is absent, `list`, `show`, `compatible` and `check` use the bundled set, and `new` initializes a full project copy. [Project root lookup](components.md#project-root)

`list` and `check` print the selected directory to stderr and send the `--json` result to stdout.

### `components list`

`components list --json` shows sources, parameters, capabilities and status. Filter with `--kind backbones`, `--kind tasks` or `--kind losses`.

```bash
puzuo components list --kind backbones
puzuo components list --kind heads --json
```

| Argument | Description |
| --- | --- |
| `--kind` | Group such as `heads`, `losses` or `backbones`. See `puzuo components list --help` |
| `--json` | Output a JSON array |

Rows show the group, registered name, purpose and, when available, interface version and path. Files that fail to parse are shown as `[invalid]` with the error reason attached.

### `components show` · `components compatible`

```bash
puzuo components show candidate-last
puzuo components show heads/ordinal --json
puzuo components compatible --readout candidate-last --backbone qwen3
puzuo components compatible --layout joint --type choice --type score
puzuo components compatible --shared-prefix --attention prefix --json
```

Use `show NAME` to see a component’s purpose, limits, compatible choices and a YAML fragment. For ambiguous names use `show heads/linear` or `show linear --kind heads`.

Use `compatible` to fix one or more choices. The `--json` output lists valid options in `compatible` and reasons for excluded options by group and name in `unavailable`. Each result can participate in at least one complete combination with the selected constraints. Add more flags to narrow the results. For example, `candidate-last` works with both `linear` and `candidate-linear`. The former learns separate weights by position. The latter shares weights across candidates.

| Argument | Meaning |
| --- | --- |
| `--readout`, `--head`, `--template`, `--labels` | Registered name in the corresponding group |
| `--type` | Repeat for a combination that supports all specified question types together |
| `--backbone` | Checkpoint `model_type`. Use `backbone.path` in the actual recipe |
| `--layout`, `--attention` | Fix `question_layout` and `backbone.attention` |
| `--shared-prefix` | Require support for shared-prefix training |
| `--json` | Print a machine-readable report |

No match exits with code `2`. The `conflicts` list explains why. Each entry in `diagnostics` identifies the rule, related fields and missing capabilities. For a successful match, `example` illustrates one valid combination.

Both commands perform static discovery without loading weights or executing project Python. Implementations that cannot be resolved statically appear in `issues`. Merge the example into your recipe, keeping your checkpoint path, data paths and unrelated settings. Run `puzuo check MODEL.yaml` to verify the checkpoint, tokenizer, options and data.

### `components check`

```bash
puzuo components check --json
```

No weights needed. Imports and validates each component's interface version, `COMPONENTS` declaration, name uniqueness, and option-validation function. Prints `Checked N components` or `Checked N/M components; K failed`. JSON output lists validation failures under `issues`.

This checks component declarations and interfaces. Use `puzuo check` on a recipe to verify scoring anchors, attention and head selection for a specific checkpoint.

### `components init`

```bash
puzuo components init
```

Copies the bundled components into a new directory and writes a `components.yaml` baseline with each component's public name and source, file digests, and the source release. The target directory must not exist. Recipes under the project discover this directory automatically.

### `components status`

Pass `--diff` to see file changes.

```bash
puzuo components status --json
```

Three-way comparison: **current local content** vs **local baseline** vs **the bundled components**. Output:

```
Component directory: /path/to/components
Recorded release: 1.0.0
Bundled release: 1.0.0
renamed-local        heads/old.py -> heads/new.py (my-head)
modified-locally     heads/mlp.py
removed-in-bundle    heads/legacy.py
```

Status meanings:

| Status | Meaning |
| --- | --- |
| `up-to-date` | All three agree |
| `modified-locally` | You edited it |
| `deleted-locally` | You deleted it |
| `added-locally` | You added it |
| `removed-upstream` (displayed as `removed-in-bundle`) | The file is absent from the current bundle and still exists locally |
| `renamed-local` | The file was renamed but the public component name is unchanged; detected as a rename |

### `components update`

```bash
puzuo components update
puzuo components update --prune
```

| Argument | Description |
| --- | --- |
| `--prune` | Delete copies that were "removed from the bundled components and not modified locally" |

Merge policy — **only untouched files are changed**:

| Situation | Action |
| --- | --- |
| New file in the bundle | `added`: copied in |
| Locally unmodified, updated in the bundle | `updated`: overwritten |
| Modified locally | `modified-locally`: **your version is kept** |
| Deleted locally | `deleted-locally`: **not restored** |
| Removed from the bundle, unmodified locally | Kept as `removed-upstream` by default; becomes `pruned` only with `--prune` |
| Both sides changed the same file | `conflict`: **left untouched**; resolve manually |

When an upstream component moves, `update` installs the full replacement before removing the old source. A blocked destination or locally modified source keeps the original component in place.

### `components new`

```bash
puzuo components new head my-tanh
```

| Argument | Description |
| --- | --- |
| `name` | The new component's **public name** |

Starting boilerplate per kind:

| kind | Copied from | Description |
| --- | --- | --- |
| `head` | `starters/head.py.jinja` | Linear head |
| `template` | `templates/independent/independent.jinja` / `templates/joint/joint.jinja` | Jinja template |
| `labels` | `labels/standard.json` | Answer-code table |

Prints the file path and how to select the component in `model.yaml`.

From the project root, run `puzuo components new template my-prompt` and set `template: my-prompt` in `recipes/review/model.yaml`. You can create a single component directly.

For a joint template, run `puzuo components new template my-joint --layout joint`. It creates `components/templates/joint/my-joint.jinja`. Select it with `question_layout: joint` and `template: my-joint`.

---

## `inspect` · raw-data health check

```bash
puzuo inspect ./recipes/review --output reports/data.json
puzuo inspect --train data/order/train.jsonl --validation data/order/validation.jsonl
```

| Argument | Description |
| --- | --- |
| `model` | Model directory; split paths and task settings are read from it |
| `--output` | Save the JSON report to a new file. Using `model` also records the recipe and component directory paths |
| `--train` / `--validation` / `--calibration` / `--test` | Specify JSONL directly; overrides the corresponding split from `model` |

At least one split is required, otherwise it errors. With `model`, strict validation runs against your configured question types and option caps; without `model`, the built-in default question types are used.

JSON output:

```json
{
  "splits": {
    "train": {
      "path": "/abs/data/order/train.jsonl",
      "records": 1200,
      "questions": 1200,
      "unique_materials": 1180,
      "material_chars": {"min": 40, "p50": 320, "p95": 980, "max": 2100},
      "stages": {"intake": 800, "audit": 400},
      "by_task": {
        "choice": {
          "count": 1200,
          "accepted_labels": {"review": 700, "process": 400, "return": 100},
          "accepted_positions": {"3": 700, "1": 400, "2": 100},
          "option_counts": {"3": 1200}
        }
      },
      "duplicate_records": {"count": 0, "examples": []},
      "repeated_questions": {"count": 2, "examples": []},
      "conflicting_targets": {"count": 1, "examples": [{"first": {"line": 12, "question_id": "x"}, "repeated": {"line": 88, "question_id": "x"}}]}
    }
  },
  "overlap": {
    "train/validation": {
      "materials": {"count": 0, "examples": []},
      "questions": {"count": 0, "examples": []}
    }
  }
}
```

How to read this report:

| Field | What to look for |
| --- | --- |
| `accepted_labels` | Whether labels are severely imbalanced. If a class has single-digit counts, don't expect the model to learn it |
| `accepted_positions` | Whether the correct answer always lands in the same position. If so, the model will learn to "guess the position" — enable `data.shuffle_choice` |
| `option_counts` | Compare the option-count distribution with the number of answer codes in the selected label table |
| `p95` of `material_chars` | Material-length percentile. Use it to estimate `max_prompt_tokens` and GPU memory |
| `duplicate_records` | Fully identical rows (by content fingerprint, ignoring line numbers) |
| `repeated_questions` | The same material + the same question appearing in multiple places |
| `conflicting_targets` | The above, but **with different answers** — these are conflicting labels and must be adjudicated by a human |
| `overlap` | Material / question overlap between splits. Overlap between validation and training inflates metrics |

Each issue type lists at most 5 examples; `count` is the total.

---

## `plan` · inspect the execution plan

```bash
puzuo plan recipes/example/model.yaml
puzuo plan recipes/example/model.yaml --set tuner=norm --set backend=sdpa --json
```

Inspect resolved implementations, trainable parameters and runtime choices before starting a job. Run this command only in a trusted project. It executes selected plugins and reads the local model configuration and tokenizer. It skips weight tensors and training records. Assembly conflicts return exit code 2.

With `--json`, inspect `execution.parts` for origins, options, dependency versions and code hashes. `execution.fingerprint` identifies the resolved configuration and implementations. Use `check` to validate data and `analyze` to estimate resources. See [execution plans and component lifecycles](platform.md#execution-plans-and-component-lifecycles).

---

## `check` · validate recipes and preview prompts

```bash
puzuo check ./recipes/review/model.yaml
puzuo check ./recipes/review/model.yaml --sample ./request.json --json
puzuo check ./recipes/review/model.yaml --split validation --line 37
```

| Argument | Description |
| --- | --- |
| `model` | Model YAML file |
| `--split NAME --line N` | Preview one labeled record by its physical JSONL line number (starting at 1) |
| `--sample` | A single JSON request, used to preview its rendered prompt |
| `--json` | Write the machine-readable report to stdout |

The default training check verifies LoRA injection when selected and passes synthetic hidden states through the selected readout and scoring head on CPU.

### What it checks

1. `model.yaml` field validity, whether components resolve, whether external Python imports
2. Whether the framework supports the checkpoint model type and the selected attention mode
3. Whether every component's declared `requires` capabilities are `provides`-ed by other components
4. The full set of prerequisites for per-candidate scoring (question type, attention, fast tokenizer, template anchors, scoring head)
5. Training-parameter value ranges and combination constraints
6. The tokenizer renders real prompts; checks token caps, material-boundary marker counts, and answer-code tokenizability
7. Whether the scoring head's output row count matches the label row count
8. The shape of the selected readout’s output when passed into the head

### The two forms of `--sample`

```json
// state + questions only: preview the rendering, no labels needed
{"state": "...", "questions": {"needs_review": {"type": "noul", "criteria": {"false": "no", "true": "yes"}}}}
```

```json
// with targets: also validates that the labels can be encoded
{"state": "...", "questions": {...}, "targets": {"needs_review": true}}
```

The default `--scope train` scans every configured split and checks training-data constraints, head shapes and applicable LoRA targets. The terminal shows token counts and scoring positions for up to three training records. Use `--split train --line N` to see one full prompt. Use `--scope recipe` for the recipe, backbone configuration and tokenizer, `--scope data` to render all configured splits, or `--sample request.json` to validate a deployment request before supplying training data. The `coverage` field reports the scope, scanned records, views and shape checks.

For joint layouts with `--scope data`, `--sample` or `--split`, the terminal shows each input chunk and its token count once. Each question below it lists its anchor position and the mapping from answer code to option key and description.

### Output

The preview reports the resolved attention mode and scoring positions. BERT defaults to `prefix` for independent questions and `bidirectional` for joint questions.

Human-readable output without `--json`:

```
Puzuo  /  Check  /  review
  Result        Passed  |  scope train  |  model shapes verified
  Recipe        recipes/review/model.yaml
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

Key fields of the JSON report:

| Field | Content |
| --- | --- |
| `ok` | Whether everything passed |
| `conflicts` | Each entry includes `code`, `component`, `message` and `missing`. Optional `fields` lists related recipe paths such as `head` and `readout` |
| `resolved` | The actually resolved base, profile, attention, readout, head, tasks |
| `capabilities` | `provides` / `requires` capability lists and interface versions for each of the five component kinds |
| `component_sources` | Public name, source and explicit/default selection for each component |
| `sources` | Actual source-file paths per component kind |
| `extensions` | Source paths and fingerprints of selected heads |
| `samples` | `prompt`, `tokens`, `rows`, `options` for each question of each sample |

Exactly one of the scoring-position fields appears, depending on the readout type:

| Field | When it appears | Meaning |
| --- | --- | --- |
| `anchor` | `question-last` | Position, ID, and decoded scoring token |
| `mean_range` | `question-mean` | The token range included in the mean |
| `candidate_positions` | Per-candidate readouts | Each option key → scoring-token position |
| `material_end` | `prefix`/`blocks` | Token length at the material boundary |

### Diagnosing assembly conflicts

`check` and preflight for new training runs print diagnostics to stderr. Even on failure, `check --json` keeps the full report on stdout. The code in brackets identifies the rule.

- `line N` marks the YAML key. `default` denotes an implicit value and `not set` an absent setting. Command-line overrides show the flag name, such as `--eval-steps`.
- `Needs` lists missing capabilities. Compare each component’s `requires` and `provides` in the JSON `capabilities` section.
- Checks evaluate only the current recipe with your explicit overrides. Use `puzuo components compatible` to review choices and restrictions, then edit the recipe and check again.

### Exit codes

| Code | Meaning |
| --- | --- |
| `0` | Everything passed |
| `2` | Conflicts found. Stderr shows the reasons and related fields |

In CI, just use the exit code:

```bash
puzuo check ./recipes/review/model.yaml || exit 1
```

---

## `analyze` · `profile` · `tune`

```bash
puzuo analyze recipes/assembly/model.yaml --json
puzuo profile recipes/example/model.yaml --steps 3
puzuo tune recipes/example/model.yaml --lr-find head_lr --trials 5
```

`analyze` estimates model size and memory use. Its `quality` section flags duplicates, split overlap and label conflicts. `profile` runs a short training job. `tune` compares candidates. Use `--lr-find` with `head_lr`, `lora_lr` or `backbone_lr`. All three commands accept `--device`, `--set` and `--json`.

Tuning defaults to speed. Other `--objective` choices are `balanced`, `memory`, `stable` and `quality`. Use short-run loss to screen candidates, then select a model on independent validation data. [Automatic planning and recovery](training-export.md#planning-and-recovery)

---

## `train` · training

Training prepares the cache automatically. Progress goes to stderr. On success stdout contains the absolute run directory for evaluation, export or resume.

The first run hashes every backbone weight shard and index file. Later runs using the same checkpoint directory reuse those SHA-256 hashes and read only new or changed files to compute their hashes. Clearing the `verified-weights` cache makes the next new run hash all weights again. Each run keeps its own weight fingerprints.

Training refreshes two lines on a terminal. Redirected stderr retains the plan, validation results, checkpoint notices and final summary. `training.logging_steps` controls how often steps are recorded in [logs, metrics and events](artifacts.md).

```bash
puzuo train ./recipes/review/model.yaml
```

| Argument | Default | Description |
| --- | --- | --- |
| `model` | Required for a new run | Recipe YAML or its directory. Omit when resuming from a snapshot with `--resume RUN` |
| `--device` | Auto (CUDA or CPU) | torch device. Use `--device cpu` for CPU |
| `--save-steps` | From yaml | Save training state every N optimizer steps |
| `--eval-steps` | From yaml | Validate every N steps; requires `data.validation` |
| `--max-steps` | From yaml | Cap on **total** optimizer steps, including steps already completed |
| `--resume` | None | Resume training from a saved checkpoint directory |

Command-line overrides apply to this run. You can reuse the original recipe for later runs.

### Versioned runs

Each training run creates a new version directory under `<output>/vN/`; `N` increments automatically and **old versions are never overwritten**. On success stdout contains only the absolute directory path. Use it for `evaluate` and `export`.

```
/path/to/outputs/review/v3
```

### Resuming from a checkpoint

```bash
puzuo train --resume outputs/review/v3 --max-steps 400
```

The run supplies all recorded data splits. If the backbone weights moved, point `--base DIR` at their new location. Supplying a model YAML also verifies that recipe against the run. Both forms create a new version.

`--max-steps` is the total step count (including completed steps), not "how many more steps to train".

### Distributed training

Use `--gpus 0,1` to select visible devices or `--gpus auto` for all of them. Direct `torchrun` launches also work. Full tuning prefers FSDP2. LoRA and head-only tuning default to DDP. Preserve the strategy and world size on resume. See [distributed training](assembly.md) for multi-host, offload and ZeRO examples.

```bash
puzuo train recipes/assembly/model.yaml --gpus 0,1 --save-steps 1 --max-restarts 1
torchrun --nproc_per_node=2 -m puzuo train ./recipes/review/model.yaml
```

### Common errors

| Error | Cause |
| --- | --- |
| `backbone.path is required` | The weight path in the yaml is still `null` |
| `training.eval_steps requires data.validation` | An eval interval is enabled but no validation split is configured |
| `... readout does not support shared-prefix training` | For independent questions, use `question-mean` or `question-last` to share prefixes |
| `resume definition differs in: component_code` | Component source code changed |
| CUDA out of memory | Lower `batch_size`, enable `gradient_checkpointing`, lower `max_prompt_tokens`, enable `bf16_autocast` |

---

## `runs`

Use `train --resume RUN --best`, `evaluate RUN --best` or `export RUN --best` to select the best validation checkpoint. See [experiments and workbench](workbench.md) for tags, filters, comparisons, reports, `sweep` and `dashboard`.

```bash
puzuo runs list
puzuo runs list ./outputs --json
puzuo runs show outputs/review/v3
```

Search from the working directory by default, or pass a project or output directory. Results include each run with a `run.yaml` snapshot, its latest saved optimizer step, whether the latest checkpoint contains the files for resume, the default deployment directory `export/`, and saved evaluation reports. Resume also checks inputs and environment when it actually loads the checkpoint. Reports can be discovered in the run root and under `reports/`. For other `evaluate --output` destinations Puzuo records the path when the run directory is writable. Output printed only to stdout has no report file.

`runs show` reads the latest logged optimizer step, loss and throughput from `logs/metrics.jsonl`. It includes the logical size of each prepared view and the most recently saved evaluation, ordered by the report’s UTC `saved_at` time. Its checkpoint step may differ from the latest training step. For each split and question type it shows question count, accuracy and the temperature actually applied. For `score` it also shows expected-level MAE. Save a report with `puzuo evaluate outputs/review/v3 --output outputs/review/v3/reports/validation.json` to make it available here.

`Running` means the local owner process is present. Terminal states include `Completed`, `Paused`, `Failed` and `Interrupted`. Without a final event or confirmed live process, the status is `Unfinished`.

## `cache`

Set `PUZUO_CACHE` to an absolute directory to isolate Puzuo for one project or job. Both training and cache maintenance use this root. With the variable unset, Puzuo uses `$XDG_CACHE_HOME/puzuo` or `~/.cache/puzuo`.

```bash
puzuo cache size
puzuo cache prune --older-than 30 --dry-run
puzuo cache prune --older-than 30
```

Size shows published entries and their logical file sizes under `prepared`, `features` (frozen readout vectors) and `verified-weights` in the active Puzuo cache. The latter contains verification metadata. Prune defaults to entries whose files were last modified at least 30 days ago. Use `--older-than 0` for all ages and `--kind prepared`, `--kind features` or `--kind verified-weights` to narrow the scope. A dry run prints the selection totals. Actual pruning needs exclusive access and fails if a cache-consuming job is active. This cache is shared across projects. The reported byte count is the logical size of the selected entries. Runs with data snapshots retain their prepared files after pruning.

## `evaluate` · evaluation and temperature calibration

```bash
puzuo evaluate ./outputs/review/v3 --split test --device cuda:0 \
  --predictions ./reports/test-predictions.jsonl
puzuo evaluate outputs/review/v3 --data new.jsonl
puzuo evaluate outputs/review/v3 --split validation,test --predictions "reports/{split}.jsonl"
puzuo evaluate outputs/review/v3/export --data data/example/validation.jsonl \
  --compare outputs/review/v3/export-int8
```

| Argument | Default | Description |
| --- | --- | --- |
| `directory` | Required | Run directory, specific checkpoint, or export directory |
| `--split` | `validation` | Recorded train, validation, test or calibration set. Separate multiple names with commas |
| `--data FILE` | None | Labeled JSONL. Required for an export and mutually exclusive with `--split` |
| `--compare EXPORT` | None | Compare a second export on the same `--data` |
| `--base` | From the artifact record | Local weight location (for when you switch machines) |
| `--verify-weights` | Off | Recompute the SHA-256 of every weight file |
| `--json` | Automatic for redirected stdout | Print the complete JSON report on a terminal |
| `--output` | None | Save the complete JSON report to this path |
| `--predictions` | None | **New** file path; writes per-question prediction JSONL |
| `--batch-size` | `1` | Must be a positive integer |
| `--device` | Auto (CUDA or CPU) | torch device |

Constraints:

- Output files must have distinct, new paths. A multi-split report groups metrics under `splits` and records each source and SHA-256. For multiple splits, include `{split}` in the predictions path.
- With `--split calibration`, no separate temperature is fitted (the split is itself the calibration set)

Export evaluation loads the artifact's weights and saved temperatures. The report flags `calibration_overlap` if the data matches the artifact's calibration split. Supply a labeled JSONL file directly.

### Temperature calibration

As long as the run has a `calibration` split, `evaluate` **automatically** searches for temperatures on the calibration set: over `logspace(-1, 1, 81)` (0.1 to 10, 81 log-spaced points), it independently picks, for each question type, the value that minimizes the calibration loss. The `temperature` field in the report looks like:

```json
{"default": 1.0, "noul": 0.83, "choice": 1.2, "score": 0.95}
```

Pass a training-checkpoint evaluation report to `export --evaluation` to reuse the temperatures. Export can also fit them directly on the configured calibration set.

### Report contents

- `confidence_coverage` reports the count, coverage and error rate at each top-option probability threshold. When no questions pass, the error rate is `null`. For score questions, errors use the most probable level.
- Export evaluation records weight file bytes and peak CUDA allocations. With `--compare`, it reports comparable question counts, answer agreement and the mean absolute change in top-option probability.
- Per-question-type accuracy, negative log-likelihood and Brier score. Ordered scoring also reports expected-level MAE.
- `temperature`: the temperatures applied in the report
- `choice_order`: when `evaluation_pair_fraction` is configured, reports `flip_rate` (the fraction where the winner changes after reordering) and `mean_js` (mean JS divergence)
- `head` names the scoring head. `trainable` and `backbone_tuning` identify the training target and backbone update method.
- `artifact_id`: bound to the selected checkpoint; `export` verifies it

### Per-question prediction JSONL

`--predictions` writes one JSONL row per original question, including its ID, targets, winning option and probabilities.

---

## `export` · export and verification

```bash
puzuo export ./outputs/review/v3 --device cpu --output ./deploy/review
```

The terminal shows the source checkpoint, device, quantization, calibration method and temperatures. A successful export shows the model directory.

| Argument | Default | Description |
| --- | --- | --- |
| `directory` | Required | Run directory (uses the latest checkpoint) or a specific checkpoint |
| `--base` | From the artifact record | Local weight location |
| `--verify-weights` | Off | Recompute weight SHA-256 |
| `--output` | `<run>/export` | Use a new directory. Explicit `--format onnx` defaults to `export-onnx/` |
| `--format` | Recipe or `merged` | Registered exporter. Run `puzuo components list --kind exporters` to list available formats |
| `--format-options` | Recipe or plugin defaults | A JSON object checked against exporter parameters. Example `--format sharded --format-options '{"max_shard_bytes":536870912}'` |
| `--quantization` | Recipe | Native merged model in `bf16`, `fp16` or `int8` |
| `--precision` | Recipe | ONNX supports `fp32`, `fp16`, `int8`, `int4`, `awq` and `gptq` |
| `--best` | Off | Select the best saved validation checkpoint |
| `--average` | Recipe | `ema`, `swa` or `last:N`. Requires the corresponding state or enough checkpoints |
| `--verify` | Recipe | Compare the checkpoint and reloaded model using `export.verify`. Any failing task blocks publication |
| `--bundle` | Recipe | Add a model card, dependencies and instructions. With `--sample`, save the request and response |
| `--no-verify`, `--no-bundle` | Off | Skip verification or omit the extra bundle for this export only |
| `--sample` | None | Run one JSON request before publication |
| `--include-component-code` | Off | Copy the selected scoring head implementation into the export |
| `--evaluation` | None | Temperature-report path |
| `--device` | Auto (CUDA or CPU) | Device for merging, temperature fitting and sample inference |

With a calibration split, both manual export and automatic post-training merge fit temperatures for the selected checkpoint. Use `--evaluation` to reuse a report from the same checkpoint, deployment policy and calibration data. Use `--uncalibrated` for unit temperatures or `--sample request.json` to run inference on the staged export before publication.

`adapter` needs the original base and excludes `--verify`, `--sample`, averaging and quantization. Use `merged` for custom projection chains and multiple heads. See [format restrictions and verification thresholds](training-export.md#supported-artifacts).

Omitted flags inherit the recipe. The workbench offers separate controls for verification and packaging. In Python, import the API with `from puzuo import api`. Calling `api.export(run, verify=None, bundle=None)` inherits the recipe. Use `True` to enable a setting or `False` to disable it. Skipping verification omits the comparison report.

### Native merge

1. Loads the recorded backbone and scoring head (forces `sdpa`; no training-time attention kernel needed)
2. Folds LoRA deltas into the backbone for adapter training, uses the trained weights for full tuning, or the frozen backbone for head-only training
3. Writes the complete merged weights, tokenizer, scoring head, and decision-template configuration

Calibration and sample verification run on the export device. SDPA supports CPU deployment.

### Pre-flight validation

- The deployment template's attention mode must match the one used at training, otherwise it errors
- Weight fingerprints must match, including when `--base` points to relocated weights
- Component versions must still be supported

For the artifact structure, see [Artifacts & Deployment](artifacts.md).

---

## `infer` · local inference

```bash
puzuo infer --model ./deploy/review --request ./request.json --device cpu
```

| Argument | Default | Description |
| --- | --- | --- |
| `--model` | Required | The exported model directory, e.g. `v1/export/` |
| `--request` | Required | A single JSON request file |
| `--device` | Auto | `cuda:0` / `cpu`, etc. |
| `--attention-backend` | `sdpa` | Select an implementation supported on the serving device |

Overriding the deployment choice strategy uses unit temperatures.

Note: there is **no** `both` here — that is a training-time data strategy.

### Request format

```json
{
  "state": "The reference numbers on the two attachments do not match; the reviewer must resolve this before this afternoon's deadline.",
  "questions": {
    "needs_review": {
      "type": "noul",
      "instructions": "Does this request need manual review?",
      "criteria": {"false": "Not needed", "true": "Needed"}
    },
    "next_action": {
      "type": "choice",
      "instructions": "What should happen next?",
      "criteria": {"process": "Process directly", "return": "Return for more material", "review": "Route to manual review"}
    },
    "priority": {
      "type": "score",
      "instructions": "How urgent is it?",
      "criteria": ["Low", "Medium", "High"]
    }
  }
}
```

**Inference requests must not include `targets`.** Question types must be ones enabled in the deployment directory.

### Output shape

```json
{
  "model": "review",
  "answers": {
    "needs_review": {"type": "noul", "noul": 0.93},
    "next_action": {"type": "choice", "choice": "review",
                    "probabilities": {"process": 0.05, "return": 0.11, "review": 0.84},
                    "confidence": 0.76},
    "priority": {"type": "score", "score": 1.65,
                 "legend": {"0": "Low", "1": "Medium", "2": "High"},
                 "probabilities": {"0": 0.08, "1": 0.19, "2": 0.73},
                 "confidence": 0.61}
  },
  "usage": {"input_tokens": 862, "answered_questions": 3}
}
```

(Probability values are illustrative.)

| Question type | Fields |
| --- | --- |
| `noul` | `noul`: probability of true. **This is the only field** |
| `choice` | `choice`: winning option key; `probabilities`: per-option probabilities; `confidence` |
| `score` | `score`: **expected level value** (a float, not an index); `legend`: index → level text; `probabilities`; `confidence` |

`usage.input_tokens` is the sum of prompt tokens across all questions; `answered_questions` is the number of questions answered.

The two `confidence` values use different formulas:

- `choice`: `(winner probability − 1/number of options) / (1 − 1/number of options)` — i.e. "how far above a uniform distribution". Fixed at `1.0` when there is only one option
- `score`: `1 − probability-weighted distance from the mode / mean distance under a uniform distribution`, floored at `0`. The more the distribution concentrates on one level, the closer to 1

`score` returns the expectation rather than the mode because the levels are ordered — the expectation of "Low 0.08 / Medium 0.19 / High 0.73" is 1.65, which preserves more information than simply picking "High". If you want the mode, take the argmax of `probabilities` yourself.

### Python API

The CLI is just a thin wrapper; in a service, use the class directly:

```python
from puzuo.inference import DecisionModel

model = DecisionModel("./deploy/review", device="cpu")
result = model.predict(request)
```

`DecisionModel` loads once and can `predict` repeatedly — no need to reload for every question.

### pointwise inference

With `deployment.choice_strategy: pointwise` in the recipe, the exported model splits each choice question into binary classifications for the individual options. It aggregates scores back to the original question via a softmax over logit differences, following the training logic.

---

## Exit codes and error conventions

| Code | Meaning | Which commands |
| --- | --- | --- |
| `0` | Success | All |
| `1` | Cancelled or input ended before saving | `init` |
| `2` | Argument errors, config conflicts, invalid data | All (argparse's `parser.error` / `parser.exit(2)`) |
| `130` | Interrupted with Ctrl+C | `init` |

Argument errors use the following format on stderr.

```
puzuo <command>: error: <specific reason>
```

Recipe conflicts return exit code `2`. `puzuo check` never generates replacement edits, rewrites the file or starts training.

Unexpected exceptions (`ImportError`, CUDA errors, etc.) raise a full traceback, usually meaning a dependency or runtime environment problem.

---

## Related documentation

- Meaning and default of every yaml field → [Configuration Reference](reference.md)
- An end-to-end walkthrough from scratch → [Guide](guide.md)
- What is actually inside the artifact directories → [Artifacts & Deployment](artifacts.md)
