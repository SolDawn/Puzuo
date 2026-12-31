# Experiments and workbench

[Documentation](README.md) · [Model composition](assembly.md) · [Component catalog](catalog.md) · [Configuration](reference.md) · [Commands](commands.md) · [简体中文](../zh/workbench.md)

> [Assembly canvas](#assembly-canvas) · [Build, train and predict](#build-train-and-predict) · [Choose a checkpoint](#choose-a-checkpoint) · [Find, compare and report](#find-compare-and-report) · [Search combinations](#search-combinations) · [Python and file interfaces](#python-and-file-interfaces) · [Access](#access) · [Multiple files and GPUs](#multiple-files-and-gpus)

From the project root run `puzuo dashboard` and open the [local workbench](http://127.0.0.1:7860). The UI reads CLI and dashboard runs from disk. Browser assets ship in the wheel. No separate database, Node installation or CDN is required.

![Experiment overview with a tiny offline model](../../.github/assets/workbench.png)

Before the first run, open a project recipe from the overview or choose Train to review the device and step settings. Once a run exists, the overview shows training trends and recent experiments. Selecting a GPU opens its details without changing the training device.

Use `Ctrl+K` (`⌘K` on macOS) to find a page, recipe path or run. Navigate with the arrow keys and press Enter to open a result. Search across categories in Components, or select Backbones to see adapter source files, registered names and attention modes.

Choose **Pack index** in the component library to search by package, source or component and review the supported Puzuo range, installed versions and available updates. Set `PUZUO_INDEX` to use a [team index](../../examples/component-pack/README.md). Installation requires an explicit CLI command with a local wheel and its digest.

## Assembly canvas

![Layer transforms and per-task routes](../../.github/assets/canvas.png)

Open the [assembly recipe](../../recipes/assembly/model.yaml). Choose the primary checkpoint and optional frozen auxiliary models with compatible token IDs and attention modes. Choose Layers and enter `-1, -2` to combine the last two blocks in that order. Choose the fusion method. Drag a projector onto Add transform, then drag rows or use the up and down buttons to reorder them. Click a row to edit its own parameters, including repeated instances.

Find selected parts in the palette or **More → All component settings**. **Remove** drops an optional part from the draft. **Reset** clears an explicit setting. The × on a task also removes its head and loss overrides. Keep at least one task. If another layer references a transform, update that connection before removing it. Use **Undo** to restore a change. Saving requires an explicit action.

Split heads copies the shared head to each task. Click a head or loss in a task row to see available choices and reasons for disabled choices on that route, or drop a part directly onto a socket. A task can combine several weighted losses. Use inherited loss restores the global objective for that task. Connections follow the supported model stages automatically.

**Check shapes and conflicts.** Edges show batch B, sequence length L, active positions N, candidates C and feature width. Static checks use component declarations and local configuration. Red marks the conflicting nodes. Dashed amber outlines indicate downstream effects. Click a field with a line number to select its YAML line. For an `input_size` mismatch the canvas displays upstream and required widths, leaving constraints and connections intact.

**Inspect the draft.** Select **Inspect** and **Calculate estimates** to read training samples and construct modules on the meta device without loading backbone weights or saving the file. This executes component Python code. Use trusted projects only. Review trainable counts, shapes and per-device memory estimates. Initialization, communication and allocator overhead can raise the actual peak. Recalculate after edits.

**Diagram** opens a zoomable preview with standalone SVG export. Run the analysis first to include parameter counts. For a single `sequence` task, choose the `joint` template and `question-anchor` readout before selecting a decoder. Add the `token-labels` processor for raw token sequences. The decoder leaves these choices intact. Set tags to match the dataset. Use global NLL for the CRF.

Undo keeps up to 25 visual edits. Direct YAML input or opening another file resets this history. Reopen the dashboard after installing component packages. Static checks read declarations and the local layer count when available. Run Check before training to verify the data and model.

## Build, train and predict

1. Follow the [quick start](../../README.md#quick-start) to place local checkpoints in `weights/` and labeled JSONL in `data/`. Browse component capabilities, dependencies and restrictions. A project may supply its own `components/`.
2. Open a recipe or start a new one. Click the backbone to choose weights. Click or drag other parts into slots. Choose tasks, template, readout, head, attention mode and answer codes in order. Each template shows its layout. Changing an earlier choice preserves downstream selections and highlights conflicts. Disabled options show their reasons. Settings cover data, epochs, learning rate and selection. Direct YAML edits update the assembly. Visual edits reserialize YAML and discard comments and formatting.
3. **More → Execution plan** and **Check** read the draft without saving. The full check also inspects local model configuration and data. **Train** checks first. Conflicts block training. Confirm saving a new or modified draft before continuing to training settings. If the file changed on disk, download your draft and reload.
4. Start training. Inspect the job, charts, validation table and event log. The overview shows host GPU readings. Allocated bytes in a training series come from the training process. Hover to read step values. Long charts sample training and validation separately. Full records stay on disk.
5. Stop a dashboard training job to pause at an optimizer boundary. Resume into a new version. Dashboard training requires resumable checkpoints. Externally launched jobs are observable. Only the originating server can stop jobs it owns. Pause jobs before restarting the server, as detached processes stay outside its control.
6. Under Artifacts select the latest, best or a specific checkpoint. Evaluate, resume, export or download a ZIP. In Playground choose one or two exports, paste a request or import a JSON array or JSONL. Labeled records contribute only `state` and `questions`. Inspect probabilities and download the predictions as JSON.

Repeated loss spike notices appear at most once every 50 optimizer steps. The summary counts every warning. See `logs/events.jsonl` in the run directory for individual events.

## Choose a checkpoint

Replace the training section of the [example recipe](../../recipes/example/model.yaml), retaining `data.validation`.

```yaml
training:
  epochs: 8
  eval_steps: 2
  save_steps: 4
  save_total_limit: 2
  best_model:
    metric: nll
    mode: min
    weights: {choice: 2, score: 1}
  early_stopping:
    patience: 3
    min_delta: 0.001
```

- `accuracy` defaults to maximization. `nll`, `brier` and `expected_level_mae` default to minimization. Use `choice.nll` to target one task. Level error applies only to `score`.
- An unqualified metric averages applicable observed tasks equally. With weights, only listed tasks count. Each needs validation observations. The example minimizes `(2 × choice.nll + score.nll) / 3`. Training loss uses `training.task_weights` independently.
- Early stopping alone enables macro accuracy. Without `eval_steps`, selection runs at epoch boundaries. Patience counts validation checks. Only improvements strictly larger than `min_delta` reset patience. Every strict improvement still saves the best checkpoint. Ties keep the earlier step.
- With selection, `save_total_limit` must be at least 1. The trainer publishes the checkpoint before updating `checkpoints/best.json` and pruning. The latest and best survive even when distinct and the limit is 1. Early stops and pauses also save state.

```bash
puzuo train recipes/example/model.yaml
puzuo runs show outputs/review/v1
puzuo evaluate outputs/review/v1 --best --output outputs/review/v1/reports/best.json
puzuo export outputs/review/v1 --best
puzuo train --resume outputs/review/v1 --best
```

This example assumes the first version. Passing a run selects the latest checkpoint by default. `--best` requires selection metadata. Pass an explicit path such as `checkpoints/step-00000004` for an exact step. Resume respects the original epoch and scheduler limits. `--max-steps` includes steps already completed. After an interruption, resume from the last complete checkpoint with matching weights, data and runtime.

## Find, compare and report

```bash
puzuo runs tag outputs/review/v1 baseline lora --note 'First evaluation'
puzuo runs list outputs --search review --tag baseline --status Completed --sort created_at --desc
puzuo runs compare outputs/review/v1 outputs/review/v2 --split validation
puzuo runs report outputs/review/v1 outputs/review/v2 --output review.csv
```

Use `tag --remove TAG` or `--replace` to remove or replace tags. Notes live separately in `annotations.json`. Sort by `path`, `name`, `step`, `created_at`, `best`, `duration` or `throughput`. Sorting by best uses its numeric value. Check the metric and direction before interpreting the order.

Comparison selects the most recent saved report for the requested split. For `validation` it falls back to the last training validation. The last step, best step and evaluated step can differ. Save `evaluate --best --output` reports for both runs to compare selected checkpoints.

The first run is the baseline for components, configuration, quality, losses, throughput, timings and memory. Differences in evaluation data, counts, choice policy, calibration fingerprint or evaluation pair fraction suppress quality deltas. The report also flags differences in origin, step, training data, backend or device. Use `report` with one or more runs and a new `.json`, `.csv` or `.md` file. In the workbench, select several runs to overlay curves.

## Search combinations

Start with the [example experiment](../../experiments/example/experiment.yaml). Resolve `base` relative to the experiment file. Resolve weights and data relative to the base recipe. Each dotted axis lists complete values for a recipe field. Use the same data files across all trials. The recipe's `training.best_model` selects a checkpoint within a trial. The experiment's `objective` ranks trials. Keep the objectives aligned.

```bash
puzuo sweep experiments/example/experiment.yaml --dry-run
puzuo sweep experiments/example/experiment.yaml
puzuo sweep list
puzuo sweep show outputs/sweeps/readout-study
puzuo sweep resume outputs/sweeps/readout-study
puzuo sweep export outputs/sweeps/readout-study
```

- `grid` enumerates unique combinations. Use `search: random` with `trials: 4` and `seed: 42` for reproducible sampling without replacement from valid trials. Preflight still checks the whole space. A dry run lists exclusions without training or writing the experiment.
- The default queue runs on a single available GPU or CPU. Use `--devices cuda:0,cuda:1` for one independent trial per visible GPU. `--retries 1` allows one additional attempt. Compatible trials share prepared data and frozen-feature caches.
- Each `trials/<id>/` holds a recipe, log, status and runs. Use `save_total_limit` of at least 1 so interrupted trials can resume. Recovery skips completed trials and uses the latest resumable checkpoint when possible. Change `experiment.name` when changing the plan or inputs. Keep inputs fixed while jobs run.
- Each trial evaluates its selected or latest checkpoint. Use `best/model.yaml` directly with `check` or `train`. Set `--export-best` or `export_best: true` to export the winner after all trials succeed. Rank on validation and reserve a test split for the final evaluation.

## Python and file interfaces

```python
from puzuo import api

recipe = "recipes/example/model.yaml"
assert api.compatible({"heads": "mlp", "types": ["choice"]})["ok"]
report = api.check(recipe)
if not report["ok"]:
    raise ValueError(report["conflicts"])
run = api.train(recipe, device="cpu", max_steps=1)
api.annotate(run, tags=["baseline"])
api.evaluate(run, output=run / "reports" / "validation.json")
model = api.load_model(api.export(run))
print(api.compare([run])["runs"][0]["quality"])
```

Call `model.predict(request)` with a request dictionary. Use `api.components()`, `api.runs()` and `api.sweep(path, dry_run=True)` to discover, query and plan. Training, evaluation and export run in child processes and raise `subprocess.CalledProcessError` on command failure. See [component development](components.md) for interface versions and tests.

The [model](../../puzuo/schemas/model.schema.json), [experiment](../../puzuo/schemas/experiment.schema.json) and [event](../../puzuo/schemas/event.schema.json) schemas document the file interfaces. Event and metric streams are UTF-8 JSONL with `schema_version: 1`, `run_id`, UTC time, optimizer step and event name. This release uses `puzuo-run-v12` and `puzuo-training-state-v5`. Open older runs in their original environment.

## Access

The default loopback address `127.0.0.1:7860` grants local callers operator access. Set `PUZUO_DASHBOARD_TOKEN` on shared machines. Set a distinct `PUZUO_DASHBOARD_VIEW_TOKEN` for observers. `--read-only` disables writes and job creation for everyone. Viewers can read logs, predictions and model files. Operators can execute project Python.

To connect from another device on a trusted LAN, run the following command from the project directory.

```bash
puzuo dashboard --lan
```

Open the `Network` URL on the other device. Enter the `Token` shown in the terminal. The `Local` URL also requires sign-in. Each launch generates a new token unless you set `PUZUO_DASHBOARD_TOKEN`, which is never printed. When output is redirected, `Token file` points to a private temporary file containing the generated token. Add `--read-only` to share progress without granting operator access.

`--lan` listens on loopback and the private IPv4 address selected by the default route. Use `--port 0` to choose a free port. To select a specific interface, set `PUZUO_DASHBOARD_TOKEN` and replace `--lan` with `--host <private-ip>`.

The dashboard uses plain HTTP by default. Keep it off the public internet. Use an SSH tunnel or a TLS reverse proxy across networks. Jobs and their inputs remain under `.puzuo/jobs/`. See the [security policy](../../SECURITY.md). HTTP clients send `Authorization: Bearer <token>` and use `X-Puzuo: 1` on POST. `GET /api/state` returns a snapshot. `GET /api/events` streams updates via server-sent events.

## Multiple files and GPUs

In Data and training, add multiple files and assign relative sampling weights to training files. Validation inputs run in order. Append projectors and select a layer number to edit or remove an individual occurrence. Select visible GPUs at launch to use the same launcher as the CLI. Configure sharding, task heads and teacher lists in YAML.
