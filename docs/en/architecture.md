# Architecture overview

[Documentation](README.md) · [Component contracts](components.md) · [Component catalog](catalog.md) · [Configuration](reference.md) · [Commands](commands.md) · [简体中文](../zh/architecture.md)

> [Stages of a command](#stages-of-a-command) · [Source layout](#source-layout) · [Core design](#core-design) · [Where to extend](#where-to-extend) · [Suggested reading order](#suggested-reading-order)

This page is for reading or changing the source code. It describes the stages between a `model.yaml` and a deliverable model, where the code lives, and where the extension points are. If you only want to use the framework, the [getting started guide](guide.md) is enough.

## Stages of a command

```
model.yaml
  │  load, merge extends, resolve paths, expand defaults
  ▼
Configuration (Experiment / Definition)        puzuo/recipe/configuration.py
  │  collect component provides / requires and detect conflicts
  ▼
Plan (components + resolved + conflicts)       puzuo/core/contracts.py
  │  check / plan / components compatible inspect this before weights load
  ▼
Assembly (template, readout, backbone, heads, losses)  puzuo/recipe/assembly.py
  │  prepare data splits, record the run definition and fingerprints
  ▼
Training run (snapshot, checkpoints, metrics, events)  puzuo/training/ + puzuo/runs/
  │  evaluate and export read the checkpoint. Use --verify to compare predictions.
  ▼
Export directory (config, weights, optional verification report)  puzuo/export.py + puzuo/artifacts/
  │
  ▼
puzuo infer / puzuo.api.load_model             puzuo/inference.py
```

Key conventions:

- **Preflight does not load weights.** `puzuo check`, `puzuo plan` and `puzuo components compatible` rely on component declarations and the recipe itself. Most problems become structured conflicts during assembly instead of tensor shape errors during training.
- **A training run is an immutable snapshot.** Each `train` creates `v1`, `v2`, and so on, holding the resolved recipe, data views, component fingerprints and checkpoints. Evaluation and export read the same snapshot, which keeps comparisons and resume safe.
- **Export verification is optional.** `puzuo export --verify` loads the checkpoint and the exported directory separately, compares predictions and probability drift on the validation split, and writes the result to `export/reports/verification.json`.
- **Python API and CLI share one implementation.** `train`, `evaluate` and `export` in `puzuo/api.py` invoke the CLI in a subprocess so CUDA contexts and distributed state never leak into the caller. Use `load_model` when you want the model object directly.

## Source layout

| Directory | Responsibility |
| --- | --- |
| `puzuo/recipe/` | Recipe loading and merging, defaults, compatibility checks, discovery, drafts, fingerprints and model directories |
| `puzuo/core/` | Component registry and discovery, capability contracts (`Plan`, `Conflict`), backbones and readouts, tasks and heads, templates, extensions and plugin interfaces |
| `components/` | Bundled component implementations. Each file exports `COMPONENTS = {name: factory}`; packaged as `puzuo.components` |
| `puzuo/data/` | JSONL reading, validation, splits, token-label data and data tools |
| `puzuo/training/` | Training loop, batching and scheduling, metrics recording, checkpoints, sharding and parallelism, OOM retries, streaming, shared prefixes |
| `puzuo/runs/` | Run directories, snapshots, checkpoint discovery, comparison, reports and cleanup |
| `puzuo/sweeps/` | Combination search planning, engine and execution |
| `puzuo/artifacts/` | Native, portable and checkpoint exports, model cards, verification reports, deployment formats and conversion |
| `puzuo/cli/` | Command dispatch and subcommand entry points, imported lazily for fast startup |
| `puzuo/dashboard/` | FastAPI service and native ES module frontend: recipe editor, assembly canvas, tensor diagram, training monitoring, inference testing |
| `puzuo/plugins.py` | Type protocols for component authors |
| `puzuo/api.py`, `puzuo/workflow.py` | Public Python interfaces |
| `puzuo/schemas/` | JSON Schemas for recipes, experiments, training, events and decisions |
| `docs/` | Repository documentation in Chinese and English; the website copies live in the separate [`Puzuo/puzuo.github.io`](https://github.com/Puzuo/puzuo.github.io) repository |

Every document under `docs/` starts with navigation links. Start from the [documentation index](README.md) and pick the page matching your task.

## Core design

**Components compose through capability negotiation.** Each component declares what it provides (`provides`) and requires (`requires`): a readout needs `backbone.hidden_states`, and a candidate readout also needs `template.candidate_positions`. `puzuo/recipe/compatibility.py` collects those declarations and produces a list of conflicts, each with a code, message and affected fields. Components may also declare `interface_version` and a `requires_puzuo` range. Versions are defined in `puzuo/formats.py` and `puzuo/core/extensions.py`.

**Component discovery has a static and a dynamic step.** `puzuo/core/catalog.py` first reads `COMPONENTS` dictionaries and class declarations through the AST for component listing, compatibility queries and generated docs without importing or executing component code. Modules load on demand during assembly. A project's `components/` directory overrides bundled components, and third-party packages register through the `puzuo.components` entry point. Static inspection understands literal declarations and same-file single inheritance; dynamic factories are validated by `puzuo components check` in a trusted project.

**Runs are traceable.** Each run records the resolved configuration, data split views, component snapshot and fingerprints. Checkpoints carry training-state identity, and resume, export and evaluation verify it so a mismatched configuration or version fails early.

**Inference reads a self-contained export directory.** The export contains the model configuration, weights and required runtime code and does not depend on training-time source paths. Native exports load directly through `puzuo infer` or `puzuo.api.load_model`. Portable and ONNX exports are checked against native logits before publishing.

## Where to extend

| Task | Where to change | Docs |
| --- | --- | --- |
| Add a backbone adapter | `components/backbones/`, declare `model_types` and `COMPONENTS` | [Components](components.md) |
| Add a readout, head or loss | `components/readouts/`, `components/heads/`, `components/losses/` | [Catalog](catalog.md) |
| Add a question type or decoder | `components/tasks/`, `components/decoders/` | [Assembly](assembly.md) |
| Add an exporter | `components/exporters/` | [Training and export](training-export.md) |
| Change recipe fields or validation | `puzuo/recipe/configuration.py`, `puzuo/recipe/compatibility.py`, `puzuo/schemas/model.schema.json` | [Configuration](reference.md) |
| Change the training loop, parallelism or saving | `puzuo/training/` | [Multiple GPUs and recovery](assembly.md) |
| Change the workbench UI | `puzuo/dashboard/` | [Workbench](workbench.md) |
| Change docs | Update `docs/en/` and `docs/zh/` together; website sources live in [`Puzuo/puzuo.github.io/handbook/`](https://github.com/Puzuo/puzuo.github.io/tree/main/handbook) | [Contributing](../../CONTRIBUTING.md) |

When adding a bundled component, update both `DEFAULT_COMPONENT_FILES` in `puzuo/core/component_manifest.py` and the `package-data` entry in `pyproject.toml` so source installs and wheels ship the same files.

## Suggested reading order

1. Read `recipes/example/model.yaml` and `recipes/assembly/model.yaml` to see what a recipe can express.
2. Follow `puzuo/recipe/configuration.py` → `puzuo/recipe/assembly.py` → `puzuo/training/runner.py` for one complete path.
3. For a component you do not recognise, run `puzuo components show <slot>/<name>` to inspect its declaration and parameters, then open the small file under `components/`.
4. To see how the UI works, start from `puzuo/dashboard/server.py` and `puzuo/dashboard/static/`.
