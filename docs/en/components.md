# Components & Extensions

[Documentation](README.md) · [Recipes](../../recipes/README.md) · [Component catalog](catalog.md) · [Configuration](reference.md) · [Commands](commands.md) · [简体中文](../zh/components.md)

How Puzuo's composability works, and how to add your own pieces.

Run `puzuo components show candidate-last` to inspect a component, then `puzuo components compatible --readout candidate-last --backbone qwen3` to narrow the choices. Give custom head classes a one-line docstring to describe their purpose in listings. Static discovery supports direct class declarations, single inheritance within one file and literal capability declarations. For dynamic factories or imported base classes, run `puzuo components check` in a trusted project.

---

## Contents

- [Five execution stages](#five-execution-stages)
- [Capability negotiation](#capability-negotiation)
- [Component directory layout and resolution](#component-directory-layout-and-resolution)
- [backbone adapters](#backbone-adapters)
- [Question types in the recipe](#question-types-in-the-recipe)
- [Templates](#templates)
- [Readouts](#readouts)
- [Scoring heads](#scoring-heads)
- [Define project components](#define-project-components)
- [Project component directories and version sync](#project-component-directories-and-version-sync)
- [Interface versions](#interface-versions)

---

## Five execution stages

A single forward pass is split into five stages, with the supported question types selected by the model recipe:

| Component | Responsibility | Input → output |
| --- | --- | --- |
| **template** | Renders material + question + options into a prompt and tokenizes it | JSON → token sequence + scoring positions |
| **task** (question type) | Defines option semantics, label encoding, loss, metrics, and decoding | annotations → training targets; logits → structured answers |
| **backbone** | Loads open-source weights and produces hidden states | tokens → hidden states |
| **readout** | Extracts the one (or several) vectors to score from the hidden states | hidden states → feature vectors |
| **head** (scoring head) | Maps feature vectors to a score for each answer position | features → logits |

Data flow:

```
JSON ──template──▶ tokens ──backbone──▶ hidden ──readout──▶ features ──head──▶ logits ──task──▶ answer
                     │                                                              ▲
                     └──────────────── scoring positions / label layout ────────────┘
```

The key point is that **the template and the task jointly determine how many answer positions there are and where the scoring positions sit**; the readout and scoring head must match. Puzuo does not rely on documentation conventions for this — every component explicitly declares which capabilities it provides and requires, and assembly checks them item by item.

---

## Capability negotiation

Every component carries two sets of strings:

- `provides`: what I can offer
- `requires`: what I need

`puzuo check` collects the selected components’ `provides` and checks each component’s `requires`. Conflicts identify the cause, related fields and missing capabilities.

When adding a component, document input and output shapes, supported tasks and limits. Declare dependencies that can be checked before loading weights so the palette can explain unavailable choices. Test at least one compatible and one conflicting combination. For conflicts detectable from declarations, compare discovery with the full check and verify that checking leaves the recipe unchanged.

### Built-in capability list

| Capability | Provided by | Meaning |
| --- | --- | --- |
| `backbone.hidden_states` | backbone | Produces per-token hidden states |
| `backbone.output_embeddings` | backbone | Provides language-model output embeddings for `token` initialization on compatible decoders |
| `backbone.attention.causal` / `.prefix` / `.blocks` / `.bidirectional` | backbone | Supports that attention mode |
| `backbone.packed` | backbone | Supports shared-prefix packing |
| `task.options` | task | Can parse `criteria` into an option list |
| `task.answer_rows` | task | Can provide the answer-row layout |
| `task.noul` | task | The `noul` question type is enabled |
| `task.pointwise` | task | An enabled question type supports per-candidate expansion |
| `task.reorder` | task | An enabled question type supports option reordering |
| `task.ordered` | task | An ordered question type is present (ordinal loss available) |
| `task.choice_only` | task | Only `choice` is enabled |
| `task.score_only` | task | Only ordered `score` questions are enabled |
| `template.token_ids` | template | Produces token sequences |
| `template.token_labels` | template | Answer codes tokenize to a single token |
| `template.token_offsets` | template | The tokenizer provides token offsets (fast tokenizer) |
| `template.question_positions` | template | Marks a scoring position for each question ID in a joint prompt |
| `template.candidate_positions` | template | The template marks a scoring anchor for every candidate |
| `template.material_boundary` | template | Declares a material section with `material(...)` |
| `readout.question_features` | readout | Produces whole-question features |
| `readout.candidate_features` | readout | Produces per-candidate features |
| `readout.packed` | readout | Supports shared-prefix training |
| `head.option_scores` | head | Can score answer positions |
| `head.question_scores` | head | Can score whole-question features |
| `head.candidate_scores` | head | Can score per-candidate features |

### requires of the built-in components

| Component | requires |
| --- | --- |
| backbone | `template.token_ids` |
| task | `head.option_scores` |
| template | `task.options`, `task.answer_rows` |
| readout (whole-question) | `backbone.hidden_states` |
| readout (per-question anchor) | `backbone.hidden_states`, `template.question_positions` |
| readout (per-candidate) | `backbone.hidden_states`, `template.candidate_positions`, `template.token_offsets`, `task.choice_only` |
| head | The matching feature capability; with `token` initialization, also `template.token_labels` and `backbone.output_embeddings` |

### Custom capabilities and reserved prefixes

Custom components may declare **their own** capability names to express extra prerequisites. For example, a head that needs special backbone support:

```python
class MyHead:
    interface_version = 1
    requires = {"mycompany.rotary_variant"}
```

The matching backbone adapter declares `provides = {"mycompany.rotary_variant"}` and the two pair up; if they don't match, `check` states exactly which capability is missing.

**Restriction**: a custom component's `provides` must not contain capability names starting with `backbone.`, `task.`, `template.`, `readout.`, or `head.` — these carry built-in semantics and are reserved for the framework itself to declare. Violations report:

```
head 'my-head' declares reserved capabilities: head.option_scores
```


---

## Component directory layout and resolution

Project and shipped components share the same contracts. The tree illustrates three directories. See [all 31 groups](catalog.md).

### Directory structure

Run `puzuo components init` for a managed copy or create individual directories as needed.

```
components/
├── heads/                # .py    scoring heads
│   ├── linear.py             # linear, candidate-linear
│   ├── mlp.py                # mlp, candidate-mlp, candidate-set
│   ├── cosine.py
│   ├── mixture.py            # gated-mixture
│   └── ordinal.py
├── templates/            # .jinja templates
│   ├── independent/
│   │   └── independent.jinja
│   └── joint/
│       └── joint.jinja
└── labels/               # .json  answer code tables
    └── standard.json
```

Put each template directly under its question layout. Use its declared name in the recipe, such as `template: independent`. Template names must be unique across both layouts within a component directory.

File extensions are a hard convention:

| Directory | Extension | How it is referenced |
| --- | --- | --- |
| `labels` | `.json` | Top-level JSON `name` |
| `templates` | `.jinja` | `name` in the opening Puzuo comment |
| `heads` | `.py` | By the **public name in `COMPONENTS`** |

Component references use declarations. Keep the declaration when moving a file to keep existing recipes working. Public names must be unique within each group. A template starts with a header like this.

```jinja
{# puzuo
name: independent
-#}
```

### Declaration rules for Python components

Extension authors can import the optional head typing protocols from `puzuo.api`.

Every `.py` file (or directory containing `__init__.py`) must have a literal dict at **module top level**:

```python
COMPONENTS = {"my-head": MyHead}
```

Rules:

- It must be a non-empty dict literal, and keys must be string constants (no variables, concatenation, or comprehensions)
- Names may only match `[a-zA-Z0-9][a-zA-Z0-9_-]*`
- No duplicate names within the same file
- **Within the same directory and the same category, public names must be globally unique.** Two files both declaring `my-head` report `multiple implementations for heads/my-head`
- The public name is **completely unrelated** to the file name or class name. If `heads/foo.py` declares `COMPONENTS = {"bar": X}`, you reference it as `head: bar`
- One file may declare multiple components

Resolution does a **static AST scan first**, then imports: the framework reads the source to find all `COMPONENTS` declarations, locates the single matching file, and only then actually imports it. So a file with a syntax error does not prevent other components from being listed — `components list` just marks it `[invalid]` with the reason attached.

### Project root

Lookup starts at the recipe, checks ancestors for a Git repository or `pyproject.toml`, then looks for an ancestor containing `recipes/`. Flat projects use the recipe directory. Project components and bundled defaults can be combined. Use `sources` to resolve ambiguous names and opt into installed packs.

---

## backbone adapters

The checkpoint's `config.json` selects the framework adapter by `model_type`. See the [checkpoint list](reference.md#supported-checkpoints) for the supported architectures and attention modes. Qwen3.5 and Gemma 3 adapters can load the text decoder from their composite checkpoints. Set `backbone.path` and optionally `backbone.attention` in the recipe.

Each adapter defines its LoRA targets, supported attention modes, and shared-prefix behavior. Qwen2 provides a FlashAttention backend for `blocks`. Qwen3.5 handles recurrent state for its linear-attention layers and supports shared prefixes under `prefix` and `blocks`.

Create an adapter with `puzuo components new backbone orchard`. Declare `model_types` and target modules. Choose `backbone.adapter` for overlapping model types. See the [standalone pack](../../examples/component-pack/README.md).

Bundled adapters live in [components/backbones](../../components/backbones/) by model family. See [Qwen3](../../components/backbones/qwen3.py) for a decoder, [Mistral](../../components/backbones/mistral.py) for sliding windows and [BERT](../../components/backbones/bert.py) for an encoder. For helpers, use a package and relative imports as in [Qwen3.5](../../components/backbones/qwen3_5/). A family can register several model types, such as `gemma3` and `gemma3_text`.

For project adapters, import the base class from `puzuo.plugins` and declare a literal `COMPONENTS` mapping in `components/backbones/`. Run `puzuo components test backbone orchard --weights /path/to/weights`. Only adapters shipped with the framework need entries in both `puzuo/core/component_manifest.py` and `pyproject.toml`.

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

## Templates

Templates use the Jinja variables below. The component header declares the name and may include `syntax: jinja`. Define runtime markers under `prompt` in `model.yaml`, then place them in the template where the model needs them.

```yaml
template: independent
prompt:
  score_anchor: "<|fim_suffix|>"
  material_separator: "<material_end>"
  binary_text:
    "false": "Incorrect"
    "true": "Correct"
```

```jinja
{# puzuo
name: independent
syntax: jinja
-#}
{{ input.material }}
{{ markers.material_separator }}
{{ question.text }}
{% for option in options %}
{{ option.label }}. {{ option.text }}{{ option.end }}
{% endfor %}
{% if question_last %}{{ question.anchor }}{% endif %}
```

| Variable | Value |
| --- | --- |
| `input.material` | Material text used in both layouts |
| `question.text`, `question.anchor` | Preformatted question text and a placeholder for the scoring token |
| `options` | Ordered options with `key`, `label`, `text` and `end`. Place `end` after the option text for candidate readout |
| `questions` | Joint-layout questions. Each has `id`, `text`, `options` and `anchor` |
| `candidate.text`, `binary_text` | Candidate text and the false/true display strings for pointwise choices |
| `model_type`, `question_last`, `markers.material_separator` | Backbone type, final-token scoring flag and configured material boundary |

Use one scoring placeholder per joint question, or put it at the very end with `question-last`. The tokenizer must encode the score marker as a single token when the readout uses it. Only `prefix` and `blocks` require a material separator rendered exactly once. For other modes and readouts the markers are optional. Keeping the bundled defaults preserves existing prompt text, and setting an unused marker to null suppresses its placeholder. `prompt.chat_system` applies the backbone tokenizer's chat template around the rendered prompt. It accepts text, a model-type mapping, or null. Use `puzuo check` to inspect token positions before training.

The deployment pack stores this file as `prompt.jinja` and resolves markers and chat settings in `decision_config.json`.

## Readouts

Set `readout` to a registered name in `model.yaml`.

| Name | Features passed to the head |
| --- | --- |
| `question-mean` | Mean of valid token states for an independent question |
| `question-last` | State of the final scoring token for an independent question |
| `candidate-last` | One state at the end of each candidate option |
| `question-anchor` | One state per question at its anchor in a joint prompt |

`question-mean` and `question-last` support shared-prefix training. Create a readout with `puzuo components new readout pooling` and test it against the [public contracts](../../puzuo/plugins.py).

---

## Scoring heads

### Factory interface

A scoring head component is a **factory**, not an `nn.Module`. It validates options and builds the module; the weights live in the built module.

| Member | Required | Notes |
| --- | --- | --- |
| `interface_version = 1` | Yes | |
| `validate(options)` | Yes | Validates options; raise `ValueError` if invalid |
| `build(input_size, output_size, options)` | Yes | Returns an `nn.Module` |
| `candidate_only` | No | `True` means it can only score per-candidate features |
| `score_candidates(module, features)` | Conditional | **Must** be implemented when `candidate_only=True` |
| `output_rows(label_count)` | No | Overrides the number of output rows; defaults to `label_count` |
| `supports_token_initialization` | No | `initialization: token` is only allowed when `True` |

`input_size` is the backbone's `hidden_size`; `output_size` is the total number of answer rows. The built module is moved with `.to(device, dtype=torch.float32)` — **the scoring head always runs in fp32**, even when the backbone is bf16.

### Minimal example

```python
class TanhHead:
    interface_version = 1

    def validate(self, options):
        width = options.get("width", 32)
        if options.keys() - {"width"} or type(width) is not int or width < 1:
            raise ValueError("example-tanh accepts a positive integer width")

    def build(self, input_size, output_size, options):
        from torch import nn

        width = options.get("width", 32)
        return nn.Sequential(
            nn.Linear(input_size, width), nn.Tanh(), nn.Linear(width, output_size)
        )


COMPONENTS = {"example-tanh": TanhHead}
```

### Per-candidate scoring heads

Per-candidate features have shape `(batch, candidates, hidden)`, while a plain `nn.Module` expects `(batch, hidden)`. So a per-candidate head must define how the module applies to each candidate:

```python
class SharedRowHead:
    interface_version = 1
    candidate_only = True

    def validate(self, options):
        if options:
            raise ValueError("shared-row takes no options")

    def output_rows(self, label_count):
        return 1  # All candidates share one row of weights

    def build(self, input_size, output_size, options):
        from torch import nn

        return nn.Linear(input_size, 1)

    def score_candidates(self, module, features):
        return module(features).squeeze(-1)


COMPONENTS = {"shared-row": SharedRowHead}
```

`output_rows` returning `1` is the key: it tells the framework the head needs just one row of weights, not one per answer position. The built-in `candidate-linear` uses this pattern; `linear` uses an independent row per position.

A head that uses the number of valid options declares `uses_option_counts = True`. Its question module accepts `forward(features, counts=None)`, or its candidate factory accepts `score_candidates(module, features, counts=None)`. The counts tensor has one integer per question on the scoring device, from 1 through the available number of levels or candidate columns. Use `None` only when every column in every row is active. Related head factories can share a file by declaring their public names in the same `COMPONENTS` dictionary.

A factory can implement `validate_rows(rows)` when it requires a particular row layout. It receives the output row indices for each task in answer-code order and raises `ValueError` for an incompatible mapping. Puzuo checks this when assembling a recipe and loading an export.

### token initialization

To support initialization from the backbone's word embeddings, both conditions must hold:

- The factory declares `supports_token_initialization = True`
- `build` returns **exactly** a `torch.nn.Linear` (not one wrapped in a `Sequential`)

The framework copies the embedding rows corresponding to the answer codes into `head.weight` and zeroes the bias. The codes must tokenize to a single token, otherwise the preparation stage errors.

---

## Define project components

### 1. A single file in a project component directory

Put a Python file in its category directory and declare its public names in `COMPONENTS`. Put Jinja templates and JSON files in their respective directories and declare `name`.

```yaml
# Select the head in components/heads/example_tanh.py.
template: independent
head:
  name: example-tanh
  options:
    width: 64
```

The source checkout ships this head as `components/heads/example_tanh.py`. Wheels omit it; copy the file into your project's `components/heads/` directory to use it from an installed package.

### 2. A Python package in a project component directory

Keep related code and resources in one package and expose its public components through `COMPONENTS` in the package entry.

```text
components/heads/custom/
├── __init__.py          # COMPONENTS = {"my-head": MyHead}
└── layers.py
```

Select it with `head: my-head`.

`puzuo check` reports the selected sources in `component_sources`.

---

## Project component directories and version sync

### Why keep your own components

Every head in the project uses the same registration and interface. Edit `components/heads/linear.py` in place to keep selecting it with `head: linear`, or register a new name in the same directory. Commit your project’s components to keep your edits across package upgrades.

```bash
puzuo components new head my-head
puzuo components check
```

In `recipes/example/model.yaml`, set `head: my-head` and run `puzuo check recipes/example/model.yaml` to verify the selected components. Commit the root `components/` with the recipe to share it with your team.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="../../.github/assets/puzuo-extension.svg#still">
  <img src="../../.github/assets/puzuo-extension.svg" alt="The my_head.py file declares MyHead under the public name my-head in COMPONENTS, then model.yaml selects that name from the project component directory" width="100%">
</picture>

### The components.yaml baseline

For a full managed copy, run `puzuo components init` in the project root before adding local components. It creates the baseline used by the synchronization workflow below. The first `components new` also initializes the directory when it is absent.

`components.yaml` keys its `components` by `group/name` and records the relative source path for each one. The `files` section records SHA-256 digests for sources and supporting files. Several names can share one source and its supporting files.

### Sync workflow

```bash
# 1. After upgrading puzuo, look at the differences first
puzuo components status

# 2. If there are conflicts, inspect the content
puzuo components status --diff

# 3. Merge (only touches unmodified files)
puzuo components update

# 4. Confirm the components are still valid
puzuo components check

# 5. Confirm your recipes are still compatible
puzuo check ./recipes/review/model.yaml
```

For `update`'s merge strategy, see the [Command Manual](commands.md#components--manage-project-components). The core promise: **files you modified are never overwritten automatically**; conflicting files are kept as-is for you to handle.

### Rename detection

After a local move, `status` compares public names and reports `renamed-local` with both paths. If the bundle also changes the component, `update` reports a conflict and preserves the local files. When the bundle moves a component, `update` installs its replacement before removing the unmodified original, provided the destination is clear.

### Cleaning up files removed upstream

```bash
puzuo components update --prune
```

Pruning removes a local copy only when Puzuo drops the corresponding bundled component and the local file still matches its baseline.

---

## Interface versions

All 31 groups currently use interface version 1. See [kinds.py](../../puzuo/core/kinds.py) for the authoritative list. Python components declare `interface_version = 1`.

Version numbers are written into artifact records. Loading an old artifact checks whether the version is still supported; a mismatch refuses to load rather than forcing a run — avoiding interpreting old weights with a component whose semantics have changed.

This means: **interface version changes are breaking**. If an interface version mismatch is reported after upgrading puzuo, you must update the component to the new interface and retrain; old artifacts cannot be reused directly.

---

## Related documentation

- Configurable options of each built-in component → [Configuration Reference](reference.md)
- All `components` subcommands → [Command Manual](commands.md#components--manage-project-components)
- How component source is fingerprinted → [Artifacts & Deployment](artifacts.md)

## Write an exporter

Copy the [working TorchScript example](../../examples/exporter/components/exporters/traced.py) to `components/exporters/traced.py` in your project. Keep the module-level `COMPONENTS` mapping and declare `interface_version = 1`. Discovery reads literal declarations. Selection and export execute Python, so install only trusted components.

```bash
mkdir -p components/exporters
cp examples/exporter/components/exporters/traced.py components/exporters/
puzuo components show exporters/traced
puzuo export outputs/review/v1 --format traced --format-options '{"freeze":true}' --verify --bundle
```

The example handles independent questions with causal attention. After training the base recipe, the command publishes the native package and `traced/classifier.pt` under `outputs/review/v1/export-traced/`. Load the latter with `torch.jit.load`. Select the plugin before training with `export: {format: {name: traced, freeze: true}, verify: true}`. Python users can call `api.export(run, format="traced", format_options={"freeze": True}, verify=True)`.

### Choose an interface

| `export_kind` | Required method | Use case |
| --- | --- | --- |
| `native` (default) | `save(save_merged, arguments, options)` | Call `save_merged(**arguments)` to adjust native sharding or add files. Existing v1 plugins keep this interface. |
| `portable` | `convert(context, options)` | Read `context.native` and write a standalone artifact in the existing `context.output` subdirectory. Verification also requires `load_logits`. |
| `checkpoint` | `save_checkpoint(context, options)` | Create `context.output` and write files from `context.checkpoint`. Excludes verification, samples, averaging and quantization. |

- Declare `parameters` for type, range, required-field and default checks. Optionally implement `validate(options)` for cross-field constraints, `validate_plan(spec, training, options)` for structure checks and `preflight(definition, options)` for dependency checks before loading weights. Raise `ValueError` with the field and a remedy. The workbench filters by static declarations. Runtime checks still apply.
- Import `ExportContext` from `puzuo.plugins` to inspect the fields. Set `classifier = True` to use `context.classifier()` for CPU inference within the [HF/ONNX support matrix](training-export.md#choose-a-portable-format). Pass tensors in the module's `inputs` order. Other architectures can supply their own conversion from the native package.
- `load_logits(folder, options)` must reload the new artifact and return a callable accepting the keyword tensors described in the linked input contract. Return finite CPU floating-point logits shaped [questions, all answer rows]. Puzuo handles row slicing, calibration, comparisons, manifests and publication. Only expose this hook for models matching that contract. Conversion, reload or threshold failures block publication.
- Training snapshots retain the selected implementation and options. Overriding parameters on the same exporter uses the snapshot. Selecting another format resolves it in the current project. Restrict writes to staging and avoid symlinks. See [packaging components](../../examples/component-pack/README.md) for distribution.
