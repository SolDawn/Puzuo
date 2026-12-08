# Components & Extensions

[README](../../README.md) · [Guide](guide.md) · [Configuration Reference](reference.md) · [Command Manual](commands.md) · [Artifacts & Deployment](artifacts.md)

How Puzuo's composability works, and how to add your own pieces.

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
- [Three ways to extend](#three-ways-to-extend)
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

`puzuo check` takes the union of `provides` across the five component kinds, then verifies that every component's `requires` is covered. Anything missing is reported as a conflict, along with **a replacement configuration you can paste straight into your yaml**.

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

Custom components may declare **their own** capability names to express extra prerequisites. For example, a readout that needs special backbone support:

```python
class MyReadout:
    interface_version = 1
    supports_packed = False
    requires = {"mycompany.rotary_variant"}
```

The matching backbone adapter declares `provides = {"mycompany.rotary_variant"}` and the two pair up; if they don't match, `check` states exactly which capability is missing.

**Restriction**: a custom component's `provides` must not contain capability names starting with `backbone.`, `task.`, `template.`, `readout.`, or `head.` — these carry built-in semantics and are reserved for the framework itself to declare. Violations report:

```
readout 'my-readout' declares reserved capabilities: readout.packed
```

To say "supports packed", set `supports_packed = True`; the framework generates the corresponding capability from that, rather than letting you write the string yourself.

---

## Component directory layout and resolution

Project component directories can supply heads, readouts, templates and answer-code tables. Installed Python packages can also register heads and readouts. Adding a question type requires a framework implementation and registry entry. A new backbone family requires a registered framework adapter. Run `puzuo components list` to see your installation’s question types, checkpoint `model_type` values and supported attention modes.

### Directory structure

Framework implementations live in `puzuo/core/`. Bundled components live in `puzuo/components/`. Project components use the same four groups in `./components/`.

```
components/
├── components.yaml          # Sync baseline: public names, source paths, file digests
├── heads/                # .py    scoring heads
│   ├── linear.py             # linear, candidate-linear
│   ├── mlp.py                # mlp, candidate-mlp, candidate-set
│   ├── cosine.py
│   ├── mixture.py            # gated-mixture
│   └── ordinal.py
├── readouts/             # .py    readouts
│   ├── question_last.py
│   ├── question_mean.py
│   ├── question_anchor.py
│   └── candidate_last.py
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
| `heads` / `readouts` | `.py` | By the **public name in `COMPONENTS`** |

Component references use declarations. Keep the declaration when moving a file to keep existing recipes working. Public names must be unique within each group. A template starts with a header like this.

```jinja
{# puzuo
name: independent
-#}
```

### Declaration rules for Python components

Extension authors can import the optional head and readout typing protocols from `puzuo.api`.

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

### How short names are resolved

```yaml
components: ./components     # Override automatic directory discovery
```

Project component directories resolve names from project declarations, bundled components and installed Python extensions in that order. Set `components: {path: ./components, mode: standalone}` to skip the bundled components. Use the same mode with `components list/check --dir ./components --mode standalone`.

---

## backbone adapters

The checkpoint's `config.json` selects the framework adapter by `model_type`. See the [checkpoint list](reference.md#supported-checkpoints) for the supported architectures and attention modes. Qwen3.5 and Gemma 3 adapters can load the text decoder from their composite checkpoints. Set `backbone.path` and optionally `backbone.attention` in the recipe.

Each adapter defines its LoRA targets, supported attention modes, and shared-prefix behavior. Qwen2 provides a FlashAttention backend for `blocks`. Qwen3.5 handles recurrent state for its linear-attention layers and supports shared prefixes under `prefix` and `blocks`.

An unknown model type fails during recipe validation. To add one, implement and register the adapter in the framework and include tests for the supported operations. See the [contributing guide](../../CONTRIBUTING.md#add-a-supported-backbone).

---

## Question types in the recipe

Set the top-level `types` field in `model.yaml` to select question types. When omitted, a candidate readout enables `choice`. A whole-question readout enables `noul`, `choice` and `score`. An explicit list must be nonempty and contain each selected type once.

```yaml
types: [noul, score]
template: independent
labels: standard
```

This recipe accepts boolean questions and ordinal scores. Another recipe can reuse the same template with a different selection. With `candidate-last`, you can omit `types`.

The answer-code table defaults to `standard` and must cover every enabled type. Its list lengths determine option limits, with exactly two codes for `noul`. [Core question types](../../puzuo/core/tasks.py)

---

## Templates

Select the template with `template: independent` in your model YAML. The bundled Llama layouts use the tokenizer’s chat template. The bundled BERT, Mistral, Phi-3/Phi-4 and Gemma 3 layouts use plain text. The example below shows an independent Qwen prompt.

```jinja
{# puzuo
name: independent
material_separator: "<material_end>"
score_anchor: "<|fim_suffix|>"
-#}
<|im_start|>system
You are a text decision assistant.<|im_end|>
<|im_start|>user
Material:
{{ material_text }}
<material_end>

Question:
{{ question_text }}

Options:
{{ options_text }}
<|im_end|>
<|im_start|>assistant
{% if question_last %}{{ question.set_score_anchor() }}{% endif %}
```

- The three placeholders fill in the material, question, and lines of options. Write system text, headings, and role tags directly in the file.
- Write a custom `material_separator` in the prompt and declare the same text in the opening comment. It must appear exactly once and differ from `score_anchor`. It can span multiple tokens. `prefix` and `blocks` split attention after the separator. With `causal`, you can omit the declaration and the separator line.
- With `question-last`, `score_anchor` must encode to one token and occur exactly once, at the end of the prompt. `puzuo check` reports its position and ID.
- `options_text` supports candidate readouts. To format options yourself, loop over `options` and mark each candidate with `candidate_end(option.key)`. For another model’s role format, write the tags directly or call `chat()` in your own file to use the tokenizer’s chat format.

In a joint template header, declare a `score_anchor` that the selected tokenizer encodes as one token. Loop over `questions` and place `{{ q.set_score_anchor() }}` once per question. This marks the scoring position for that question ID. [Joint template example](reference.md#joint-questions)

---

For pointwise views the template receives `candidate.key` and `candidate.description`, with the original instructions in `question.instructions`. Render the candidate using `{% if candidate %}Candidate: {{ candidate.description | describe }}{% endif %}` and localize binary answer descriptions using `option.key` (`true` or `false`). Training and inference use the same template.

## Readouts

### Readout interfaces

The framework determines the shape by which method you implement:

| Shape | Method | Output shape |
| --- | --- | --- |
| Whole-question readout | `__call__(hidden, mask, lengths, packed)` | `(batch, hidden)` |
| Per-candidate readout | `read_candidates(hidden, positions)` | `(batch, candidates, hidden)` |
| Per-question anchor readout | `read_questions(hidden, positions)` | `(questions, hidden)` |
| Input-aware readout | `pool_from_inputs(hidden, mask, lengths, packed, inputs)` | `(batch, hidden)` |

Parameter meanings:

| Parameter | Content |
| --- | --- |
| `hidden` | The backbone's last-layer hidden states `(batch, seq, hidden)` |
| `mask` | Boolean mask of valid tokens `(batch, seq)` |
| `lengths` | Valid length per question `(batch,)` |
| `packed` | Packing info for shared-prefix training; `None` when not sharing |
| `positions` | Candidate token indices `(batch, candidates)`, or one pair of sequence and token indices per question `(questions, 2)` |
| `inputs` | The full model input dict (`input_ids`, etc.) |

Required attributes:

```python
interface_version = 1
supports_packed = False  # Must be a bool
```

Optional attributes:

| Attribute | Purpose |
| --- | --- |
| `question_pooling` | `"last"` or `"mean"`; tells `check` whether to print `anchor` or `mean_range` |
| `configure(options)` | Implement it to accept `readout.options` |
| `provides` / `requires` | Custom capability declarations |

### Minimal example

```python
class MeanReadout:
    interface_version = 1
    supports_packed = False
    question_pooling = "mean"

    def __call__(self, hidden, mask, lengths, packed):
        return hidden.float().masked_fill(~mask.unsqueeze(-1), 0).sum(
            1
        ) / lengths.unsqueeze(-1)


COMPONENTS = {"question-mean": MeanReadout}
```

A version with options:

```python
class WeightedMean:
    interface_version = 1
    supports_packed = False
    question_pooling = "mean"

    def __init__(self):
        self.tail = 32

    def configure(self, options):
        tail = options.get("tail", 32)
        if options.keys() - {"tail"} or type(tail) is not int or tail < 1:
            raise ValueError("weighted-mean accepts a positive integer tail")
        self.tail = tail

    def __call__(self, hidden, mask, lengths, packed): ...


COMPONENTS = {"weighted-mean": WeightedMean}
```

`configure` receives a **deep copy** of the options, and the framework `copy`s the component instance before configuring it — so multiple assemblies never contaminate each other.

### What supports_packed means

Setting `True` means your readout correctly handles shared-prefix training: the same material shares one prefix token span across several questions, the `packed` argument carries grouping and offset information, and you must extract each question's features accordingly. The built-in `question-last` and `question-mean` readouts support it. Per-candidate readouts **never** support packed (the framework enforces `supports_packed and not reads_candidates`).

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

## Three ways to extend

### 1. A single file in a project component directory

Put a Python file in its category directory and declare its public names in `COMPONENTS`. Put Jinja templates and JSON files in their respective directories and declare `name`.

```yaml
# In recipes/example/model.yaml, recipes/example/components is discovered automatically.
template: independent
head:
  name: example-tanh
  options:
    width: 64
```

### 2. A Python package in a project component directory

Keep related code and resources in one package and expose its public components through `COMPONENTS` in the package entry.

```text
components/heads/custom/
├── __init__.py          # COMPONENTS = {"my-head": MyHead}
└── layers.py
```

Select it with `head: my-head`.

### 3. Entry points (installed packages)

For cross-project reuse and version management, make a pip package. There are two entry point groups:

| Group | Component category |
| --- | --- |
| `puzuo.heads` | Scoring heads |
| `puzuo.readouts` | Readouts |

`pyproject.toml`:

```toml
[project]
name = "my-puzuo-components"
version = "0.1.0"
dependencies = ["puzuo"]

[project.entry-points."puzuo.heads"]
my-head = "my_puzuo_components.heads:MyHead"

[project.entry-points."puzuo.readouts"]
my-readout = "my_puzuo_components.readouts:MyReadout"
```

After installing, reference it:

```yaml
head: my-head
```

Rules:

- The class an entry point refers to is **instantiated** (`load()()`), so it needs a no-argument constructor
- The instance's `interface_version` must match, otherwise it errors
- Multiple installed packages with the same entry point name report `multiple installed Puzuo heads extensions are named ...`
- Templates and answer-code tables are selected by their declared component names

The `extensions` field of `puzuo check` shows where each external component comes from: a local path, or entry point name + package name + version. This information is also recorded in the run fingerprint.

---

## Project component directories and version sync

### Why keep your own components

Bundled components ship with Puzuo. Keep custom code in the project directory so it survives package upgrades.

```bash
puzuo components new head my-head
puzuo components check --dir ./components
```

In `recipes/example/model.yaml`, set `components: ../../components` and `head: my-head` to use the generated head. A relative `components` path starts at the recipe directory. Run `puzuo check recipes/example/model.yaml` to verify the selected components and their sources. In your own repository, commit the project component directory with the recipe to share them with your team.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="../../.github/assets/puzuo-extension.svg#still">
  <img src="../../.github/assets/puzuo-extension.svg" alt="The my_head.py file declares MyHead under the public name my-head in COMPONENTS, then model.yaml selects that name from the project component directory" width="100%">
</picture>

### The components.yaml baseline

For a full managed copy, run `puzuo components init` in the project root before adding local components. It creates the baseline used by the synchronization workflow below. A directory created with `components new` alone is sufficient for local extensions.

`components.yaml` keys its `components` by `group/name` and records the relative source path for each one. The `files` section records SHA-256 digests for sources and supporting files. Several names can share one source and its supporting files.

### Sync workflow

```bash
# 1. After upgrading puzuo, look at the differences first
puzuo components status --dir ./components

# 2. If there are conflicts, inspect the content
puzuo components status --diff --dir ./components

# 3. Merge (only touches unmodified files)
puzuo components update --dir ./components

# 4. Confirm the components are still valid
puzuo components check --dir ./components

# 5. Confirm your recipes are still compatible
puzuo check ./recipes/order-review/model.yaml
```

For `update`'s merge strategy, see the [Command Manual](commands.md#components--manage-project-components). The core promise: **files you modified are never overwritten automatically**; conflicting files are kept as-is for you to handle.

### Rename detection

After a local move, `status` compares public names and reports `renamed-local` with both paths. If the bundle also changes the component, `update` reports a conflict and preserves the local files. When the bundle moves a component, `update` installs its replacement before removing the unmodified original, provided the destination is clear.

### Cleaning up files removed upstream

```bash
puzuo components update --dir ./components --prune
```

Pruning removes a local copy only when Puzuo drops the corresponding bundled component and the local file still matches its baseline.

---

## Interface versions

Artifacts record a separate interface version for each of the five execution stages. The `tasks` and `backbones` entries refer to framework code.

| Group | Version |
| --- | --- |
| `backbones` | 1 |
| `heads` | 1 |
| `readouts` | 1 |
| `tasks` | 1 |
| `templates` | 1 |

Version numbers are written into artifact records. Loading an old artifact checks whether the version is still supported; a mismatch refuses to load rather than forcing a run — avoiding interpreting old weights with a component whose semantics have changed.

This means: **interface version changes are breaking**. If an interface version mismatch is reported after upgrading puzuo, you must update the component to the new interface and retrain; old artifacts cannot be reused directly.

---

## Related documentation

- Configurable options of each built-in component → [Configuration Reference](reference.md)
- All `components` subcommands → [Command Manual](commands.md#components--manage-project-components)
- How component source is fingerprinted → [Artifacts & Deployment](artifacts.md)
