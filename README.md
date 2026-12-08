<p align="center">
  <img src=".github/assets/puzuo-banner.svg" alt="Puzuo assembles a backbone, question types, template, labels, readout, and scoring head into a text decision model through model.yaml." width="100%">
</p>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md" lang="zh-CN">简体中文</a>
</p>

<h1 align="center">Flexible assembly and accelerated training for decision models</h1>

<p align="center">
  <sub><em lang="zh-Hant">「今以枓栱層數相疊出跳多寡次序，謂之鋪作。」</em><br>
  <a href="https://zh.wikisource.org/wiki/%E7%87%9F%E9%80%A0%E6%B3%95%E5%BC%8F/%E7%AC%AC%E4%B8%80%E5%8D%B7#%E9%8B%AA%E4%BD%9C">Li Jie (Song dynasty), <i>Yingzao Fashi</i>, vol. 1</a></sub>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> · <a href="docs/en/guide.md">User guide</a> · <a href="docs/en/reference.md">Configuration reference</a>
</p>

**Puzuo (铺作) is a framework for assembling and training text decision models.** Use one `model.yaml` to configure the backbone, attention mode, question types, template, answer labels, readout, and scoring head. Keep the same backbone and swap the readout or scoring head to try a different combination. `puzuo check` validates the assembly before training. [Components and extensions](docs/en/components.md)

**Training reuses work across questions and experiments.** Compatible recipes can compute a shared material prefix once for several questions. Variable-length attention skips padding on supported backbones and GPUs. With the data, backbone, and readout fixed, you can train different heads from the same cached features. Multi-GPU full fine-tuning can shard weights, gradients, and optimizer state with FSDP2. [Training acceleration](#training-acceleration)

## Quick start

Use Python 3.10 or later. Clone the repository, install Puzuo once per environment, and download the example checkpoint. For a CPU-only installation, see the [installation guide](docs/en/guide.md#cpu-only-setup).

```bash
git clone https://github.com/SolDawn/Puzuo.git
cd Puzuo
pip install -e .
hf download Qwen/Qwen3-0.6B --local-dir weights/Qwen3-0.6B
```

The [example recipe](recipes/example/model.yaml) uses the downloaded checkpoint, bundled components, and the labeled data in [`data/example/`](data/example/). Run these commands from the repository root.

```bash
puzuo check recipes/example/model.yaml
puzuo train recipes/example/model.yaml
puzuo evaluate outputs/review/v1
puzuo export outputs/review/v1
puzuo infer --model outputs/review/v1/export --request recipes/example/request.json
```

The first run writes to `outputs/review/v1`. For later runs, use the version path printed by training. The final command scores the bundled review request and prints a JSON result with a review probability, a selected action, and an expected priority level. The example data is sized for trying the workflow. [Example request](recipes/example/request.json) · [Official Qwen3-0.6B checkpoint](https://huggingface.co/Qwen/Qwen3-0.6B) · [Full walkthrough](docs/en/guide.md)

![Illustrative answers for one review request showing the probability of manual review, the selected action, and the expected priority level.](.github/assets/puzuo-inference.svg)

For your own model, put the recipe in `recipes/<name>/model.yaml` and the JSONL files in `data/<name>/`. Training writes each version to `outputs/<name>/vN/` by default. [Adapting the recipe](docs/en/guide.md#4-the-example-recipe)

## Training acceleration

| Training scenario | Framework capability |
| --- | --- |
| Several independent questions share one material | Compatible readouts can share a material prefix across questions. The trainer weighs the work saved against the padding introduced by packing. |
| Joint inputs vary in length | Supported backbones can skip padding in bidirectional joint batches while keeping the original attention boundaries. |
| You want to try different scoring heads on the same data | With the backbone and readout fixed, Puzuo can train a new head from cached features, labels and option mappings. Each batch skips the backbone forward pass and prompt padding. |
| You want to fine-tune the full backbone across GPUs | FSDP2 distributes weights, gradients, and optimizer state across GPUs. Sharded checkpoints support resume and single-process export. |

Use `training.optimize_for` to choose a memory, balanced, or speed profile (`memory`, `balanced`, or `speed`). Puzuo selects compatible optimizations for the recipe and hardware. The default trains the scoring head and a LoRA adapter together. Adapter options include LoRA+, DoRA, rsLoRA, and PiSSA. [Training configuration](docs/en/reference.md#training--training)

Use `training.task_weights` to prioritize question types in mixed training. Evaluation accepts training checkpoints and standalone exports, and reports coverage and error rates at different confidence thresholds.

## Supported backbones, modes, and components

![Read each branch as a separate model recipe. Qwen3 with score, independent, question-last, and mlp predicts an ordered level. Qwen3 with choice, independent, candidate-last, and candidate-linear picks an option. Both use standard answer labels.](.github/assets/puzuo-assembly.svg)

Each row is one `model.yaml`. Both recipes use the same Qwen3 checkpoint and `standard` answer labels. The first reads the final prompt anchor to predict a level. The second scores the end of each option to select a winner.

### Backbones

| Supported model family | Recognized `model_type` |
| --- | --- |
| Llama 3.x text (verified with Llama-3.2-1B-Instruct) | `llama` |
| Qwen2 / Qwen2.5 text | `qwen2` |
| Qwen3 dense text | `qwen3` |
| Qwen3.5 text | `qwen3_5_text`, `qwen3_5` (text backbone) |
| Qwen3 MoE | `qwen3_moe` |
| Mistral | `mistral` |
| Phi-3 / Phi-4 text | `phi3` |
| Gemma 3 text | `gemma3_text`, `gemma3` (text backbone) |
| BERT encoder | `bert` |

BERT supports `prefix`, `blocks` and `bidirectional`. Its independent layout defaults to `prefix`.

### Attention modes

All listed decoder backbones support the four `backbone.attention` modes.

| Attention mode | Token visibility |
| --- | --- |
| `causal` | Left to right. Default for decoder backbones with independent questions |
| `prefix` | Bidirectional within the material. Question tokens read the material and earlier question tokens |
| `blocks` | Bidirectional within the material and within each question. Each question can read the material |
| `bidirectional` | The material and all questions in a chunk can attend to one another. Default for joint questions |

`prefix` and `blocks` use the material boundary defined by the template. On Qwen3.5, full-attention layers provide bidirectional visibility and linear-attention layers remain causal. In `causal` mode, Mistral, Phi-3/4 and Gemma 3 retain the sliding-window setting from the checkpoint when present. [Attention and shared prefixes](docs/en/reference.md#attention-modes)

### Question types and answers

`types` selects the questions a model can answer. The default whole-question readout supports all three types in one model, and one piece of material can have several questions. A model uses one template, attention mode, readout, and scoring head across its questions.

| Type | How to define the question | What inference returns |
| --- | --- | --- |
| `noul` · yes/no | Describe both `false` and `true` outcomes and train on a Boolean target | Probability of `true` |
| `choice` · pick one | Give each option a domain key, such as `review` or `return` | Winning key, probability per option, and confidence |
| `score` · ordered levels | List levels from low to high and train on the zero-based level index | Expected level, probability per level, level descriptions, and confidence |

Choice questions default to `listwise`, which scores the options together. In `pointwise` mode, each option becomes a yes/no question and the predictions are combined for the original question. Training accepts `data.choice_strategy: both` to learn from both views. Evaluation and inference share the single strategy selected by `deployment.choice_strategy`. [Choice strategies](docs/en/reference.md)

### Templates and answer labels

The template lays out the prompt. Answer labels give the options their display codes. For example, a prompt can display `A` while inference returns the original key `review`.

| Setting | Bundled name | What it provides |
| --- | --- | --- |
| `template` | `independent` | One question per prompt in the template’s format. Marks the material boundary and candidate ends, and adds a final scoring anchor for `question-last` |
| `template` | `joint` | Formats one material and a sequence of questions with one scoring token per question |
| `labels` | `standard` | Answer codes for all three question types. Supply a named JSON file to change the codes for your project |

### Readouts and scoring positions

The backbone produces a vector for each token. The **readout** selects or combines those vectors for the scoring head. Templates for `question-last` and `question-anchor` declare their scoring token in the `score_anchor` header and place it with `{{ question.set_score_anchor() }}`. Put the call at the end for `question-last`, or once per question in the joint loop.

![Four readouts. Independent prompts can pool all valid tokens, read the final anchor, or read each option end. Joint prompts use one anchor per question.](.github/assets/puzuo-compose.svg)

| `readout` | Features sent to the head | Requirements |
| --- | --- | --- |
| `question-mean` (default) | Mean of all non-padding token vectors in the prompt, including the material | Whole-question scoring with optional shared-prefix training. No scoring anchor required |
| `question-last` | Vector at the final token of the entire prompt | The declared `score_anchor` must encode to one token and appear exactly once, at the end. Supports shared-prefix training |
| `candidate-last` | One vector at the end of each candidate | `choice` only, `causal` attention, and a fast tokenizer. The template marks candidate ends via `options_text` or `candidate_end(option.key)` |
| `question-anchor` | One vector per question at its marked token | Default for `question_layout: joint`. The template places its declared marker once per question with `q.set_score_anchor()` |

For a three-option question, `candidate-last` sends three vectors to the head, one per option. With `question-anchor`, the same question contributes one vector, and the head uses it to score all three options.

### Scoring heads

| `head` | How it scores |
| --- | --- |
| `linear` (default) | A linear projection with a separate weight row for each answer position |
| `mlp` | A nonlinear projection from the whole-question vector to all answer scores, with configurable hidden width and dropout |
| `candidate-linear` | Applies one shared weight row to every candidate vector to produce comparable scores |
| `candidate-mlp` | Scores each candidate with the same nonlinear network |
| `candidate-set` | Scores each candidate alongside the mean of the valid candidate representations |
| `cosine` | Compares normalized question and answer-code vectors with a learned scale |
| `gated-mixture` | Uses question-dependent weights to combine expert logits |
| `ordinal` | Predicts whether to advance to the next level, conditional on reaching the current one |

### Built-in component compatibility

Start with how you want to present the questions, then choose a readout and a head from the same row. Choose a listed attention mode for your backbone. All rows support the default `labels: standard`. Custom labels must cover the enabled question types and the number of options in your data.

| Question layout and default template | `readout` | `backbone.attention` | Question types | Compatible heads |
| --- | --- | --- | --- | --- |
| `independent` · one question per prompt | `question-mean` (default) or `question-last` | `causal` (decoder default), `prefix` (BERT default), `blocks` | Any mix of `noul`, `choice`, `score` | `linear`, `mlp`, `cosine`, `gated-mixture`. With `types: [score]`, you can also choose `ordinal` |
| `independent` · score each candidate | `candidate-last` | `causal` (decoders only) | `choice` only | `linear`, `candidate-linear`, `candidate-mlp`, `candidate-set` |
| `joint` · several questions share a prompt | `question-anchor` | `bidirectional` (default) or `causal` (decoders only) | Any mix of `noul`, `choice`, `score`. Choice uses `listwise` | `linear`, `mlp`, `cosine`, `gated-mixture`. With `types: [score]`, you can also choose `ordinal` |

Setting `question_layout: joint` selects its default template, readout, and attention together. The bundled Llama layouts and the bundled Qwen joint layout use the tokenizer’s chat template. BERT, Mistral, Phi-3/4 and Gemma 3 use plain text in both layouts. When you supply a custom template, choose one for the same layout and use the [scoring positions required by your readout](#readouts-and-scoring-positions). Check a finished recipe with `puzuo check recipes/review/model.yaml`.

## Iterate and export

When tuning on the same dataset, edit the recipe and run `puzuo train` again. Changes to learning rate, batch size, or epoch count reuse the tokenized splits. Changes to the prompt template or tokenizer prepare the affected splits unless a matching cache entry exists. Each training version carries its prepared splits for evaluation, calibrated export, and resume. [Cache and artifact details](docs/en/artifacts.md#prepared-splits-and-shared-cache)

Use `puzuo export outputs/review/v1 --quantization int8` to write `export-int8/`. Eligible backbone linear layers use INT8 and the scoring head retains its original precision. [Export formats](docs/en/artifacts.md#int8-export)

![Training a recipe on JSONL produces a versioned run. Evaluation reads its checkpoint for a report, and export reads the same checkpoint to make the export directory used by inference.](.github/assets/puzuo-workflow.svg)

[Command reference](docs/en/commands.md) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [Apache-2.0 license](LICENSE)
