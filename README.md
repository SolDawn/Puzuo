<p align="center">
  <img src=".github/assets/puzuo-banner.svg" alt="Puzuo · A Framework for Model Assembly and Training" width="100%">
</p>

<p align="center">
  <a href="https://github.com/SolDawn/Puzuo/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/SolDawn/Puzuo/ci.yml?branch=main&style=for-the-badge&label=CI&labelColor=0f172a&color=2ea043"></a>
  <a href="https://pypi.org/project/puzuo/"><img alt="PyPI" src="https://img.shields.io/pypi/v/puzuo?style=for-the-badge&label=PyPI&labelColor=0f172a&color=3e78fa"></a>
  <a href="pyproject.toml"><img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-3e78fa?style=for-the-badge&labelColor=0f172a&logo=python&logoColor=white"></a>
  <a href="LICENSE"><img alt="Apache 2.0" src="https://img.shields.io/badge/License-Apache%202.0-3e78fa?style=for-the-badge&labelColor=0f172a"></a>
  <a href="https://puzuo.github.io/en/"><img alt="Documentation" src="https://img.shields.io/badge/Docs-EN%20%7C%20%E4%B8%AD%E6%96%87-3e78fa?style=for-the-badge&labelColor=0f172a"></a>
  <a href="https://pypi.org/project/puzuo/"><img alt="PyPI downloads per month" src="https://img.shields.io/pypi/dm/puzuo?style=for-the-badge&label=Downloads&labelColor=0f172a&color=3e78fa"></a>
</p>

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md" lang="zh-CN">简体中文</a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> · <a href="docs/en/README.md">Documentation</a> · <a href="recipes/README.md">Recipes</a> · <a href="https://puzuo.github.io/en/">Website</a>
</p>

**Puzuo (铺作) is an open-source framework for model assembly and training.** Choose a pretrained backbone, connect layers and task heads in `model.yaml`, then use the same commands to train, evaluate and export different architectures.

| Application | How the model works | Example output |
| --- | --- | --- |
| [Document retrieval](recipes/siamese-retrieval/model.yaml) | Encode queries and documents separately and reuse precomputed document vectors. | Query and document vectors |
| [Image–text matching](recipes/image-retrieval/model.yaml) | Project image and text features into a shared space. | Match probability |
| [Decision models for ticket review](recipes/assembly/model.yaml) | Share one backbone across three task heads and train them together. | Review probability, next action and urgency |

[![The three-head review recipe combines the last two Qwen3 layers and projects to 128 dimensions. Separate heads predict review probability, next action and urgency.](.github/assets/puzuo-routing.svg)](recipes/assembly/model.yaml)

<details>
<summary><b>See the three-head model in YAML</b></summary>

This excerpt from the [full recipe](recipes/assembly/model.yaml) mixes features from the final two backbone layers, then applies a shared projection before routing to the three heads.

```yaml
features:
  layers: [-1, -2]
  fusion: weighted-sum
readout: attention-pooling
projector:
  - {name: linear, output_size: 128}
  - rmsnorm
  - {name: residual, hidden_size: 64}
heads:
  choice: {name: mlp, hidden_size: 64}
  score: ordinal
  noul: linear
```

</details>

## Core capabilities

| Stage | What you can do |
| --- | --- |
| [Assemble](docs/en/assembly.md) | Combine layers, readouts, projections, task heads and losses. Reuse a recipe with `extends` or connect multiple inputs in a [graph](docs/en/networks.md). |
| [Check](docs/en/commands.md) | Use `puzuo check` to locate incompatible fields and inspect rendered examples. Explore alternative components with `puzuo components compatible`. |
| [Train](docs/en/training-export.md) | Freeze the backbone, train adapters such as LoRA or fine-tune all parameters. Plan mixed precision, shared prefixes, feature caching, DDP/FSDP and checkpoint recovery. |
| [Export](docs/en/artifacts.md) | Export a native model or choose a compatible portable or ONNX format. Compare the reloaded model with the checkpoint using `--verify`. |
| [Inspect](docs/en/workbench.md) | Edit the recipe on a canvas, inspect tensor shapes and memory estimates, monitor training and test predictions in the browser. |
| [Extend](docs/en/components.md) | Add a backbone, head, loss, optimizer or exporter in `components/` or distribute a [component pack](examples/component-pack/README.md). |

## Scope

Choose Puzuo when the output has a defined shape, such as a class, score, tag sequence or ranked list. Open-ended generation and language-model pretraining are outside its scope.

## Quick start

[![Training uses a recipe and labeled data. Evaluation and export share a checkpoint. Inference loads the exported model.](.github/assets/puzuo-workflow.svg)](docs/en/guide.md)

### Try two models on CPU

Use **Python 3.11+** and **PyTorch 2.13 or 2.14**. The commands below assume a fresh Python 3.12 environment on Linux or Windows. For CUDA, replace the CPU installation step with the [GPU setup](docs/en/guide.md#gpu-setup).

```bash
git clone https://github.com/SolDawn/Puzuo.git
cd Puzuo
python -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
python examples/offline_demo.py ./puzuo-sandbox --run
```

Choose a new directory for each run. The [demo](examples/offline_demo.py) creates tiny random weights locally and trains, evaluates and exports both models. Use these results to check the installation. The scores have no real-world meaning.

| Check | Expected result |
| --- | --- |
| Three-head reviewer | The final inference output includes `"answered_questions": 3`. |
| Export verification | Both `triage` and `matching` have `"passed": true` in `puzuo-sandbox/outputs/<name>/v1/export/reports/verification.json`. |

<details>
<summary><b>Install just the CLI and Python library from PyPI</b></summary>

Check that your [package index](https://pypi.org/project/puzuo/) offers version 1.0.0 or later. If only 0.x is available, use the source installation above. The wheel excludes the example files.

```bash
python -m pip install "puzuo>=1.0.0"
python -m pip check
puzuo --help
```

Run `puzuo init` to create your own recipe.

</details>

### Explore the workbench

```bash
puzuo dashboard ./puzuo-sandbox
```

Load `recipes/triage/model.yaml` from the sandbox directory in the recipe editor and temporarily change `noul: linear` to `noul: ordinal`. The checker flags the incompatible scoring head and keeps your draft intact.

[![The assembly canvas shows feature layers, task branches and model analysis.](.github/assets/canvas.png)](docs/en/workbench.md#assembly-canvas)

### With pretrained weights

Set `backbone.path` in `recipes/example/model.yaml` to a local Qwen3-0.6B directory (or run `hf download Qwen/Qwen3-0.6B --local-dir weights/Qwen3-0.6B` first). See the [guide](docs/en/guide.md#cpu-only-setup) for a CPU-only installation.

```bash
puzuo check recipes/example/model.yaml     # preview rendered prompts and scoring positions
puzuo train recipes/example/model.yaml     # first run writes to outputs/review/v1
puzuo evaluate outputs/review/v1
puzuo export outputs/review/v1 --verify --bundle --sample recipes/example/request.json
puzuo infer --model outputs/review/v1/export --request recipes/example/request.json
```

`infer` returns structured fields under `answers`: `needs_review.noul` is the review probability, `next_action.choice` is the selected option key and `priority.score` is the expected urgency score. The repository ships three training records and one validation record to illustrate the interface; they do not represent real task quality. `--verify` compares the checkpoint with the reloaded export on the validation split and writes `export/reports/verification.json`.

## Example recipes

| Use case | Recipes |
| --- | --- |
| Classification, scoring and multi-task | [Base](recipes/example/model.yaml) · [Three-head review](recipes/assembly/model.yaml) · [Mixed decisions](recipes/mixed-decisions/model.yaml) · [Multi-task](recipes/multi-task/model.yaml) |
| Retrieval and reranking | [Siamese retrieval](recipes/siamese-retrieval/model.yaml) · [Cross-encoder](recipes/cross-encoder/model.yaml) · [Dual tower](recipes/dual-tower/model.yaml) |
| Image and text | [Native Qwen3.5](recipes/vision-language/model.yaml) · [Image retrieval](recipes/image-retrieval/model.yaml) · [Cross-attention fusion](recipes/vision-fusion/model.yaml) |
| Encoders and hybrid networks | [TextCNN](recipes/textcnn/model.yaml) · [GQA encoder](recipes/gqa-encoder/model.yaml) · [Gated fusion](recipes/gated-fusion/model.yaml) · [Hybrid](recipes/hybrid/model.yaml) |
| Training strategies | [LoRA](recipes/lora/model.yaml) · [Frozen backbone](recipes/frozen-backbone/model.yaml) · [Full fine-tuning](recipes/full-finetuning/model.yaml) · [Multi-GPU](recipes/multi-gpu/model.yaml) · [Token labeling](recipes/sequence/native.yaml) |

See the [recipe library](recipes/README.md) for the complete list and descriptions.

## Documentation

| Start here | Compose and train | Reference |
| --- | --- | --- |
| [Documentation map](docs/en/README.md) | [Composition and multi-GPU](docs/en/assembly.md) | [Configuration](docs/en/reference.md) |
| [First model](docs/en/guide.md) | [Dual towers and graphs](docs/en/networks.md) | [CLI commands](docs/en/commands.md) |
| [Visual workbench](docs/en/workbench.md) | [Image–text models](docs/en/vision.md) | [Component catalog](docs/en/catalog.md) |
| [Architecture](docs/en/architecture.md) | [Training and export](docs/en/training-export.md) | [Benchmarks](benchmarks/README.md) |

## Contributing and license

Share a [bug report or feature request](https://github.com/SolDawn/Puzuo/issues) or contribute recipes, components and documentation. Read [CONTRIBUTING.md](CONTRIBUTING.md) before contributing. Code is released under [Apache-2.0](LICENSE). Citation metadata is available in [CITATION.cff](CITATION.cff).

<p align="center">
  <sub><em lang="zh-Hant">「今以枓栱層數相疊出跳多寡次序，謂之鋪作。」</em><br>
  <a href="https://zh.wikisource.org/wiki/%E7%87%9F%E9%80%A0%E6%B3%95%E5%BC%8F/%E7%AC%AC%E4%B8%80%E5%8D%B7#%E9%8B%AA%E4%BD%9C">Li Jie (Song dynasty), <i>Yingzao Fashi</i>, vol. 1</a></sub>
</p>
