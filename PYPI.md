# Puzuo · 铺作

**Puzuo is an open-source framework for model assembly and training.** Connect pretrained backbones, layers and task heads in YAML. Train, evaluate and export models for text classification, scoring, retrieval or image–text matching.

**铺作是一个开源的模型组装与训练框架。** 用 YAML 配方组合预训练主干、网络层和任务头，训练、评估并导出用于文本分类、评分、检索或图文匹配的模型。

[English guide](https://github.com/SolDawn/Puzuo/blob/main/docs/en/guide.md) · [中文指南](https://github.com/SolDawn/Puzuo/blob/main/docs/zh/guide.md) · [Recipes / 配方库](https://github.com/SolDawn/Puzuo/blob/main/recipes/README.md) · [GitHub](https://github.com/SolDawn/Puzuo)

## Example · Ticket review · 工单审核

A decision model for ticket review can predict whether to request a second review, select the next action and estimate urgency in a single run. These lines from the [assembly recipe](https://github.com/SolDawn/Puzuo/blob/main/recipes/assembly/model.yaml) assign each question its own head.

工单审核决策模型的三个任务可以共享同一主干，分别预测复核概率、下一步行动和紧急程度。下面是完整配方中的任务头配置。

```yaml
heads:
  noul: linear
  choice: {name: mlp, hidden_size: 64}
  score: ordinal
```

| Model · 模型 | Start here · 示例 |
| --- | --- |
| Text classification · 文本分类 | [Binary classifier](https://github.com/SolDawn/Puzuo/blob/main/recipes/binary-classification/model.yaml) |
| Retrieval · 检索 | [Dual encoder](https://github.com/SolDawn/Puzuo/blob/main/recipes/siamese-retrieval/model.yaml) |
| Image–text matching · 图文匹配 | [Image retrieval](https://github.com/SolDawn/Puzuo/blob/main/recipes/image-retrieval/model.yaml) |

## Install · 安装

Use a clean Python 3.11+ environment. Install a compatible [PyTorch build](https://pytorch.org/get-started/locally/) for your CPU or GPU first. See the installation guides above for supported versions.

请使用独立的 Python 3.11+ 环境，按上方指南选择适配 CPU 或 GPU 的 PyTorch 版本，再安装铺作。

```bash
python -m pip install "puzuo>=1.0.0"
python -m pip check
puzuo --help
```

Use `puzuo init` to create a recipe. Run `puzuo check path/to/model.yaml` to inspect the inputs and component choices before training.

运行 `puzuo init` 逐步选择组件。训练前可用 `puzuo check path/to/model.yaml` 检查输入和配置。

## Try it on CPU · 离线体验

The example scripts and synthetic data live in the [source distribution](https://github.com/SolDawn/Puzuo/releases). Download the source matching your installed version, then run these commands from its root. Choose a new output directory.

下载与安装版本一致的源码，在源码根目录执行以下命令。示例使用合成数据和随机初始化的小模型，无需下载预训练权重。请指定尚不存在的输出目录。

```bash
python examples/offline_demo.py ./puzuo-sandbox --run
puzuo dashboard ./puzuo-sandbox
```

The demo trains a three-head review model and a dual encoder, evaluates each and verifies that the exported models reproduce checkpoint predictions. Open the workbench to inspect their graphs and runs.

示例会依次训练、评估并导出三头审核模型和双塔模型，验证导出前后的预测一致性。在工作台中可查看模型结构和训练记录。

[Release notes · 版本记录](https://github.com/SolDawn/Puzuo/releases) · [Contribute · 参与贡献](https://github.com/SolDawn/Puzuo/blob/main/CONTRIBUTING.md) · [Issues · 问题反馈](https://github.com/SolDawn/Puzuo/issues) · [Apache 2.0](https://github.com/SolDawn/Puzuo/blob/main/LICENSE)
