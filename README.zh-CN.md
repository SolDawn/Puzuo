<p align="center">
  <img src=".github/assets/zh-CN/puzuo-banner.svg" alt="铺作 · 模型组装与训练框架" width="100%">
</p>

<p align="center">
  <a href="https://github.com/SolDawn/Puzuo/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/SolDawn/Puzuo/ci.yml?branch=main&style=for-the-badge&label=CI&labelColor=0f172a&color=2ea043"></a>
  <a href="https://pypi.org/project/puzuo/"><img alt="PyPI" src="https://img.shields.io/pypi/v/puzuo?style=for-the-badge&label=PyPI&labelColor=0f172a&color=3e78fa"></a>
  <a href="pyproject.toml"><img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-3e78fa?style=for-the-badge&labelColor=0f172a&logo=python&logoColor=white"></a>
  <a href="LICENSE"><img alt="Apache 2.0" src="https://img.shields.io/badge/License-Apache%202.0-3e78fa?style=for-the-badge&labelColor=0f172a"></a>
  <a href="https://puzuo.github.io/"><img alt="Documentation" src="https://img.shields.io/badge/Docs-EN%20%7C%20%E4%B8%AD%E6%96%87-3e78fa?style=for-the-badge&labelColor=0f172a"></a>
  <a href="https://pypi.org/project/puzuo/"><img alt="PyPI downloads per month" src="https://img.shields.io/pypi/dm/puzuo?style=for-the-badge&label=Downloads&labelColor=0f172a&color=3e78fa"></a>
</p>

<p align="center">
  <a href="README.md" lang="en">English</a> · <strong>简体中文</strong>
</p>

<p align="center">
  <a href="#快速开始">快速开始</a> · <a href="docs/zh/README.md">文档</a> · <a href="recipes/README.md">配方库</a> · <a href="https://puzuo.github.io/">官网</a>
</p>

**铺作（Puzuo）是一个开源的模型组装与训练框架。** 在 `model.yaml` 中选择预训练主干，连接网络层和任务头。更换模型结构后，仍可用同一组命令完成训练、评估和导出。

| 应用场景 | 模型如何组装 | 输出示例 |
| --- | --- | --- |
| [文档检索](recipes/siamese-retrieval/model.yaml) | 用双塔分别编码查询和文档，复用预先计算的文档向量。 | 查询向量与文档向量 |
| [图文匹配](recipes/image-retrieval/model.yaml) | 将图像和文本特征投影到同一向量空间。 | 图文匹配概率 |
| [工单审核决策模型](recipes/assembly/model.yaml) | 让三个任务头共享同一个主干，联合训练。 | 复核概率、下一步操作、紧急程度 |

[![三头审核配方将 Qwen3 最后两层的特征融合后投影到 128 维，再由三个任务头预测复核概率、下一步行动和紧急程度。](.github/assets/zh-CN/puzuo-routing.svg)](recipes/assembly/model.yaml)

<details>
<summary><b>查看三头审核模型的 YAML</b></summary>

这是[完整配方](recipes/assembly/model.yaml)中的特征提取和分支配置。先融合主干最后两层的特征，再通过共享投影送入三个评分头。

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

## 核心能力

| 环节 | 可以做什么 |
| --- | --- |
| [组装](docs/zh/assembly.md) | 选择主干层、读出方式、投影、评分头与损失函数，用 `extends` 复用配方，或用[计算图](docs/zh/networks.md)连接多个输入分支。 |
| [检查](docs/zh/commands.md) | 用 `puzuo check` 定位冲突字段、预览样本和提示词，用 `puzuo components compatible` 查询可搭配的组件。 |
| [训练](docs/zh/training-export.md) | 选择冻结主干、LoRA 等参数高效微调或全参训练，规划混合精度、共享前缀、特征缓存、DDP/FSDP 和断点续训。 |
| [导出](docs/zh/artifacts.md) | 导出原生模型，或按结构选择 portable、ONNX 格式。通过 `--verify` 对比重载模型和原检查点的预测。 |
| [可视化](docs/zh/workbench.md) | 在浏览器里编辑拼装画布，查看张量形状、参数量与显存估算，监控训练并测试推理。 |
| [扩展](docs/zh/components.md) | 在 `components/` 中添加主干、评分头、损失、优化器或导出器，也可以分发[独立组件包](examples/component-pack/README.md)。 |

## 适用场景与边界

当输出有明确结构，例如类别、分数、标签序列或候选排序，就可以使用铺作。开放式生成与语言模型预训练超出了框架的适用范围。

## 快速开始

[![训练读取配方和标注数据，评估与导出共享检查点，推理加载导出的模型。](.github/assets/zh-CN/puzuo-workflow.svg)](docs/zh/guide.md)

### 用 CPU 跑通两个模型

环境要求为 **Python 3.11+** 和 **PyTorch 2.13 或 2.14**。下方命令以 Linux 或 Windows 上新建的 Python 3.12 环境为例。需要 CUDA 时，将 CPU 版 PyTorch 的安装步骤替换为 [GPU 环境配置](docs/zh/guide.md#gpu-环境)。

```bash
git clone https://github.com/SolDawn/Puzuo.git
cd Puzuo
python -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
python examples/offline_demo.py ./puzuo-sandbox --run
```

每次运行请指定新目录。[示例脚本](examples/offline_demo.py)在本地随机初始化小模型，无需下载预训练权重，随后依次训练、评估、导出并验证两个模型。示例分数仅用于检查流程。

| 检查项 | 预期结果 |
| --- | --- |
| 三头审核 | 最后一次推理输出包含 `"answered_questions": 3`。 |
| 导出验证 | `triage` 和 `matching` 各自的 `puzuo-sandbox/outputs/<name>/v1/export/reports/verification.json` 中都有 `"passed": true`。 |

<details>
<summary><b>从 PyPI 单独安装命令行工具和 Python 库</b></summary>

先确认[软件源](https://pypi.org/project/puzuo/)提供 1.0.0 或更高版本。若只有 0.x，请按上方步骤从源码安装。wheel 不含示例脚本和数据。

```bash
python -m pip install "puzuo>=1.0.0"
python -m pip check
puzuo --help
```

安装后运行 `puzuo init` 创建自己的配方。

</details>

### 打开可视化工作台

```bash
puzuo dashboard ./puzuo-sandbox
```

在配方编辑器中载入沙箱目录里的 `recipes/triage/model.yaml`，将 `noul: linear` 临时修改为 `noul: ordinal`，检查器会标出评分头不兼容并保留当前草稿。

[![工作台的拼装画布显示特征层、任务分支和模型分析。](.github/assets/zh-CN/canvas.png)](docs/zh/workbench.md#使用拼装画布)

### 使用预训练权重

将 `recipes/example/model.yaml` 中的 `backbone.path` 指向本地 Qwen3-0.6B 目录（尚未下载时可执行 `hf download Qwen/Qwen3-0.6B --local-dir weights/Qwen3-0.6B`）。纯 CPU 安装见[上手指南](docs/zh/guide.md#纯-cpu-环境)。

```bash
puzuo check recipes/example/model.yaml     # 预览提示词与取分位置
puzuo train recipes/example/model.yaml     # 首次训练写入 outputs/review/v1
puzuo evaluate outputs/review/v1
puzuo export outputs/review/v1 --verify --bundle --sample recipes/example/request.json
puzuo infer --model outputs/review/v1/export --request recipes/example/request.json
```

`infer` 返回结构化的 `answers` 字段，例如 `needs_review.noul` 为复核概率、`next_action.choice` 为选中的动作键、`priority.score` 为紧急程度的期望分数。随仓数据仅有三条训练记录和一条验证记录，用于演示接口，不代表真实任务效果。`--verify` 会在验证集上比较检查点与重载导出模型，并将结果写入 `export/reports/verification.json`。

## 示例配方

| 场景 | 配方 |
| --- | --- |
| 分类、评分与多任务 | [基础配方](recipes/example/model.yaml) · [三头审核](recipes/assembly/model.yaml) · [混合决策](recipes/mixed-decisions/model.yaml) · [多任务](recipes/multi-task/model.yaml) |
| 检索与重排 | [双塔检索](recipes/siamese-retrieval/model.yaml) · [交叉编码器](recipes/cross-encoder/model.yaml) · [双塔匹配](recipes/dual-tower/model.yaml) |
| 图文任务 | [原生 Qwen3.5](recipes/vision-language/model.yaml) · [图文检索](recipes/image-retrieval/model.yaml) · [交叉注意力融合](recipes/vision-fusion/model.yaml) |
| 编码器与混合网络 | [TextCNN](recipes/textcnn/model.yaml) · [GQA 编码器](recipes/gqa-encoder/model.yaml) · [门控融合](recipes/gated-fusion/model.yaml) · [混合网络](recipes/hybrid/model.yaml) |
| 训练策略 | [LoRA](recipes/lora/model.yaml) · [冻结主干](recipes/frozen-backbone/model.yaml) · [全参训练](recipes/full-finetuning/model.yaml) · [多卡](recipes/multi-gpu/model.yaml) · [序列标注](recipes/sequence/native.yaml) |

完整列表及说明见[配方库](recipes/README.md)。

## 文档

| 快速入门 | 组装与训练 | 查阅参考 |
| --- | --- | --- |
| [文档目录](docs/zh/README.md) | [模型组合与多卡训练](docs/zh/assembly.md) | [配置参考](docs/zh/reference.md) |
| [上手指南](docs/zh/guide.md) | [双塔与计算图](docs/zh/networks.md) | [命令手册](docs/zh/commands.md) |
| [可视化工作台](docs/zh/workbench.md) | [图文模型](docs/zh/vision.md) | [组件索引](docs/zh/catalog.md) |
| [架构总览](docs/zh/architecture.md) | [训练与导出](docs/zh/training-export.md) | [基准测试](benchmarks/README.md) |

## 贡献与许可

欢迎[反馈问题与需求](https://github.com/SolDawn/Puzuo/issues)，也欢迎贡献配方、组件与文档，参与前请阅读 [贡献指南](CONTRIBUTING.md)。代码采用 [Apache-2.0](LICENSE) 许可，引用信息见 [CITATION.cff](CITATION.cff)。

<p align="center" lang="zh-Hant">
  <sub><em>「今以枓栱層數相疊出跳多寡次序，謂之鋪作。」</em><br>
  <a href="https://zh.wikisource.org/wiki/%E7%87%9F%E9%80%A0%E6%B3%95%E5%BC%8F/%E7%AC%AC%E4%B8%80%E5%8D%B7#%E9%8B%AA%E4%BD%9C">〔宋〕李誡《營造法式》卷一〈鋪作〉</a></sub>
</p>
