# Recipes · 配方库

[Quick start](../README.md#quick-start) · [快速开始](../README.zh-CN.md#快速开始) · [Training guide](../docs/en/guide.md) · [训练指南](../docs/zh/guide.md)

| Goal · 目标 | Start with · 起点 | Local weights · 本地权重 |
| --- | --- | --- |
| Check the installation · 验证环境 | [CPU demo / 离线示例](../examples/offline_demo.py) | Random initialization · 随机初始化 |
| Train three heads · 多任务审核 | [Assembly](assembly/model.yaml) | Qwen3-0.6B |
| Retrieve and rerank · 召回与重排 | [Retriever](siamese-retrieval/model.yaml) → [Reranker](cross-encoder/model.yaml) | Qwen3-0.6B |
| Match images and text · 图文匹配 | [Vision guide](../docs/en/vision.md) · [图文指南](../docs/zh/vision.md) | Qwen3.5-2B, plus BGE for separate encoders · 独立编码还需 BGE |

## Run a recipe · 运行配方

Run from the repository root with a local `weights/Qwen3-0.6B` for this example. Set `name` to another recipe directory to switch tasks. Capture the path printed by `train` so each command uses the same run.

在仓库根目录准备好 `weights/Qwen3-0.6B`，将下方的 `name` 替换为目标配方的目录名。训练命令会返回本次运行路径，后续评估、导出和推理使用同一版本。

```bash
name=multiple-choice
recipe=recipes/$name/model.yaml
puzuo check "$recipe"
puzuo data preview "$recipe" --line 1
puzuo analyze "$recipe"
run=$(puzuo train "$recipe")
puzuo evaluate "$run" --split validation
puzuo export "$run"
puzuo infer --model "$run/export" --request "recipes/$name/request.json"
```

## Recipe directory · 配方目录

| Recipe | Intended use · 用途 | Main change |
| --- | --- | --- |
| [quickstart](quickstart/model.yaml) | First run · 最小示例 | Inherits [example](example/model.yaml) |
| [binary-classification](binary-classification/model.yaml) | Route for manual review · 二分类 | Boolean targets and two named criteria |
| [multiple-choice](multiple-choice/model.yaml) | Choose the next action · 多选一 | Named options and an MLP head |
| [ordinal-scoring](ordinal-scoring/model.yaml) | Predict urgency · 有序等级 | Ordinal head and expected level MAE |
| [candidate-ranking](candidate-ranking/model.yaml) | Rank variable candidates · 候选排序 | One feature and score per option, fast tokenizer and causal decoder |
| [multi-task](multi-task/model.yaml) | Mix all three tasks · 多任务 | Increase the choice loss weight |
| [frozen-backbone](frozen-backbone/model.yaml) | Reuse features · 冻结主干 | MLP on cached vectors |
| [lora](lora/model.yaml) | Low-rank tuning · 低秩微调 | Rank 8, AdamW and cosine schedule |
| [full-finetuning](full-finetuning/model.yaml) | Update all weights · 全参训练 | Higher memory and disk cost |
| [multi-gpu](multi-gpu/model.yaml) | Two CUDA devices · 双卡训练 | DDP with gradient accumulation |
| [dual-tower](dual-tower/model.yaml) | Query and document matching · 双塔匹配 | Shared projection, independent embeddings and cosine scoring |
| [vision-language](vision-language/model.yaml) | Native image and prompt · 原生图文 | Qwen3.5-2B vision tower and language model with M-RoPE |
| [image-retrieval](image-retrieval/model.yaml) | Image retrieval · 图文检索 | BGE and Qwen3.5 vision, independent 64-dimensional vectors |
| [vision-fusion](vision-fusion/model.yaml) | Cross-modal decision · 图文融合 | Cross-attention and gated fusion on the same image pairs |
| [siamese-retrieval](siamese-retrieval/model.yaml) | Retrieve documents · 双塔召回 | Shared encoder, multi-positive InfoNCE, hard negatives and pair contrast |
| [cross-encoder](cross-encoder/model.yaml) | Rerank candidates · 交叉编码器重排 | Joint encoding on the same query–document pairs |
| [textcnn](textcnn/model.yaml) | Classify local patterns · 多尺度卷积 | Three convolution widths, max pooling and concatenation |
| [gqa-encoder](gqa-encoder/model.yaml) | Encode a sequence · 分组查询编码器 | Three grouped-query blocks with RoPE and SwiGLU |
| [gated-fusion](gated-fusion/model.yaml) | Mix local and global context · 门控融合 | Depthwise convolution and grouped attention with a learned gate |
| [cross-model](cross-model/model.yaml) | Interact across models · 跨模型交互 | Cross-attention with a second checkpoint in `weights/Qwen3-1.7B` |
| [hybrid](hybrid/model.yaml) | Stack token blocks · 混合网络 | Embeddings, Transformer × 4, Mamba × 2, MoE × 4 and cross-attention |
| [assembly](assembly/model.yaml) | Layer fusion and task routing · 多层融合与任务分支 | Two blocks, projection, residual, three heads and targeted LoRA |
| [mixed-decisions](mixed-decisions/model.yaml) | Mixed outputs · 异构任务 | Independent labels, numeric regression, ranking and loss feedback |
| [sequence](sequence/model.yaml) | Token labeling · 序列标注 | Aligned tags and supervised contrastive learning |

## Working with other recipes · 切换配方

| Area · 项目 | Notes | 使用提示 |
| --- | --- | --- |
| Paths · 路径 | Each relative path starts at the YAML that declares it. Edit [the base recipe](example/model.yaml) once for recipes inheriting its checkpoint. | 相对路径以声明它的 YAML 所在目录为基准。修改[基础配方](example/model.yaml)的权重路径会影响继承该字段的子配方。 |
| Inputs · 数据 | Nine directories include JSONL splits. Image retrieval and fusion reuse the vision split. The cross-encoder reuses retrieval data. | 九个目录自带 JSONL 数据。图文检索和融合复用原生图文数据，交叉编码器复用双塔召回数据。各目录的 `request.json` 均不含标签。 |
| Devices · 设备 | The multi-GPU recipe uses visible devices 0 and 1. For a short CPU check with small weights, add `--device cpu --max-steps 1` to training. | 双卡配方默认使用可见的第 0、1 张卡。使用小型权重时，可给训练命令加 `--device cpu --max-steps 1` 在 CPU 上试跑一步。 |
| Tagging · 标注 | Pass `--sequence` at inference time for the sequence example. | 序列标注示例在推理时需加 `--sequence`。 |

These small datasets exercise the pipeline. Use a separate held-out split to measure generalization. See [historical benchmarks](../benchmarks/README.md) and profile on your own device before choosing a batch size.

示例数据用于检查流程。请在独立留出集上评估泛化效果，参考[历史基准测试](../benchmarks/README.md)并在目标设备上实测后再选择批量。
