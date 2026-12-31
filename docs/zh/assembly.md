# 组合模型与分布式训练

[文档目录](README.md) · [双塔与计算图](networks.md) · [组件索引](catalog.md) · [配置](reference.md) · [命令](commands.md) · [English](../en/assembly.md)

> [先跑一次完整流程](#先跑一次完整流程) · [选择目标和数据](#选择目标和数据) · [微调、优化器和调度](#微调优化器和调度) · [蒸馏](#蒸馏) · [多卡与故障恢复](#多卡与故障恢复)

## 先跑一次完整流程

从仓库根目录运行。基础配方默认读取 `weights/Qwen3-0.6B`。已有本地权重时，修改 [example/model.yaml](../../recipes/example/model.yaml) 里的 `backbone.path`，或在读取配方的命令后追加 `--set backbone.path=/绝对路径`。每个相对路径以声明它的 YAML 所在目录为起点。

```bash
recipe=recipes/assembly/model.yaml
puzuo plan "$recipe"
puzuo check "$recipe"
puzuo analyze "$recipe"
run=$(puzuo train "$recipe" --max-steps 2 --save-steps 1)
puzuo evaluate "$run" --split validation
puzuo export "$run"
puzuo infer --model "$run/export" --request recipes/assembly/request.json
puzuo infer --model "$run/export" --request recipes/assembly/request.json --embeddings
```

[这份配方](../../recipes/assembly/model.yaml) 取最后两层，用最后一个有效 token 查询各层的有效位置，分别池化后学习两个层的权重。融合向量经过 128 维投影、RMSNorm 和残差块，再按题型分配给三个评分头。只有最后两层的 Q、V 投影注入 LoRA。`plan --json` 的 `graph` 保存变换的实际顺序和每次调用的参数，`analyze` 列出匹配的模块和参数量。

![最后两层分别池化，加权融合后投影到 128 维。是否题用线性头，选择题用 MLP，等级题用有序评分头。](../../.github/assets/zh-CN/puzuo-routing.svg)

在[画布](workbench.md#使用拼装画布)中运行模型分析后，可以查看[含维度和参数量的完整结构图](../../.github/assets/zh-CN/network.png)。

| 要改什么 | 配方字段 | 约束 |
| --- | --- | --- |
| 取哪些层 | `features.layers: [-1, -2]` | Transformer 块从 0 编号，负数从末尾计，归一化后不能重复。自定义主干需实现 `forward_layers` |
| 如何池化 | `readout` | `question-mean`、`question-last`、`question-max`、`weighted-mean` 和 `attention-pooling` 读出每题一个向量。位置加权从 1 递增，忽略填充 |
| 如何融合 | `features.fusion` | `mean`、`weighted-sum`、`attention` 保持宽度。`concat` 按顺序拼接，增加下游参数量 |
| 引入第二个模型 | `features.backbones: [../../weights/second]` | 辅助主干冻结，各取最后一层，与主干共用 token ID 和注意力模式。宽度不同时学习线性对齐。导出包含辅助权重 |
| 叠加变换 | `projector` | 列表按顺序执行，允许同名层重复，每层独立训练。可用 `linear`、`rmsnorm`、`layernorm`、`activation`、`dropout` 和 `residual` |
| 按任务分支 | `heads`、`task_losses` | `heads` 需覆盖所有启用题型，使用逐题读出和 listwise。省略时使用共享 `head`。任务损失覆盖该任务的主损失，保留全局辅助损失 |

冻结主干可复用池化后的特征。融合、投影和评分头仍参与训练。添加辅助模型会增加每张卡的常驻显存和导出大小。`DecisionModel.embed(request)` 返回按问题 ID 索引的投影向量，默认 L2 归一化，可传 `normalize=False`。候选读出按候选 ID 返回向量。向量包含题目、说明和模板上下文，检索时应保持模板一致。

## 选择目标和数据

[混合决策配方](../../recipes/mixed-decisions/model.yaml) 在一次前向中训练多标签、回归和排序。[训练样本](../../recipes/mixed-decisions/train.jsonl) 展示了各自的目标格式。`types` 默认仍为 `noul`、`choice`、`score`。

| 题型 | 每题的目标 | 评分与评估 |
| --- | --- | --- |
| `choice` | 选项 ID 或可接受答案列表 | 列表内任一答案都算正确 |
| `multilabel` | 独立标签的 ID 列表，允许 `[]` | 对每项做 sigmoid，默认阈值 0.5，报告 F1 和汉明损失 |
| `regression` | 有限实数，`criteria` 描述单位 | 直接预测标量，支持 MSE、Huber，报告 MAE、RMSE 等 |
| `ranking` | 相关选项 ID 或 ID 列表，至少保留一个负例 | 训练正负对，报告 MRR、NDCG。列表内部没有顺序偏好 |
| `pairwise` | 两个选项中的胜者 ID | 两两偏好 |
| `matching`、`anomaly` | 布尔值，`criteria` 为判定标准 | 匹配和异常二分类 |
| `sequence` | 每个位置一个标签 ID | 逐词分类，按原顺序返回标签和分布 |

[序列配方](../../recipes/sequence/model.yaml) 用 `data.processors: [token-labels]` 读取预分词的 `tokens`、标签描述表 `labels` 和等长的 `tags`。它将每个位置展开成一个带完整上下文的问题，适合短序列，长序列应先测量 token 数。这里的监督对比损失在同一张卡的一个微批内寻找同题型、相同标签 ID 的正例。无正例的样本只贡献主损失。`contrastive` 和 `triplet` 则比较同一道题里的候选分数。

```bash
run=$(puzuo train recipes/sequence/model.yaml)
puzuo export "$run"
puzuo infer --model "$run/export" --request recipes/sequence/request.json --sequence
```

### 每句只编码一次

[按词标注配方](../../recipes/sequence/native.yaml) 沿用相同的 JSONL。每个输入词单独分词，按顺序拼接后一次编码整句，取每个词最后一个子词的隐藏向量。此时批大小以句为单位，损失按有效词数归一化。词序、标签全集和词与标签的对齐必须一致。超过长度上限时请按句切分。标签说明不进入模型，类别顺序由 `decoder.tags` 固定。示例使用双向注意力。

- `decoder: {name: independent, tags: [O, PER, LOC]}` 对每个位置独立分类，支持分类损失。
- `decoder: {name: crf, tags: [O, PER, LOC]}` 学习起点、终点和相邻标签的转移分数。选用 `loss: nll`，使用共享评分头。训练优化整句负对数似然。默认评测和推理按各位置边缘概率选择标签。需要整句最高分路径时传入 `decoding="viterbi"`，返回的概率仍为逐词边缘概率。转移分数从数据中学习，不强制 BIO 规则。

类别分布不均时，可在独立分类中使用 `loss: {name: class-balanced, counts: [900, 60, 40], beta: 0.9999}`。这里的计数仅作示例。按 `decoder.tags` 顺序填入训练集每类的实际词数，避免从测试集统计。参见[真实数据对照](../../benchmarks/README.md)。

```bash
run=$(puzuo train recipes/sequence/native.yaml)
puzuo export "$run"
puzuo infer --model "$run/export" --request recipes/sequence/request.json --sequence
```

```python
from puzuo.api import load_model

model = load_model("outputs/native-sequence/v1/export")
result = model.tag(["Mina", "visits", "Cairo"], decoding="viterbi")
print(result["tags"], result["probabilities"])
```

解码器接入点为 `components/decoders/`。工厂的 `build(size, options)` 返回 PyTorch 模块，输入为按句连续的词分数 `[N, K]` 及各句有效词数，输出同形状的分数。声明 `structured = True` 后还须实现 `nll(emissions, targets, lengths)`，返回可求和的 N 个损失项。可额外实现 `best_path(emissions)` 返回单句标签下标。

多文件训练可按如下方式组合。验证集、校准集和测试集也可传文件列表，按顺序读取，不能设置采样权重。

```yaml
data:
  train:
    - {path: main.jsonl, weight: 3}
    - {path: extra.json, source: json, weight: 1}
  preprocess_workers: 4
  sampler: online-hard
```

- 省略全部文件权重时顺序读取。设置任一权重后，以原始总记录数为一轮，按比例分配整数配额并交错读取。较短文件可循环使用。记录上的 `weight` 单独缩放损失。
- 预处理保持顺序，有状态的处理器串行执行。随机重排、配对增强和预览回调使用串行渲染，保持种子和预览一致。
- `curriculum` 和 `hard-examples` 使用样本的非负 `difficulty`。`online-hard` 用上一轮实测的逐题主损失重新排序本轮已组成的批次，保留批次数，反馈随断点恢复。多卡需额外同步反馈。
- `sampler: {name: streaming, buffer_size: 512}` 顺序扫描已准备好的数据，保留有限打乱缓冲。先校验并统计，再按轮读取，续训时重放并跳过已完成批次。要求逐题布局、可训练主干、`training.workers: 0` 和关闭前缀打包。原始 JSON 数组读取器、去重等处理器和验证集仍可能占用与数据量成正比的内存。

## 微调、优化器和调度

```yaml
tuner:
  name: lora
  target_modules: [q_proj, k_proj, v_proj]
  exclude_modules: [k_proj]
  layers: {last: 4}
  rank: 8
  rank_pattern: {q_proj: 16}
  alpha_pattern: {v_proj: 32}
  lr_pattern: {q_proj: 8e-5}
optimizer: {name: adamw, layer_decay: 0.9}
scheduler: {name: cosine-restarts, cycles: 2, steps: 100}
```

- 模块后缀以具体模型为准。可用 `layers: {indices: [0, 2]}`。`modules_to_save: [embed_tokens]` 会完整训练和保存对应模块，可能显著增大断点，不能与 PiSSA 同用。
- `lora-fa` 冻结 A 矩阵。`adalora` 需配置总步数 `steps`。`ia3`、`vera`、`bitfit`、`norm` 和 `layers` 提供其他更新策略。无可用偏置的主干不能使用 BitFit。
- `prompt-tuning`、`prefix-tuning` 和 `adapter` 的导出包含运行时增量，请保留完整导出目录。虚拟 token 需要因果注意力、SDPA 或 eager，关闭共享前缀。Prefix 还要求每层都是全注意力。
- 用 `pip install -e '.[lowbit]'` 安装 4 位和 8 位训练依赖。CUDA 上可组合 `tuner: {name: qlora, quant_type: nf4, double_quant: true}` 和 `optimizer: adamw8bit`。QLoRA 要求默认初始化。合并导出时将量化主干还原为稠密权重，请预留显存和磁盘。
- 另有 `adafactor`、`lion`、`muon`、`galore` 等优化器。`scheduler` 支持 `polynomial`、`wsd`、`onecycle`、`multistage` 和 `plateau` 等。`plateau` 依赖验证集，按验证结果更新。短跑后续训时应从第一步就指定完整调度长度。

## 蒸馏

```yaml
distillation:
  name: kl
  teachers:
    - {path: ../../outputs/teacher-a/v1/export, weight: 2}
    - {path: ../../outputs/teacher-b/v1/export, weight: 1}
  temperature: 2.0
  weight: 0.4
  hidden_weight: 0.1
  cache: true
```

教师是本地铺作导出目录，需与学生的词表 ID、布局、读出位置和答案代号一致。按权重平均各教师损失，再与真实标签损失混合。隐藏层监督要求池化后的特征形状一致。在线模式额外加载教师，命中缓存可以跳过教师前向。`puzuo doctor --verify-cache` 会检查教师缓存。

离线模式省略 `teachers`，在每条训练记录上增加 `teacher_logits`，按问题 ID 给出原始分数，例如 `{"q1":{"accept":1.8,"reject":-0.4}}`。开启选项打乱时用选项 ID 对齐。需要隐藏层监督时另提供 `teacher_hidden`。冻结特征训练请使用离线模式。

## 多卡与故障恢复

```bash
puzuo train recipes/assembly/model.yaml --gpus 0,1 --save-steps 1 --max-restarts 1
puzuo train recipes/multi-gpu/model.yaml --gpus auto
```

`--gpus` 使用当前进程可见的相对编号。`CUDA_VISIBLE_DEVICES=3,6` 下的 `0,1` 对应物理卡 3 和 6。`auto` 使用全部可见卡。可在工作台多选 GPU，或用 Python 的 `train(recipe, gpus=[0, 1])`。手动使用 `torchrun` 时省略 `--gpus`。

```yaml
distributed:
  devices: [0, 1]
  strategy: fsdp
  cpu_offload: true
```

默认多卡全参训练优先使用 FSDP2，常规 LoRA 和只训评分头使用 DDP。支持分片的 LoRA 可显式选择 FSDP2。CPU 卸载需要主机内存并增加传输量。安装 `pip install -e '.[deepspeed]'` 后可改用 `distributed: {devices: [0, 1], strategy: deepspeed, zero_stage: 2}`，支持 ZeRO-1、ZeRO-2 和 ZeRO-3（阶段 3 关闭梯度检查点）。保持设备数、策略、数据和依赖一致，使用 `puzuo train --resume RUN --gpus 0,1` 续训。

`analyze` 按配方里的设备数估计每卡常驻开销、激活和有效批量，CPU 分片另计。启动峰值、通信缓冲、教师、内存碎片和 I/O 仍需实测。用 `profile` 在目标设备上确认。

多机需共享相同路径和训练目录。在各节点分别运行下列命令，替换节点编号、可达地址及每次作业唯一的 ID。相同作业各节点使用相同 ID 和每机 GPU 数。

```bash
puzuo train recipes/assembly/model.yaml --nodes 2 --node-rank 0 \
  --master-addr train-host-0 --master-port 29500 --gpus 0,1 \
  --run-id review-001 --max-restarts 2 --save-steps 1
```

第二台机器使用 `--node-rank 1`。重启时查找同一作业最近的完整训练状态，在新的运行版本中续训。保留至少一个可续训断点。没有完整断点时会从初始输入重新开始。该机制要求节点和协调服务仍可用。单机双进程可测试协调流程，跨主机网络和共享文件系统仍需现场验证。
