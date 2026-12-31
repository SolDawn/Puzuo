# 训练规划和导出验收

[文档目录](README.md) · [配方库](../../recipes/README.md) · [组件索引](catalog.md) · [配置](reference.md) · [命令](commands.md) · [English](../en/training-export.md)

> [如何选择训练配置](#如何选择训练配置) · [检查训练效果](#检查训练效果) · [分组件优化和诊断](#分组件优化和诊断) · [跳接、共享和条件分支](#跳接共享和条件分支) · [导出范围与验收](#导出范围与验收)

先用[基础配方](../../recipes/example/model.yaml)跑通训练，再把以下字段合并进已有的 `training` 和 `export`。保留原来的主干、训练集和验证集。

```yaml
training:
  strategy: auto
  objective: balanced
  memory_utilization: 0.90
  oom_retries: 2
  save_steps: 100
  save_total_limit: 3
  eval_steps: 100
export:
  bundle: true
  verify:
    enabled: true
    split: validation
    min_agreement: 0.99
    max_f1_drop: 0.01
    max_probability_drift: 0.05
```

在仓库根目录运行。若修改了其他配方，请同时更换配方和请求路径。

```bash
recipe=recipes/example/model.yaml
puzuo analyze "$recipe" --json
run=$(puzuo train "$recipe")
puzuo export "$run" --sample recipes/example/request.json
```

上面的配方已启用验收和打包。也可在导出时用 `--verify --bundle` 开启。`--sample` 会将样例请求和响应存入交付包，请使用可公开的数据。设置 `export.on_finish: true` 可在训练结束时自动导出，此时跳过手动导出步骤。

## 如何选择训练配置

`training.strategy: auto` 会检查设备和组件支持的变长注意力、BF16、共享前缀、特征缓存、长度分桶和重计算。显式设置优先。`memory_utilization` 是预算目标，实际峰值可能更高。在 `reports/planning.json` 查看最终选择。多卡仍需指定 `distributed.devices` 或 `--gpus`。

新建单设备训练时，可设 `plan_trials` 为 1 到 6，每次试跑 `plan_steps` 步，默认 3 步。试跑会增加启动和编译成本。也可用[短跑调优命令](commands.md#analyze--profile--tune)单独比较学习率。

| `objective` | 试跑如何选择 |
| --- | --- |
| `balanced` | 综合吞吐和显存占用 |
| `speed` | 优先吞吐 |
| `memory`、`stable` | 优先较低峰值。`stable` 的自动批量更保守 |
| `quality` | 比较试跑末步训练损失。用独立验证集确认最终效果 |

- `workers` 大于 0 时可设置 `prefetch_factor`。`bucket_window` 控制长度分桶窗口。`compile` 为 true 时使用 `torch.compile` 动态形状编译，第一次编译可能耗时，适合先比较多步吞吐。编译、动态任务权重和 EMA/SWA 当前使用单设备。
- 多卡全参训练按原有规则优先 FSDP2，常规 LoRA 默认 DDP。DeepSpeed 可选 `zero_stage` 为 1、2 或 3。阶段 3 使用 FP32 主参数，需要关闭梯度检查点，初始化、验证和保存时需要容纳完整参数。先用目标规模做显存检查。
- 单设备遇到 OOM 时，优先恢复最近一个文件完整、保留优化器状态的检查点。拆分逻辑批次并保留样本进度、联合问题分组和优化器步数。反馈采样器、嵌入和检索损失可能依赖同批样本，训练阶段遇到 OOM 时停止并保留原始错误，避免自动拆分改变训练目标。无可恢复检查点时，新训练可以减小批量从初始权重重试。分布式故障沿用弹性重启策略。

## 检查训练效果

先用 `strategy: auto` 和默认目标 `balanced` 跑一轮。若显存紧张，可在相同配方上临时切换到 `memory`，原文件保持不变。

```bash
puzuo train recipes/example/model.yaml --set training.strategy=auto --set training.objective=memory
```

### 先看计划，再看实际执行

1. 在训练版本的 `reports/planning.json` 中查看实际后端 `backend`、是否允许共享前缀 `shared_prefix_training`、每卡批量 `batch_size` 和词元预算 `max_batch_tokens`。自动规划会保留显式设置。
2. 在终端的 `shared prefix` 行或 `logs/metrics.jsonl` 末行的 `shared_prefix_batches` 查看实际打包批次。基础配方中的材料较短，显示 0 也可能正常。检查同一批里是否有多道题共享材料，以及读出是否支持共享。比如 `question-mean` 支持，`attention-pooling` 按题单独执行。
3. 固定输入、训练步数、批量和精度，再比较以下指标。若更换了批量，还应对照每次更新处理的问题数和验证集表现。

| 训练汇总字段 | 怎么看 |
| --- | --- |
| `questions_per_second` | 每秒处理的问题视图数。分母为训练时间，扣除验证和检查点保存时间。短任务还应比较完整命令耗时 |
| `peak_allocated_bytes_by_rank` | 各进程的 PyTorch 峰值分配字节数。多卡取最大值，除以 2³⁰ 得到 GiB。CPU 运行时可能为空 |
| `forward_tokens` | 前缀打包可减少前向词元。计算图按逻辑输入计数，复用编码器后该值可能不变 |

### 影响吞吐和显存的因素

- **前缀打包**。变长注意力按实际后端的规则打包。稠密 SDPA 要求填充后的总位置数减少，且注意力矩阵元素总数不增加。整组不满足条件时，手动启用共享前缀且未设置优化目标，或目标为 `memory` 时，还会尝试把最长的一组按后缀长度拆开。这样可能节省显存，也可能降低吞吐。
- **掩码生成**。安装 Triton 且 NVIDIA GPU 计算能力至少为 8.0 时，至少包含 1,048,576 个元素的打包掩码可用融合算子生成。小掩码和 CPU 使用 PyTorch。
- **批量与多卡**。自动批量规划在适用时为长短差异大的输入扩大长度分桶窗口，保留用户指定的 `bucket_window`。顺序采样按批内最长输入检查填充预算。非顺序多卡训练在每一步匹配相近的估算工作量，再按各卡累计工作量分配批次。
- **计算图**。两条分支使用同一评估模式编码器且输入相同时可以复用输出。不同文档即使长度相同也需各自编码。详见[计算图执行规则](networks.md)。

[四组训练对照与复现步骤](../../benchmarks/README.md#training-execution--训练执行优化) · [原始数据](../../benchmarks/results/execution-h100.json)

### 断点恢复

自动恢复跳过文件校验失败或缺少训练状态校验值的检查点。`oom_retries` 限制本次启动的显存不足重试总次数。跨版本续训仍需通过训练环境和组件指纹检查，升级前请保留原版本运行环境。详见[多卡与故障恢复](assembly.md#多卡与故障恢复)。

## 分组件优化和诊断

```yaml
training:
  parameter_groups:
    backbone.layers.0-3: {trainable: false}
    backbone.layers.4-7: {start_step: 101, learning_rate: 2e-5}
    projector: {learning_rate: 2e-4, weight_decay: 0.01}
    heads.choice: {learning_rate: 1e-4}
  multi_task: pcgrad
  diagnostics: true
  ema_decay: 0.995
  swa_start: 500
callbacks:
  - {name: tracker, backend: tensorboard}
```

只保留实际存在且由当前调优器开放的参数组。选择器可用 `backbone`、层区间、`fusion`、`projector`、`decoder`、`head` 和 `heads.<任务名>`。起止步从 1 开始且包含两端。分组与诊断适用于单卡和普通 DDP。`diagnostics` 会复制参数到 CPU，在 `logs/events.jsonl` 中记录梯度、相对更新量和动态任务状态，适合调试。

`multi_task` 默认 `static`。`pcgrad` 汇总同一优化器步内的梯度，按固定任务顺序对每对任务实际共享的参数做冲突投影，保留各自独立任务头的梯度。`gradnorm` 根据梯度范数与损失变化平衡任务，`uncertainty` 学习各任务的对数方差。动态方式暂不支持蒸馏。每个任务独立保留梯度会增加显存。EMA 和 SWA 在 CPU 保存额外 FP32 参数，随训练状态一起恢复。导出时通过 `--average ema`、`--average swa` 或 `--average last:3` 选择。最后一种需要保留至少三个检查点，平均期间需要额外主机内存。

`analyze` 的 `quality` 按处理后的输入检查重复、跨集重叠、标签冲突和频率。重复加权采样也会产生相同输入，请结合采样规则判断。连续两次验证准确率下降且移动训练损失下降时，日志会提示检查过拟合。用 `evaluate` 的预测文件和 `puzuo errors` 继续检查错例。

`duplicate_questions` 统计每个分片内首次出现之后的重复次数。`cross_split_questions` 对每对分片分别统计共同的不同问题。同一问题同时出现在训练、验证和测试集中，三个分片对各记一次。标签按任务编码后比较，候选项顺序不同的等价答案不会被误报。`conflicts` 最多展示 20 条冲突及其分片和行号。

回调默认接收 `step`。自定义组件声明 `lifecycle = True` 后可接收 `start`、`step`、`validation`、`save`、`end`。`tracker` 只在主进程写本地文件，按需安装 tensorboard、wandb、mlflow 或 swanlab 对应 SDK。W&B 使用 offline，SwanLab 使用 local，MLflow 使用运行目录内的独立数据库。

## 跳接、共享和条件分支

```yaml
projector:
  - {name: residual, hidden_size: 64}
  - {share: 0, from: input, add: 0, when: [choice]}
heads:
  choice: linear
  score: linear
  noul: linear
```

编号从 0 开始。`from` 指定输入，默认取上一层。`share` 重用前层参数，`add` 加上同宽的前层输出，`input` 表示投影链入口。`when` 按任务选择该层结果，其他任务沿用该层输入，因此需要等宽变换和逐任务 `heads`。条件选择在计算后执行。必须只引用前层，所有层都应连接到最终输出。

## 导出范围与验收

| 选项 | 输出及限制 |
| --- | --- |
| 默认 `merged` | 原生 Puzuo 目录。`--quantization` 可选 `bf16`、`fp16` 或 `int8`。 |
| `--format adapter` | 非分片 PEFT 适配器、评分头、决策配置和基座指纹。需原始主干，不含优化器。PiSSA、平均、合并校验和量化不适用。 |
| `sharded` | 原生包，按 `max_shard_bytes` 控制分片大小，默认 1,000,000,000 字节。单个张量不可拆分。 |
| `hf` | 在原生包下写入 `hf/`，供 Transformers 的 `AutoModelForSequenceClassification` 加载。 |
| `onnx` | 在原生包下写入 `onnx/model.onnx` 和 `onnx/interface.json`。安装 `pip install -e '.[onnx]'`。 |

### 选择可移植格式

HF 和 ONNX 支持 Llama、Qwen2、Qwen3、BERT、DistilBERT、ELECTRA、RoBERTa 和 XLM-R 的单路文本分类。选择 `question-mean`、`question-last` 或联合布局的 `question-anchor`，搭配 `linear` 或 `mlp` 评分头。可以顺序串联 `linear`、`layernorm`、`rmsnorm`、`dropout` 投影层。注意力模式仍须满足主干和布局约束。多主干、条件分支、跳接、多层融合、序列解码和自定义计算图请用 `merged`。转换和回读会使用额外的 CPU 内存。

对照各目标子目录的 `interface.json` 准备输入。所有索引从 0 开始。输入为 int64，按右侧填充，输出为未校准的 logits。按 `rows` 选出题型对应的列并应用原生包保存的温度，再按任务归一化。

| 输入 | 形状 | 说明 |
| --- | --- | --- |
| `input_ids`、`attention_mask` | [批量, 词元数] | 有效位置掩码为 1，填充为 0 |
| `prefix_lengths` | [批量] | 仅 `prefix` 和 `blocks` 使用。每行的材料前缀长度，由渲染后的模板确定 |
| `anchors` | [问题数, 2] | 仅 `question-anchor` 使用。每行是序列在批内的下标和问题取分位置。此时 ONNX 需启用动态形状，暂不支持 AWQ/GPTQ |

因果注意力、`question-last`、无偏置直接线性头且具有填充代号时，HF 使用标准分类器。其余受支持组合会在 `hf/` 内附带独立的 `modeling_puzuo.py`，仅依赖 PyTorch 与 Transformers。若 `interface.json` 的 `requires_custom_code` 为真，请先检查代码并确认来源可信，再显式设置 `trust_remote_code=True`。直接加载原生 Puzuo 包可继续使用请求字典。

### 发现与扩展格式

在训练前运行 `puzuo check`。工作台的「检查点与导出」会展示已发现的格式、参数和可静态判断的不兼容原因。插件还可以在导出前检查实际配方。默认保留训练时记录的格式和参数。单次覆盖不会改写配方。参考[第三方导出插件](components.md#开发导出插件)。

```bash
puzuo components list --kind exporters
puzuo components compatible --with exporters/hf --backbone bert
puzuo export outputs/review/v1 --format hf --verify
puzuo export outputs/review/v1 --format sharded --format-options '{"max_shard_bytes":536870912}'
```

### ONNX 量化与导出验收

```yaml
export:
  format: onnx
  precision: int4
  dynamic_axes: true
  exclude: ["/head/"]
  verify: true
  bundle: true
```

ONNX 精度支持 `fp32`、`fp16`、`int8`、`int4`、`awq`、`gptq`，可通过 `--precision` 覆盖。`exclude` 以 ONNX 节点名子串排除量化。`int4`、`awq` 和 `gptq` 默认保留评分头精度。`awq` 和 `gptq` 要求独立 `data.calibration`。AWQ 在本地样本上搜索逐通道缩放，再按 32 个权重分块量化。GPTQ 使用 ONNX Runtime 的权重量化模块。静态形状请设 `dynamic_axes` 为 `false` 并指定 `sequence_length`，默认 512，批量固定为 1。超过固定长度会拒绝校验。

`verify` 默认在 `validation` 上逐任务比较检查点与重新加载的目标模型。可选 `test`。逐项检查预测一致率、可用的 F1 以及所有选项的最大概率偏差。标量任务用 `export.verify.max_prediction_drift` 限制绝对预测偏差。该值以目标变量的单位表示，可以是任意非负有限数。省略时沿用 `max_probability_drift`。任一任务超限则取消发布。通过后 `reports/` 下有 `verification.json`、`evaluation.json`、`benchmark.json`，耗时包含完整评估与写预测文件。`bundle` 额外生成模型卡、依赖清单和使用说明。`manifest.json` 记录包内文件校验值。

一次导出内，未变动的 `.safetensors` 权重可在生成完整性记录和交付清单时复用 SHA-256 摘要。后续独立校验会重新读取文件。
