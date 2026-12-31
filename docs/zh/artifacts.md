# 训练产物与部署

[文档目录](README.md) · [配方库](../../recipes/README.md) · [组件索引](catalog.md) · [配置](reference.md) · [命令](commands.md) · [English](../en/artifacts.md)

> [训练日志与事件](#训练日志与事件) · [检查点](#检查点) · [合并与部署](#合并与部署) · [版本分片与共享缓存](#版本分片与共享缓存)

`recipes/` 下的配方默认写到与 `recipes/` 同级的 `outputs/<name>/`。放在其他位置的配方，默认写到相对配方目录的 `../outputs/<name>/`。可以在 `model.yaml` 中用 `output` 指定路径。传配方目录和传该目录的 `model.yaml` 会得到同一位置。

```text
outputs/review/v1/
├── logs/
│   ├── train.log
│   ├── metrics.jsonl
│   └── events.jsonl
├── reports/                             # 规划或评测报告（按需生成）
├── annotations.json                     # runs tag
├── run.yaml
├── components/
├── prepared/                            # data.snapshot_prepared: true 时生成
├── checkpoints/
│   ├── best.json                        # training.best_model
│   └── step-00000500/
│       ├── adapter_config.json
│       ├── adapter_model.safetensors
│       ├── decision_head.safetensors
│       └── training_state.pt
├── provenance/
│   └── export.json
└── export/                              # 开启合并或主动导出时生成
```

上图是 LoRA 版本。单卡和 DDP 全参训练用 `backbone.safetensors` 保存 FP32 主干。FSDP 把模型及可续训的优化器分片写入 `checkpoints/step-*/shards/`，所有进程在共享文件系统上共同发布检查点。续训使用与原训练相同的进程数。评测与导出可在单张 GPU 或 CPU 上从分片还原完整模型。只训 Head 时，checkpoint 保存评分头，run 记录固定主干的内容指纹。三种模式都用相同的评测、续训和导出命令。

PiSSA 训练版本还包含 `pissa-initial.safetensors`，其中保存第一次分解得到的 A、B 和各层缩放系数。每个 checkpoint 的 `pissa-initial.sha256` 校验同一份初始因子。评测、续训和合并导出从原始主干和该文件重建剩余权重。checkpoint 中的 adapter 需要配合剩余权重使用。部署请使用铺作合并好的模型。搬迁时复制整个版本目录。续训产生的新版本会带上自己的初始因子。最终 `export/` 可独立部署。`training_summary.pissa_setup_seconds` 单独记录初始化或恢复耗时，`pissa_stage_seconds` 分别记录复制投影、PEFT 初始化、提取与读写因子、重建残差、安装适配器和校验的耗时。残差在权重所在设备上按块用 FP32 重建。评测报告的 `lora_options` 记录配方选择的变体。

版本目录里的 `run.yaml` 是含权重和数据指纹的运行快照。继续训练用 `puzuo train --resume outputs/review/v1`，新建实验用原来的模型配方。

## 训练日志与事件

训练开始时显示模型组件、训练视图数、实际批大小设置、并行方式和启用的优化。交互终端用两行展示进度和性能，按可用宽度显示各项指标。结束时汇总本次运行的耗时、各题型平均损失、rank 0 使用共享前缀的微批比例和各卡中的最高显存分配峰值。默认只有 rank 0 写入训练日志。

| 文件 | 适合查看的内容 |
| --- | --- |
| `logs/train.log` | 从加载训练模型开始的文本日志，包括训练配置摘要、验证结果、检查点路径和自动导出结果 |
| `reports/planning.json` | 自动规划或按微批量限制恢复时生成。记录后端、批量、词元预算和共享前缀设置。[对照实际指标](training-export.md#检查训练效果) |
| `logs/metrics.jsonl` | 每行一个带 UTC 时间和全局优化器步数的 JSON 对象，可以跨版本比较或绘制曲线 |
| `logs/events.jsonl` | 按发生顺序记录运行事件，包含 `metrics.jsonl` 的所有记录。可用 `tail -f` 跟踪 |

两个 JSONL 文件共用 `schema_version`（当前为 1）、`run_id`、`event`、UTC 时间 `time` 和优化器步数 `step`。旧版本可能只有指标文件。用 `puzuo runs show RUN --json` 的 `events_file` 查找事件文件。

- 创建版本后记录 `run_started`（此时尚未恢复步数），完成模型初始化或恢复后记录 `training_started`。
- `train` 的 `loss_mean` 是本次运行最近 20 个已完成优化器步的平均损失，包括未写入日志的步。`grad_norm` 是裁剪前的梯度范数。`allocated_bytes` 是 rank 0 当前已分配的 CUDA 显存，CPU 上为 `null`。
- 验证记录 `validation_started` 和 `validation`，保存记录 `checkpoint_started` 和 `checkpoint_saved`。后台保存完成后才记录成功，事件中的步数对应保存的检查点。
- 自动导出记录 `export_started` 和 `export_completed`。若导出失败，`training_summary.status` 为 `export_failed`，已保存的检查点仍可使用。
- 成功结束时记录 `run_completed`，捕获异常或键盘中断时记录 `run_failed` 或 `run_interrupted`，包含出错阶段和最近保存的检查点。进程被强制结束时可能没有结束事件。

`event: train` 记录当前优化器步的 loss、各参数组实际使用的学习率（例如 LoRA+ 的 `lora_A`、`lora_B` 以及同时训练的 `head`）、累计题目和前向 token 数。每个版本的第一步、最后一步和 `training.logging_steps` 指定的间隔都会记录。吞吐和 ETA 根据本版本开始执行优化器步以来的耗时估算。续训继承全局步数与累计计数，单独记录本次的速度和耗时。

启用 `training.eval_steps` 后，每次验证额外写一条 `event: validation`，记录实际 choice 策略和每个题型的指标。单独运行 `evaluate --output` 生成的报告仍保存在指定位置。

训练版本保存所选 Python 组件的代码和资源、模板、标签、参数及依赖指纹。续训、评测和导出会校验快照。检查点的 `checksums.json` 用于检查文件完整性。运行 `puzuo runs verify RUN` 可主动验证。

在项目根目录用 `puzuo runs list` 查找运行版本，用 `puzuo runs show outputs/review/v1` 查看该版本已保存的检查点、默认导出和评测报告。

### 跨版本兼容

- **共享缓存。** 分词器、配方、数据准备代码或相关依赖的指纹发生变化时，新训练会自动准备新的缓存条目。开启 `data.snapshot_prepared` 可以随训练版本保存分片。
- **训练检查点。** 续训要求依赖版本和训练代码指纹与记录一致。升级后需要继续训练时，使用原来的训练环境。评测和导出会检查产物格式、主干权重、适配器和扩展。
- **独立导出。** 推理会检查保存的配置、组件源码和主干要求。重要模型可以保留其导出环境。若新版框架拒绝旧产物格式，使用与产物匹配的 Puzuo 版本和环境加载或导出。

最终的 `training_summary` 分别记录数据准备、模型加载与初始化、冻结特征准备、组批、优化器步骤、验证、保存检查点和可选导出的耗时。报告还记录整条命令的墙钟时间以及 `by_task` 中各题型的训练视图数和未加权平均损失。pointwise 视图归入原始题型。

多卡训练时，各 GPU 分批执行定期验证，结果分块汇总，再按数据集原顺序生成一份报告。Gloo 可用时在 CPU 上汇总。FSDP 选用 `balanced` 或 `speed` 时，如果主机内存够用，两次保存之间也有足够的训练时间，就可以后台写入中间检查点。同一时间最多有一个待完成的保存，完整写入后才发布。训练退出或开始自动导出前会确认最终检查点完整落盘。`checkpoint_seconds` 记录训练实际花在准备快照、同步保存和等待写入上的时间。

## 检查点

```yaml
training:
  save_steps: 500
  save_total_limit: 1
  export_on_finish: false
```

每隔指定的优化器步数保存一次。训练成功结束时，最后一步也会保存，正好到保存间隔时只保存一次。新检查点完整写入后，才删除该版本中更早的检查点。默认保留一份，`save_total_limit: 3` 保留最近三份。

- 启用选优后，`best_checkpoint` 标记最佳步，`early_stopping` 记录早停。工作台暂停请求会产生 `pause_requested` 和 `run_paused`。最新和最佳检查点都受保护，限额为 1 时可能保留两份。详见[实验与工作台](workbench.md)。

`save_steps: null` 关闭周期性保存。`save_total_limit: 0` 只在训练结束时保存模型权重，可用于测试与导出。完整续训依赖 `training_state.pt`。

```bash
puzuo train --resume outputs/review/v1 --max-steps 1200
puzuo evaluate outputs/review/v1 --split test
puzuo export outputs/review/v1 --device cpu
```

这些命令接收整个版本目录时会选最新 checkpoint，也可传 `outputs/review/v1/checkpoints/step-00000500` 指定某一步。续训会创建新版本。`--max-steps` 包含已经完成的优化器步数。测试默认只输出到终端，可以用 `--output` 保存汇总，用 `--predictions` 保存逐题预测。

## 合并与部署

`training.export_on_finish: true` 会在训练成功后从最终 checkpoint 合并，写入 `vN/export/`。也可以稍后用 `puzuo export` 手动合并，并用 `--output` 选择目录。合并失败后可以用已保存的 checkpoint 重试。

默认合并目录包含主干权重、分词器、评分头、`prompt.jinja`、`decision_config.json` 和 `integrity.json`。部署时把导出目录整个复制即可。旁边的 `provenance/<导出名>.json` 随训练 run 保留，每个导出分别保存溯源记录，INT8 也一样。导出保留配方的注意力模式、模板和取分位置。推理默认使用 SDPA，显式指定的 `infer --attention-backend` 必须兼容保存的注意力模式。用 Gemma 3 或 Qwen3.5 复合权重训练时，导出保存其中的文本主干。

将 LoRA 合并到 BF16 主干时，更新后的权重会舍入到 BF16。与合并前的 checkpoint 评测相比，选项概率可能略有变化，得分接近的两个选项可能交换顺序。

`decision_config.json` 声明部署主干、题型、评分头、答案代号行序、渲染约定和运行时温度。[部署 JSON Schema](../../puzuo/schemas/decision.schema.json)

部署框架通过 `format_id: "puzuo-decision-v1"` 识别 Puzuo 部署格式及其版本。`name` 来自模型配方，推理响应会将它返回在 `model` 字段中。升级部署格式后，请从训练 checkpoint 重新导出。

答案代号仅在 `head.rows` 中保存一份。各题型用 `start` 和 `count` 引用连续行，非连续行使用有序的 `indices`。导出时按选中的主干和读出展开内置模板。导出固定选项策略，切换策略需要重新导出。

`provenance/<导出名>.json` 保存 checkpoint 身份、训练与组件配置、依赖指纹、校准方法和来源。`integrity.json` 校验分词器、模板、配置、评分头和主干权重。单文件权重校验 `model.safetensors`，分片权重校验索引及其引用的每个分片。实验启动脚本、调度日志和对照评测放在 `experiments/<名称>/`，框架日志放在训练 run 的 `logs/`。

导出的 `implementations` 保存运行所需的组件指纹、参数、显式来源和依赖。默认使用部署环境中匹配的实现。`--include-component-code` 或 `export.include_component_code: true` 会携带运行时源码。审查代码后才能使用 `--trust-export-code` 或 `DecisionModel(..., trust_export_code=True)` 加载。

```bash
puzuo infer --model outputs/review/v1/export --request ./request.json --device cpu
```

### 验收后交付哪些文件

在[快速开始](../../README.zh-CN.md#快速开始)中，`--verify --bundle --sample` 给原生合并目录增加了以下文件。用 `puzuo infer --model` 时仍指向整个 `export/`。

| 相对 `export/` 的路径 | 用途 |
| --- | --- |
| `reports/verification.json` | 查看 `passed` 和 `tasks`，按题型核对检查点与导出模型的差异 |
| `reports/evaluation.json`、`reports/benchmark.json` | 查看评测结果和本次验收耗时，计时包含文件读写 |
| `model_card.json`、`requirements.txt`、`README.md` | 说明模型、依赖版本和使用方法 |
| `request.json`、`response.json` | 随包保存的样例。使用自己的数据前请先脱敏 |
| `manifest.json` | 核对交付文件的 SHA-256 |

验收失败时，目标目录不会发布。先查看终端指出的题型和超限指标，再用同一检查点、同一数据和原精度导出作对照。要保留已有导出，请用 `--output` 指定新目录。[验收阈值和格式限制](training-export.md#导出范围与验收)

### INT8 导出

```bash
puzuo export outputs/review/v1 --quantization int8
puzuo infer --model outputs/review/v1/export-int8 --request recipes/example/request.json
```

LoRA（含 PiSSA）、只训评分头和全参训练的检查点均可导出 INT8，全参训练也支持从 FSDP 分片恢复。导出程序在加载模型权重前检查量化依赖。

框架先恢复主干，有适配器时合并其权重，再对符合量化条件的主干线性层权重按输出通道做对称 INT8 量化，以 Transformers 支持的 torchao safetensors 格式保存。词嵌入、归一化层和单独的评分头保留原精度，融合存储的专家权重也可能保留原格式。推理时按产物配置自动加载。导出 FSDP 全参检查点时，框架在 CPU 上从分片恢复 FP32 主干，再在所选设备上量化。主机需为完整 FP32 主干预留内存。仅量化权重可以减少文件大小和常驻显存，推理延迟需要在目标设备上实测。

配置了校准集时，导出会用量化后的主干重新拟合温度。显式传入 `--evaluation` 会复用指定检查点评测报告中的温度。要单独衡量量化影响，可从同一检查点导出两个版本，固定相同温度，在独立验证集上比较答案和置信度。

用 `puzuo evaluate EXPORT --data validation.jsonl --compare EXPORT_INT8` 可以评测并比较两个独立导出目录。权重大小和 CUDA 峰值分配量与评测指标一起写入报告。若两份产物使用不同温度，对照结果反映各自产物最终的行为。

## 版本分片与共享缓存

预处理数据默认只保存在共享缓存中（`data.snapshot_prepared: false`）。缓存清理后，续训、评测和校准可用原始 JSONL、匹配的权重和原数据准备环境重建分片。

设置 `data.snapshot_prepared: true` 可随版本保存 `prepared/<分片名>.jsonl`。训练与评测的分片准备参数不同时，还会保存 `prepared/train-evaluation.jsonl`。带快照的版本可在原始 JSONL 移走或共享缓存清理后继续使用这些分片。

新开一组实验，直接运行 `puzuo train`。它会读取各分片的原始 JSONL，按文件内容和实际准备设置查找共享缓存。下表假设上次训练的条目还在，其他条件相同。需要重新准备时，如果之前的另一组实验已生成匹配的分片，也会直接复用。

| 这次实验改了什么 | 哪些分片能复用 |
| --- | --- |
| 学习率、批大小、训练轮数或 LoRA 秩 | 所有分片 |
| 在同一个整题读出下，把 `linear` 换成 `mlp` | 答案行数和用于初始化评分头的标签 token ID 相同时，所有分片都能复用 |
| 移动 JSONL 并更新配方路径，或只编辑验证集 | 文件字节相同就能复用。只编辑验证集时，仅验证集需要重新准备 |
| 换主干 checkpoint | 若 `config.json` 和分词器文件内容相同，只换权重仍可复用。主干配置或分词器文件有变化时，所有分片都需要重新准备 |
| 改模板正文、标签内容、启用的题型、读出方式、注意力模式或提示词长度上限 | 所有分片都需要重新准备，因为这些设置参与生成模型输入或取分位置 |
| 改选择题策略或数据随机种子 | 按训练和评测各自生效的设置判断。只改训练策略且评测策略保持原值时，验证集和测试集可复用。`data.seed` 默认取 `training.seed`，实际数据种子改变会重新准备所有分片 |

缓存也记录数据准备代码及相关依赖的版本，例如 `tokenizers`。升级后指纹发生变化时，下一次新训练会按新指纹准备数据。

分词缓存默认位于 `${XDG_CACHE_HOME:-~/.cache}/puzuo/prepared/`。设置 `PUZUO_CACHE` 后，分片存放在 `$PUZUO_CACHE/prepared/`。同一文件系统支持硬链接时，多个版本和缓存可以共享一份分片的磁盘空间。保存快照时，会在跨文件系统或无法创建硬链接的情况下复制分片。请将分片视为只读。`runs show` 显示每份分片的逻辑大小。`cache size` 和 `cache prune` 面向跨项目的共享缓存。清理后，已随版本保存的分片依然可读，下一次新训练遇到缺失的条目会从原始 JSONL 重建。使用硬链接时，最后一个链接删除后才会释放对应的磁盘空间。

只训 Head 时，FP32 读出向量缓存在与 `prepared/` 同级的 `features/`。训练集和启用定期验证的验证集分别提取。同机兼容的多张 GPU 按整批分工提取未缓存的特征，再发布一份完整缓存。换 Head 命中缓存时，每批直接读取对应分片的特征、监督目标和选项映射，跳过主干前向计算以及提示词 token 的读取和填充。最后一条 `training_summary` 分别记录训练集、验证集是否命中缓存，并记录特征准备总耗时、实际后端、重算和共享前缀的微批次数、吞吐以及各 GPU 进程的峰值已分配字节数。
