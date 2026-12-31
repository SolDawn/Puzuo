# 配置参考

[文档目录](README.md) · [配方库](../../recipes/README.md) · [组件索引](catalog.md) · [命令](commands.md) · [English](../en/reference.md)

先按任务选择布局、读出和评分头，再确定训练与导出设置。下表列出常用字段，组件参数以[内置组件索引](catalog.md)为准。

示例配方首行的 YAML language server 注释用于编辑器补全和校验。复制配方后，按新目录更新指向[模型配方 Schema](../../puzuo/schemas/model.schema.json) 的相对路径。

---

## 目录

- [顶层字段](#顶层字段)
- [组件引用写法](#组件引用写法)
- [backbone · 主干](#backbone--主干)
- [模型启用的题型](#模型启用的题型)
- [template · 模板](#template--模板)
- [readout · 读出](#readout--读出)
- [head · 评分头](#head--评分头)
- [data · 数据](#data--数据)
- [training · 训练](#training--训练)
- [attention 模式](#attention-模式)
- [答案代号](#答案代号)

---

## 顶层字段

`extends` 可复用其他配方。每个相对路径以声明它的文件为起点。未知键会报错。

| 字段 | 必填 | 默认 | 说明 |
| --- | --- | --- | --- |
| `name` | 否 | YAML 文件名（`model.yaml` 使用文件夹名） | 模型名。用于产物目录和推理返回值。必须是单个目录名，不能含 `/`、`\` 或控制字符 |
| `backbone` | 否 | 见下 | 主干权重与适配 |
| `question_layout` | 否 | `independent` | `joint` 将一份材料和同条记录中的多道题一起渲染 |
| `types` | 否 | 随读出选择 | 配方启用的题型 |
| `labels` | 否 | `standard` | 启用题型使用的答案代号表 |
| `template` | 否 | 随布局选择 | 提示词模板 |
| `readout` | 否 | 按布局选择 | 独立时为 `question-mean`，联合时为 `question-anchor` |
| `head` | 否 | `linear` | 评分头 |
| `network` | 否 | 无 | [多输入分支、跨模型交互和混合网络](networks.md) |
| `features` | 否 | 最后一层 | 选择层、辅助主干和融合方法 |
| `projector` | 否 | 无 | 按顺序变换特征，可[跳接和共享权重](training-export.md#跳接共享和条件分支) |
| `heads`、`task_losses` | 否 | 共享头和全局损失 | 按题型设置评分头与目标，见[多任务配方](../../recipes/assembly/model.yaml) |
| `decoder` | 否 | 无 | [序列标注](assembly.md#每句只编码一次)中的解码方式 |
| `tuner`、`optimizer`、`scheduler` | 否 | 按训练配置 | [微调、优化器和调度](assembly.md#微调优化器和调度) |
| `distributed` | 否 | 按启动方式 | [多卡设备与并行策略](assembly.md#多卡与故障恢复) |
| `export` | 否 | 手动合并 | [自动导出、格式、验收和打包](training-export.md#导出范围与验收) |
| `data` | **是** | — | 至少要有 `data.train` |
| `training` | 否 | 见下表 | 训练参数 |
| `output` | 否 | `recipes/` 下的配方写到 `outputs/<name>` | 训练产物目录。[路径规则](artifacts.md) |
| `deployment.choice_strategy` | 否 | 随训练策略 | 评估和部署使用 `listwise` 或 `pointwise` |

YAML 里**重复键会报错**（包括展开 merge 之前的显式键）。

下面是 `recipes/review/model.yaml` 中的一份自定义配方，数据和组件目录由项目提供。想直接用仓库数据跑通流程，可以从[快速开始](../../README.zh-CN.md#快速开始)入手。

```yaml
name: review

backbone:
  path: ../../weights/Qwen3-0.6B
  attention: causal

types: [noul, choice, score]
labels: standard
template: independent

readout: question-mean

head:
  name: mlp
  options:
    hidden_size: 128
    dropout: 0.1

data:
  train: ../../data/order/train.jsonl
  validation: ../../data/order/validation.jsonl
  calibration: ../../data/order/calibration.jsonl
  max_prompt_tokens: 4096
  shuffle_choice: true
  choice_pair_fraction: 0.5

training:
  epochs: 3
  batch_size: 4
  gradient_accumulation: 4
  lora_rank: 16
  lora_lr: 5e-5
  head_lr: 1e-4
  eval_steps: 50
  save_steps: 100
  choice_consistency_weight: 0.1
```

---

## 多题联合布局

所有内置文本主干都可设置 `question_layout: joint` 启用联合布局。JSONL 沿用 `state`、按输入顺序排列的 `questions` 和逐题 ID 对齐的 `targets`。

从现有配方切换时，如果写过 `template: independent`、`readout: question-last` 等独立布局的选择，删去这些字段即可使用联合布局的默认组合。也可以按公开名选择自己的联合模板。

```yaml
question_layout: joint
backbone:
  path: ./weights/Qwen3.5-4B
data:
  train: ./train.jsonl
```

每条 JSONL 是独立的一组。每个块包含材料和一组题目，在每道题的锚点取向量、逐题打分。损失按题数归一化，batch size 按块数计算。默认用 SDPA，同一块的有效 token 在全注意力层互相可见。Qwen3.5 的循环层仍按自然顺序计算。支持的文本主干也可以显式设 `backbone.attention: causal`，使用从左向右的可见性。

因果推理时，同一请求的连续分块可以复用完全相同的 token 前缀对应的主干状态。使用 eager 或 SDPA 时，Llama 的 `default` 和 `llama3` 旋转位置编码均支持复用。第一个块填充缓存。在 SDPA 下，后续两段较短的题目可以在一次前向中分别按自己的位置取分，两段之间的注意力相互隔离。Qwen 主干含有全注意力层且采用默认旋转位置编码时也支持复用。双向推理按每个块内的题目重新计算材料的表示。训练每轮直接读取 prepared 分片中已经分词的块。

默认模板和读出分别是 `joint` 和 `question-anchor`。在配方里声明 `prompt.score_anchor`，在每道题的取分位置放置一次 `question.anchor`。标记必须能经分词器编码为一个 token 并解码回原文。联合提示词无需材料分隔符。[模板变量](components.md#模板)

```jinja
{{ input.material }}
{% for question in questions %}
{{ question.text }}
{% for option in question.options %}{{ option.label }}. {{ option.text }}{% endfor %}
{{ question.anchor }}
{% endfor %}
```

## 组件引用写法

![每条分支是一份独立配方。Qwen3 搭配 score、independent、question-last、mlp 得到等级评分模型；搭配 choice、independent、candidate-last、candidate-linear 得到候选选择模型。两份配方都使用 standard 答案代号。](../../.github/assets/zh-CN/puzuo-assembly.svg)

所有组件按公开名选择。项目目录可以仅包含新增组件。`head` 还接受带 `name` 和参数的映射。参阅[配置与接口](platform.md)。

训练视图由 `data.choice_strategy` 选择。验证、评估、校准和导出推理共用 `deployment.choice_strategy`。训练使用 `pointwise` 时默认继承该值，使用 `listwise` 或 `both` 时默认部署为 `listwise`。可显式设为 `deployment: {choice_strategy: pointwise}`。指标和逐题预测按原始问题 ID 汇总，每道选择题计一次。

```yaml
template: independent
head:
  name: mlp
  options:
    hidden_size: 128
```

同一配方共用模板、读出和注意力模式。`head` 为所有题型提供共享评分头。使用整题读出和 `listwise` 策略时，可以用 `heads` 为每个启用的题型分别指定评分头。上图的逐候选读出和整题读出需要两份配方，可以共用主干权重。

---

## backbone · 主干

```yaml
backbone:
  path: ../../weights/Qwen3-0.6B
  attention: causal
```

| 字段 | 默认 | 说明 |
| --- | --- | --- |
| `path` | `null` | 本地权重目录。**必填**，为 `null` 时任何加载命令都会报错 |
| `attention` | 联合为 `bidirectional`，独立布局的解码器为 `causal`，BERT 为 `prefix` | `causal` / `prefix` / `blocks` / `bidirectional`，由框架适配器声明支持范围 |

### 支持的权重

从 `backbone.path` 下的 `config.json` 读取 `model_type` 查找适配器。`backbone.adapter` 可显式指定。通过 `backbone.attention` 设置可见性模式，顶层 `attention` 选择掩码组件。

| 权重的 `model_type` | 系列 | attention 模式 |
| --- | --- | --- |
| `llama` | Llama 3.x 文本模型 | causal、prefix、blocks、bidirectional |
| `qwen2` | Qwen2 | causal、prefix、blocks、bidirectional |
| `qwen3` | Qwen3 | causal、prefix、blocks、bidirectional |
| `qwen3_5`、`qwen3_5_text` | Qwen3.5 文本部分 | causal、prefix、blocks、bidirectional |
| `qwen3_moe` | Qwen3 MoE | causal、prefix、blocks、bidirectional |
| `mistral` | Mistral | causal、prefix、blocks、bidirectional |
| `phi3` | Phi-3 / Phi-4 文本模型 | causal、prefix、blocks、bidirectional |
| `gemma3_text`、`gemma3` | Gemma 3 文本部分 | causal、prefix、blocks、bidirectional |
| `qwen2_moe`、`qwen3_next` | Qwen2 MoE、Qwen3-Next | causal |
| `qwen3_5_moe`、`qwen3_5_moe_text` | Qwen3.5 MoE 文本部分 | causal |
| `roberta`、`xlm-roberta` | RoBERTa、XLM-R 编码器 | prefix、blocks、bidirectional |
| `token_table` | [冻结词嵌入表](networks.md)，仅供 embedding 输入 | causal 占位，跳过编码器 |
| `distilbert` | DistilBERT 编码器 | prefix、blocks、bidirectional |
| `electra` | ELECTRA 编码器 | prefix、blocks、bidirectional |
| `bert` | BERT 编码器 | prefix、blocks、bidirectional |

Qwen3.5 的 LoRA 目标层额外包含 `in_proj_qkv`、`in_proj_z`、`in_proj_a`、`in_proj_b`、`out_proj`。Qwen3 MoE 的路由专家由融合张量实现，LoRA 作用于注意力投影层。BERT 可沿用默认 `question-mean` 做分类和评分，或设 `question_layout: joint` 逐题读出。提示词上限取权重的位置编码上限与 `data.max_prompt_tokens` 的较小值。候选末端读出和基于语言模型输出嵌入的头初始化适用于支持这些功能的解码器。

---

## 模型启用的题型

在 `model.yaml` 顶层用 `types` 选择题型。省略时，逐候选读出启用 `choice`，整题读出启用 `noul`、`choice` 和 `score`。显式列表不能为空，且每种题型只能出现一次。

```yaml
types: [noul, score]
template: independent
labels: standard
```

这个模型只接受布尔判断和有序评分。另一份配方可以复用 `independent` 模板并选择不同的题型。使用 `candidate-last` 时可省略 `types`。

`labels` 默认为 `standard`。代号表需要覆盖配方启用的每种题型，各列表长度决定该题型的选项上限。`noul` 需要两个代号。[核心题型实现](../../components/tasks/categorical.py)

---

## template · 模板

`model.yaml` 的 `template` 接受组件目录中声明的模板公开名。省略时，按布局选用同名模板 `independent` 或 `joint`。

```yaml
template: independent
```

渲染结果就是完整提示词。角色标记、可见分隔符和取分锚点都写在模板里。要使用 tokenizer 提供的角色格式，可以在文件内用 `{% call chat() %}` 包住正文。

通过配方里的 `prompt.score_anchor` 和 `prompt.material_separator` 覆盖内置默认值。取分锚点支持字符串或按 `model_type` 配置的映射，可添加 `default`。`prompt.binary_text` 配置逐候选视图生成的二选一展示文案。[提示词配置和模板变量](components.md#模板)

## readout · 读出

![四种读出位置。独立布局可以平均有效 token、读取整段末尾锚点，或逐选项读取末端；联合布局为每道题读取一个锚点。](../../.github/assets/zh-CN/puzuo-compose.svg)

```yaml
readout: question-mean
```

| 名称 | 取分位置 | 支持共享前缀训练 | 适用 |
| --- | --- | --- | --- |
| `question-last` | 整段提示词的最后一个 token | 是 | 整题打分，需在模板声明 `score_anchor` |
| `question-anchor` | 组内每题的锚点向量 | 否 | 联合布局，每个题目 ID 对应一个由模板声明的 `score_anchor` |
| `question-mean` | 提示词有效 token 的平均表示 | 是 | 整题打分 |
| `question-max` | 对有效词元逐维取最大值 | 否 | 整题打分 |
| `weighted-mean` | 按有效位置递增的权重求均值 | 否 | 整题打分 |
| `attention-pooling` | 用最后一个有效词元查询所有有效位置 | 否 | 整题打分 |
| `candidate-last` | 每个候选末尾的 token | 否 | 逐候选打分 |


逐候选读出的硬性前提（`check` 会逐项校验）：

- 题型只能是 `choice`
- `attention` 必须是 `causal`
- 分词器必须是 fast 版（需要 token 偏移）
- 模板必须给每个候选打锚点
- 评分头必须支持候选打分

---

## head · 评分头

```yaml
head: mlp
# 或
head:
  name: mlp
  options:
    hidden_size: 128
    dropout: 0.1
```

| 名称 | 可配选项与默认值 | 读出要求 | 说明 |
| --- | --- | --- | --- |
| `linear` | `bias: false` | 整题或逐候选 | 逐候选时按位置用独立权重行 |
| `candidate-linear` | `bias: false` | **仅**逐候选 | 所有候选共享一行权重，输出行数固定为 1 |
| `mlp` | `hidden_size: 256`（正整数）、`dropout: 0.0`（`0 ≤ x < 1`） | 仅整题 | Linear → GELU → Dropout → Linear |
| `candidate-mlp` | `hidden_size: 256`、`dropout: 0.0` | `candidate-last` | 用同一个非线性网络给每个候选打分 |
| `candidate-set` | `hidden_size: 256`、`dropout: 0.0` | `candidate-last` | 结合当前候选向量和本题所有有效候选的平均表示打分 |
| `cosine` | 无 | 整题读出 | 计算题目向量与各答案代号向量的余弦相似度，分数缩放系数从 10 开始学习，范围为 1 到 100 |
| `gated-mixture` | `experts: 4`（整数，至少 2） | 整题读出 | 根据题目学习各专家的权重，加权合并专家分数 |
| `ordinal` | 无 | 整题读出，限 `score` 分支或纯等级配方 | 逐级预测已达到当前等级时继续升到下一等级的概率 |

整题头可以搭配 `question-mean`、`question-last` 和联合布局的 `question-anchor`。`ordinal` 要求每题按从低到高的顺序填写等级。K 个等级使用前 K−1 个条件阈值，剩余概率归入本题最高等级。头输出各等级的对数概率，沿用分类损失与温度校准。`gated-mixture` 用最终答案标签共同训练所有专家。

三个以 `candidate-` 命名的头在选项之间共享权重。`candidate-set` 汇总候选时排除填充项。给定同一组候选向量，交换顺序会让对应分数随之交换。若重新排列提示词里的选项，因果主干产生的候选向量本身也可能变化。

输入维度来自主干 `hidden_size`，输出维度由题型代号布局和评分头共同决定。

### 权重初始化

```yaml
head:
  name: linear
  options:
    initialization: token
```

| 值 | 默认 | 说明 |
| --- | --- | --- |
| `random` | 是 | 随机初始化 |
| `token` | — | 从主干输出嵌入取对应答案代号的行来初始化 |

`token` 初始化的前提：评分头必须是 `torch.nn.Linear`（内置只有 `linear` 满足），且**每个答案代号必须能单独分成一个 token**，否则报错。

### 训练时是否更新

设置 `training.trainable: backbone` 可以固定评分头。训练评分头时，`training.head_lr` 控制其学习率。

学习率用不加引号的科学计数法，例如 `head_lr: 1e-4`。Puzuo 也接受等值的小数 `0.0001`。使用 PyYAML 的 `safe_load` 等外部工具时，可写成 `1.0e-4`，避免被读成字符串。

---

## data · 数据

下面的路径以 `recipes/review/model.yaml` 所在目录为基准。

```yaml
data:
  train: ../../data/order/train.jsonl
  validation: ../../data/order/validation.jsonl
  calibration: ../../data/order/calibration.jsonl
  test: ../../data/order/test.jsonl
  seed: null
  shuffle_choice: false
  choice_pair_fraction: 0.0
  evaluation_pair_fraction: 0.0
  choice_strategy: listwise
```

| 字段 | 默认 | 说明 |
| --- | --- | --- |
| `train` | **必填** | 训练 JSONL |
| `validation` | `null` | 验证集。`training.eval_steps` 依赖它 |
| `calibration` | `null` | 温度校准集。配了它，`evaluate` 自动拟合温度，`export` 自动带上 |
| `test` | `null` | 测试集，只用于 `evaluate --split test` |
| `seed` | `null` | 数据侧随机种子。`null` 时取 `training.seed` |
| `shuffle_choice` | `false` | 打乱 choice 选项顺序。需要题型支持 `reorder` |
| `choice_pair_fraction` | `0.0` | 为多大比例的 choice 题额外生成一份「换序视图」，用于一致性损失。`0`–`1` |
| `evaluation_pair_fraction` | `0.0` | 评测集里生成换序视图的比例，用于统计选项顺序敏感度 |
| `choice_strategy` | `listwise` | `listwise` 整题打分 / `pointwise` 拆成逐候选是否题 / `both` 两者都留 |
| `max_prompt_tokens` | `8192` | 完整提示词的 token 上限 |

约束：

- 四个分片**不能指向同一文件，也不能内容完全相同**（按文件标识 + SHA-256 双重检查）
- `choice_strategy` 非 `listwise` 时，需要启用支持逐候选展开的题型。框架在内部编码候选的真假，`types: [choice]` 可用于训练、评估和部署
- `pointwise` 会丢弃原始 choice 题，因此与 `shuffle_choice`、换序视图冲突；用 `both` 可保留原题
- 分数类字段必须是 `0`–`1` 的有限数

### 换序视图与一致性损失

`choice_pair_fraction > 0` 时，准备阶段会为符合条件的 choice 题额外渲染一份选项顺序不同的提示词，并记录原顺序到新顺序的映射。训练时 `choice_consistency_weight > 0` 就会惩罚两份视图的分布差异；评测时输出 `choice_order.flip_rate`（换序后冠军选项改变的比例）和 `mean_js`（平均 JS 散度）。

---

## training · 训练

同一主干上比较微调方法时，每次只改一项。例如，下面的配置保持 Head 固定，以 PiSSA 初始化，并用 LoRA+ 训练主干适配器。若需同时更新 Head，将 `trainable` 设为 `all`。rsLoRA 可与上述任一方法组合。DoRA 和 PiSSA、DoRA 和 LoRA+ 的组合会在配方检查时提示冲突。这四个可选字段仅适用于更新主干 LoRA 的配方。

```yaml
training:
  trainable: backbone
  backbone_tuning: lora
  lora_init: pissa_niter_4
  lora_lr: 5e-5
  lora_plus_lr_ratio: 8
```

全参训练使用 FP32 权重、梯度和 AdamW 的两份动量，每个待更新参数约占 16 字节。通过 `torchrun` 启动多卡全参训练时，默认使用 PyTorch FSDP2，由各卡分担这些张量。LoRA 和只训评分头默认使用 DDP。可显式设置 `training.parallelism: ddp` 让各卡保留完整副本。单卡使用普通训练。加载全参权重前，框架会比较常驻状态的显存下限与各卡最小可用显存。激活、分片聚合和优化器临时张量还需要额外空间。FSDP 先在 CPU 加载主干，每个训练进程也需要足够的主机内存。

FSDP 按主干声明的 Transformer 层边界分组。对按样本选择的重排视图和打包的混合循环层，框架在整个模型的前向阶段聚合参数，这些组合可能需要更多临时显存。续训使用原进程数，以恢复组批顺序和每个进程的随机状态。

PiSSA 通过 PEFT 的公开接口初始化和读写适配器。每个训练版本保存一份初始 A/B 因子和缩放系数。续训、评测和导出时，Puzuo 校验 SHA-256，用这些因子重建主干残差。支持的 PEFT 范围为 `>=0.21.0,<0.23`，CI 分别覆盖支持范围两端的版本。

`trainable: head` 以 `backbone.path` 的主干为起点。要使用已经训练过的主干，把这个路径指向上一版的 `export/`。首次训练在共享缓存中写入按题索引的 FP32 读出向量，此后换 Head、学习率或轮数可以直接读取。主干权重、输入数据、分词器、模板、读出实现、注意力后端、设备类型或执行精度变化会重新提取。缓存清理后可用准备好的分片和原主干重建。缓存中的分片被清理后，可以用原始 JSONL 重建。

`optimize_for` 仅影响训练。框架会按组件能力选择共享前缀，并在支持的 CUDA 设备上启用 BF16。在兼容显卡和匹配的 flash-attn 环境下，Llama、Qwen2 和稠密 Qwen3 可以在支持的因果或双向注意力配置中跳过填充。使用绝对位置编码的 BERT 在双向模式下也可走这条路径。每个联合块保留自己的位置编号和注意力边界。其他组合走常规后端，实际后端可在训练汇总中查看。

`memory` 使用激活重算，`balanced` 和 `speed` 根据可用显存、模型宽度与批次长度选择重算，后者给激活留出更多显存。显式的后端、BF16、共享前缀和重算设置优先。使用预设并启用 BF16 时，按层分片的 FSDP 会以 BF16 聚合 Transformer 层的计算参数，梯度归约、优化器状态和评分头保留原精度。比较档位请同时看训练耗时、峰值显存与留出集指标。

CUDA 上训练主干时，选了预设且省略 `batch_size`，框架会根据可用显存、模型和输入长度估算微批上限。短输入可以多装几条，长输入用更小的微批。显式配置的 `max_batch_tokens` 仍是上限。多卡自动组批会拆分不能均分的批次以保留全部样本，当前上限无法均分时沿用配方原来的组批规则。如果也省略了 `gradient_accumulation`，框架会调整累积次数，让每次更新处理的样本量接近默认值，实际更新步数可能变化。续训沿用保存的组批设置。需要自己控制微批上限时，显式填写 `batch_size`。


全部默认值：

| 字段 | 默认 | 说明 |
| --- | --- | --- |
| `seed` | `42` | 全局随机种子 |
| `epochs` | `2` | 训练轮数 |
| `max_steps` | `null` | 优化器总步数上限。`null` 表示按 epochs 走完 |
| `batch_size` | `1` | 每步样本数 |
| `gradient_accumulation` | `8` | 梯度累积步数 |
| `lora_plus_lr_ratio` | 省略 | LoRA+ 的 B/A 学习率比，须为有限正数。A 使用 `lora_lr`，Head 使用 `head_lr` |
| `lora_variant` | `standard` | `dora` 同时训练幅值和方向，使用默认初始化和统一的 adapter 学习率 |
| `lora_init` | `default` | `pissa` 使用精确 SVD，`pissa_niter_4` 使用 4 次迭代的近似分解，迭代数可以是任意正整数 |
| `lora_scaling` | `standard` | 默认按 alpha/r 缩放，`rslora` 使用 alpha/√r |
| `lora_rank` | `16` | LoRA 秩 |
| `lora_alpha` | `32` | LoRA 缩放 |
| `lora_dropout` | `0.0` | LoRA dropout |
| `lora_lr` | `5e-5` | LoRA 学习率 |
| `head_lr` | `1e-4` | 评分头学习率 |
| `trainable` | `all` | 更新主干和 Head，或选 `backbone`、`head` 只更新其中一部分 |
| `backbone_tuning` | `lora` | 建议在顶层 `tuner` 选择微调策略和参数，见[微调指南](assembly.md) |
| `parallelism` | `auto` | 多卡全参优先用 `fsdp`，其他多卡训练默认 `ddp`。可在 `distributed.strategy` 显式选择 `ddp`、`fsdp` 或 `deepspeed`。FSDP2 支持全参和兼容的 LoRA，需要至少两个 GPU 进程 |
| `backbone_lr` | `1e-5` | 全参训练主干的学习率 |
| `optimize_for` | 省略 | `memory`、`balanced`、`speed`、`stable` 或 `quality` |
| `strategy` | 省略 | `auto` 开启[自动规划](training-export.md#如何选择训练配置)。多卡并行使用 `distributed.strategy` |
| `objective` | 沿用 `optimize_for`，否则 `balanced` | 需要 `strategy: auto`。与 `optimize_for` 同时设置时必须一致 |
| `memory_utilization` | 自动规划时 `0.90` | 估算预算，范围 0.01 到 1，实际峰值可超出预算 |
| `plan_trials`、`plan_steps` | 不试跑，每次试跑 3 步 | 自动规划下可指定 1 到 6 次试跑，限新建单设备训练 |
| `parameter_groups`、`multi_task` | 无分组，`static` | [分层学习率、任务梯度和诊断](training-export.md#分组件优化和诊断) |
| `gradient_checkpointing` | `true` | 梯度检查点，省显存 |
| `attention_backend` | `sdpa` | Transformers attention 实现 |
| `task_weights` | 省略 | 按原始题型设置训练损失的正数倍率。没写的题型用 `1` |
| `ordinal_loss_weight` | `0.0` | 有序题型（score）的额外惩罚权重 |
| `choice_consistency_weight` | `0.0` | 换序一致性损失权重 |
| `shared_prefix_training` | `false` | 共享材料前缀训练，准备训练集时自动保留材料分组 ID |
| `shared_prefix_max_tokens` | `4096` | 单条打包序列的目标 token 上限 |
| `keep_all_examples` | `false` | 保留全部样本 |
| `bf16_autocast` | `false` | BF16 自动混合精度 |
| `fused_adamw` | `false` | 融合 AdamW |
| `weight_decay` | `0.01` | 权重衰减 |
| `max_grad_norm` | `1.0` | 梯度裁剪 |
| `logging_steps` | `1` | 每隔多少优化器步写入文本和 JSONL 训练记录，每个版本的首步和末步也会记录 |
| `best_model` | 关闭 | 配置 `metric`、`mode` 和题型 `weights`。需要验证集，见[选优示例](workbench.md) |
| `early_stopping` | 关闭 | `patience` 指等待的验证次数，`min_delta` 默认 0。启用后自动选优 |
| `save_total_limit` | `1` | 保留可续训检查点的数量。`0` 只保存最终权重 |
| `save_steps` | `500` | 每 N 个优化器步保存。`null` 关闭周期保存，仍保存最终与选优检查点 |
| `export_on_finish` | `false` | 训练结束后自动合并最终检查点，写入 `vN/export/` |
| `eval_steps` | `null` | 每 N 步验证一次，需要 `data.validation` |
| `eval_batch_size` | `1` | 验证批大小 |

三个可选字段（不写就不启用）：

| 字段 | 说明 |
| --- | --- |
| `max_batch_tokens` | 按 token 总数动态组批的上限 |
| `cosine_warmup_ratio` | 余弦调度的 warmup 比例，写了才启用调度器 |
| `cosine_schedule_steps` | 余弦调度总步数，必须 ≥ 本次运行的步数上限 |

混合题型时，可设置 `training.task_weights: {score: 2.0}` 提高评分题的损失权重。pointwise 展开的选择题仍按 `choice` 计权；有序和一致性损失跟随对应题型。整个优化器步的总损失仍除以训练视图数。评测指标使用原始题目和原有口径。

### 参数校验规则

- 正整数字段：`epochs`、`batch_size`、`gradient_accumulation`、`lora_rank`、`shared_prefix_max_tokens`、`max_batch_tokens`、`logging_steps`、`eval_batch_size`
- 可为 `null` 的正整数：`max_steps`、`save_steps`、`eval_steps`
- 非负有限数：`ordinal_loss_weight`、`choice_consistency_weight`
- 布尔：`shared_prefix_training`、`gradient_checkpointing`、`keep_all_examples`、`bf16_autocast`、`fused_adamw`

### 组合约束

| 约束 | 触发条件 |
| --- | --- |
| `eval_steps` 需要 `data.validation` | 设了正整数 `eval_steps` 但没配验证集 |
| `choice_consistency_weight` 需要 `choice_pair_fraction > 0` | 开了一致性损失但没生成换序视图 |
| `shared_prefix_training` 需要读出支持 packed | 独立布局可用 `question-mean` 或 `question-last` |
| 非 causal 或共享前缀时 `attention_backend` 只能是 `sdpa` | 例外：Qwen2 + `blocks` 可用 `flash_attention_2` |
| `ordinal_loss_weight` 需要启用有序题型 | 只有 `score` 是有序的 |

`flash_attention_2` 是实验性的，需要 CUDA 和与当前 PyTorch/CUDA 匹配的 `flash-attn`。CPU 上用默认 `sdpa`。

将 `training.batch_size` 设为至少 2，让同一微批次能容纳共享前缀的多道题。梯度累积按微批次分别前向计算。均值读出将共享前缀与每道题的后缀分别求和，再按该题的完整有效长度取平均。组批时先估算同一材料可复用的前缀长度，将材料内长度接近的题组成一条序列，再把预计打包宽度接近的序列放入同一批。余下题目按长度组批，最终用实际 token 判断每批是否打包。SDPA 路径要求有效 token 数和填充后的 token 数都减少，且打包后的稠密注意力矩阵总面积不增加。

如果主干或 LoRA 启用了 dropout，共用前缀的题目也会共用这些 token 的 dropout 采样。对比打包和逐题训练的梯度时，请关闭 dropout。

---

## attention 模式

| 模式 | 材料部分 | 问题部分 | 支持主干 |
| --- | --- | --- | --- |
| `causal` | 从左到右 | 从左到右 | 全部解码器 |
| `prefix` | **双向** | 从左到右 | 全部解码器与编码器 |
| `blocks` | **双向** | **双向**（单题内） | 全部解码器与编码器 |
| `bidirectional` | 双向 | 同一块内的所有题目互相可见 | 所有内置文本主干（SDPA） |

`prefix` 和 `blocks` 在 `prompt.material_separator` 文本之后划分注意力。Mistral、Phi-3/4 和 Gemma 3 保留 checkpoint 的因果滑动窗口（如有）。存在滑动窗口时，`causal` 使用独立序列并保留 SDPA 默认后端，`prefix` 和 `blocks` 使用框架显式掩码并支持共享前缀。

Qwen3.5 的 `causal` 直接使用 Transformers 的原生前向。`prefix` 和 `blocks` 的双向可见性由全注意力层实现，Gated DeltaNet 层按因果顺序执行卷积和递推。使用这两种模式时，可以开启 `training.shared_prefix_training` 并选用支持共享材料的读出，例如 `question-last`。每道题从材料结束时各自独立的卷积状态和递推状态开始。两种模式都使用 SDPA。

---

## 答案代号

三种题型默认都从 `A`、`B`、`C` 依次标记选项。混合题型默认复用相同字母对应的评分头输出行。

内置 `labels/standard.json`：

| 题型 | 代号 | 数量 |
| --- | --- | --- |
| `choice` | `A`–`Z`、`AA`–`JT`（跳过易混淆组合） | 200+ |
| `noul` | `A`、`B` | 2 |
| `score` | `A`–`J` | 10 |

`choice` 返回业务选项 ID 和各选项概率。`noul` 的 `A` 对应 `false`、`B` 对应 `true`，返回 `B` 的概率。`score` 返回按等级下标索引的各档概率，以及用 `0、1、2…` 加权得到的分数。选项文案来自请求的 `criteria`，每道 `noul` 都必须提供 `false` 和 `true` 两种描述。

```yaml
types: [choice]
template: independent
labels: my-labels
```

答案代号表由 `labels` 选择。标签文件在顶层声明公开名，`labels` 字段按题型列出答案代号。

```json
{"name": "my-labels", "labels": {"choice": ["甲", "乙", "丙"]}}
```

规则：

- 代号必须互不相同、非空
- 每类代号的数量决定该题型可用的最大选项数
- 混合题型时，为每个启用的题型各给一份列表
- 用 `token` 初始化时，每个代号必须能单独分成一个 token
- 训练和导出会保存已解析的答案代号，以及标签表的公开名和 SHA-256

---

## 相关文档

- 每个命令的完整参数 → [命令说明书](commands.md)
- 组件接口怎么写 → [组件与扩展](components.md)
- 配置如何被指纹化进产物 → [产物与部署](artifacts.md)
- 训练 JSONL 记录的 Schema → [puzuo/schemas/training.schema.json](../../puzuo/schemas/training.schema.json)
