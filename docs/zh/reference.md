# 配置参考

[README](../../README.zh-CN.md) · [上手指南](guide.md) · [命令说明书](commands.md) · [组件与扩展](components.md) · [产物与部署](artifacts.md)

`model.yaml` 的每个字段、每个默认值、每种组件的可配选项。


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

配方支持下表中的字段，遇到未知键会报错。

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
| `data` | **是** | — | 至少要有 `data.train` |
| `training` | 否 | 见下表 | 训练参数 |
| `output` | 否 | `recipes/` 下的配方写到 `outputs/<name>` | 训练产物目录。[路径规则](artifacts.md) |
| `deployment.choice_strategy` | 否 | 随训练策略 | 评估和部署使用 `listwise` 或 `pointwise` |
| `components` | 否 | 从配方所在目录向上查找最近的 `components/`，然后使用内置组件 | 组件公开名的解析位置 |

YAML 里**重复键会报错**（包括展开 merge 之前的显式键）。

下面是 `recipes/order-review/model.yaml` 中的一份自定义配方，数据和组件目录由项目提供。想直接用仓库数据跑通流程，可以从[快速开始](../../README.zh-CN.md#快速开始)入手。

```yaml
name: order-review
components: ../../components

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
  lora_lr: 5.0e-5
  head_lr: 1.0e-4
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

默认模板为 `joint`，读出为 `question-anchor`，评分头仍为 `linear`。自定义模板可以使用 `material_text` 和 `questions`，每题提供 `id`、`type`、`instructions`、`options`、`options_text`。在模板头声明 `score_anchor`，并在每道题的取分位置调用一次 `q.set_score_anchor()`。它写入声明的标记，并为该题目 ID 记录 token 位置。选择的标记须能被当前分词器编码为单个 token，并能解码回原文。内置模板在[模板头](#template--模板)按主干声明取分锚点。无需材料分隔符。

```jinja
{# puzuo
name: my-joint
score_anchor: "<|fim_suffix|>"
-#}
{{ material_text }}
{% for q in questions %}
{{ q.instructions }}
{{ q.options_text }}
{{ q.set_score_anchor() }}
{% endfor %}
```

超出 `data.max_prompt_tokens` 时按题目顺序递归对半拆组，每块保留完整材料和所有候选；不同块中的题目互不可见。单题加材料仍超限时报错。联合布局支持 listwise 选择和选项打乱。共享前缀训练、pointwise 展开和成对选择题增强使用独立布局。

## 组件引用写法

模型 YAML 通过公开名称选择 `template`、`readout`、`head` 和 `labels`。四类组件都可以放在 `components` 指定的目录中。评分头和读出也可以由已安装的 Python 包注册。目录中的声明优先于同名的已安装扩展。

模板和标签表使用公开名。Python 组件接受名字或含 `name` 和 `options` 的映射。

项目组件目录默认按项目声明、内置组件、已安装的 Python 扩展依次解析。需要跳过内置组件时设置 `components: {path: ./components, mode: standalone}`。`components list/check --dir ./components --mode standalone` 使用相同规则。

训练视图由 `data.choice_strategy` 选择。验证、评估、校准和导出推理共用 `deployment.choice_strategy`。训练使用 `pointwise` 时默认继承该值，使用 `listwise` 或 `both` 时默认部署为 `listwise`。可显式设为 `deployment: {choice_strategy: pointwise}`。指标和逐题预测按原始问题 ID 汇总，每道选择题计一次。

```yaml
template: independent
head:
  name: mlp
  options:
    hidden_size: 128
```

一份模型配方共享一套模板、readout、head 和 attention。需要分别对 choice 逐候选取分、对 score 整题取分时，使用两份配方。两份配方可以指向同一份主干权重。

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

用 `puzuo components list` 查看已安装版本支持的题型、权重的 `model_type` 和对应的 attention 模式。铺作从权重目录的 `config.json` 读取 `model_type`。每个已适配系列的 LoRA 目标层与 attention 实现由框架维护。配方只接受 `backbone.path` 和 `backbone.attention`。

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

`labels` 默认为 `standard`。代号表需要覆盖配方启用的每种题型，各列表长度决定该题型的选项上限。`noul` 需要两个代号。[核心题型实现](../../puzuo/core/tasks.py)

---

## template · 模板

`model.yaml` 的 `template` 接受组件目录中声明的模板公开名。省略时，按布局选用同名模板 `independent` 或 `joint`。

```yaml
template: independent
```

渲染结果就是完整提示词。角色标记、可见分隔符和取分锚点都写在模板里。要使用 tokenizer 提供的角色格式，可以在文件内用 `{% call chat() %}` 包住正文。

在文件顶部的 `{# puzuo ... -#}` 注释里声明标记。声明 `material_separator` 后，分隔符必须在渲染结果中恰好出现一次，且与 `score_anchor` 不同。`prefix` 和 `blocks` 在分隔符之后划分 attention。使用 `question-last` 时，在正文末尾放置 `{{ question.set_score_anchor() }}`，渲染后标记必须是唯一的末尾 token。联合模板在每道题的取分位置调用同一个方法。内置 `independent` 使用 `<material_end>` 作为分隔符。

[模板写法](components.md#模板)

`score_anchor` 可以是一个字符串，也可以按权重的 `model_type` 分别指定，并用 `default` 设置默认值。Llama 的内置模板和 Qwen 的内置联合模板需要分词器提供对话模板。BERT、Mistral、Phi-3/4 和 Gemma 3 的内置模板使用纯文本，分别以 `[SEP]`、`</s>`、`<|endoftext|>` 和 `<eos>` 为取分锚点。Llama 使用 `<|reserved_special_token_0|>`，Qwen 使用 `<|fim_suffix|>`。Llama 的独立题可以使用 `training.shared_prefix_training: true`，支持 SDPA 下的 `causal`、`prefix` 和 `blocks`，读出可选 `question-last` 或 `question-mean`。

---

## readout · 读出

```yaml
readout: question-mean
```

| 名称 | 取分位置 | 支持共享前缀训练 | 适用 |
| --- | --- | --- | --- |
| `question-last` | 整段提示词的最后一个 token | 是 | 整题打分，需在模板声明 `score_anchor` |
| `question-anchor` | 组内每题的锚点向量 | 否 | 联合布局，每个题目 ID 对应一个由模板声明的 `score_anchor` |
| `question-mean` | 提示词有效 token 的平均表示 | 是 | 整题打分 |
| `candidate-last` | 每个候选末尾的 token | 否 | 逐候选打分 |

内置读出**不接受选项**。自定义读出若实现 `configure(options)`，就可以通过 `readout.options` 传参。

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
| `ordinal` | 无 | 整题读出，`types: [score]` | 逐级预测已达到当前等级时继续升到下一等级的概率 |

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

---

## data · 数据

下面的路径以 `recipes/order-review/model.yaml` 所在目录为基准。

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
  lora_lr: 5.0e-5
  lora_plus_lr_ratio: 8
```

全参训练使用 FP32 权重、梯度和 AdamW 的两份动量，每个待更新参数约占 16 字节。通过 `torchrun` 启动多卡全参训练时，默认使用 PyTorch FSDP2，由各卡分担这些张量。LoRA 和只训评分头使用 DDP。可显式设置 `training.parallelism: ddp` 让各卡保留完整副本。单卡使用普通训练。加载全参权重前，框架会比较常驻状态的显存下限与各卡最小可用显存。激活、分片聚合和优化器临时张量还需要额外空间。FSDP 先在 CPU 加载主干，每个训练进程也需要足够的主机内存。

FSDP 按主干声明的 Transformer 层边界分组。对按样本选择的重排视图和打包的混合循环层，框架在整个决策模型的前向阶段聚合参数，这些组合可能需要更多临时显存。续训使用原进程数，以恢复组批顺序和每个进程的随机状态。

PiSSA 通过 PEFT 的公开接口初始化和读写适配器。每个训练版本保存一份初始 A/B 因子和缩放系数。续训、评测和导出时，Puzuo 校验 SHA-256，用这些因子重建主干残差。支持的 PEFT 范围为 `>=0.20.0,<0.23`，CI 分别覆盖支持范围两端的版本。

`trainable: head` 以 `backbone.path` 的主干为起点。要使用已经训练过的主干，把这个路径指向上一版的 `export/`。首次训练在共享缓存中写入按题索引的 FP32 读出向量，此后换 Head、学习率或轮数可以直接读取。主干权重、输入数据、分词器、模板、读出实现、注意力后端、设备类型或执行精度变化会重新提取。缓存清理后可从 run 的 prepared 分片和原主干重建。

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
| `backbone_tuning` | `lora` | 主干使用 LoRA 或 `full` 全参训练。只训 Head 时请省略 |
| `parallelism` | `auto` | 多卡全参默认用 `fsdp`，其他多卡训练用 `ddp`。显式选择 `fsdp` 需要全参训练且至少两个 GPU 进程 |
| `backbone_lr` | `1e-5` | 全参训练主干的学习率 |
| `optimize_for` | 省略 | 可选 `memory`、`balanced`、`speed` |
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
| `save_total_limit` | `1` | 保留可续训检查点的数量。`0` 只保存最终权重 |
| `save_steps` | `500` | 每 N 个优化器步保存。`null` 只在训练结束时保存 |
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

`prefix` 和 `blocks` 在模板声明的 `material_separator` 文本之后划分注意力。Mistral、Phi-3/4 和 Gemma 3 保留 checkpoint 的因果滑动窗口（如有）。存在滑动窗口时，`causal` 使用独立序列并保留 SDPA 默认后端，`prefix` 和 `blocks` 使用框架显式掩码并支持共享前缀。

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

`choice` 返回业务选项 ID 和各选项概率。`noul` 的 `A` 对应 `false`、`B` 对应 `true`，返回 `B` 的概率。`score` 返回按等级下标索引的各档概率，以及用 `0、1、2…` 加权得到的分数。各选项文案来自样本的 `criteria`。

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
