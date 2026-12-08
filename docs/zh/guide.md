# 上手指南

[README](../../README.zh-CN.md) · [配置参考](reference.md) · [命令说明书](commands.md) · [组件与扩展](components.md) · [产物与部署](artifacts.md)

从零到跑通一个决策模型。全程可以在 CPU 上完成，只需要一份小权重。

---

## 目录

- [一、前置条件](#一前置条件)
- [二、安装](#二安装)
- [三、准备主干权重](#三准备主干权重)
- [四、示例配方](#四示例配方)
- [五、准备数据](#五准备数据)
- [六、跑通全链路](#六跑通全链路)
- [七、常见报错](#七常见报错)

---

## 一、前置条件

| 项目 | 要求 |
| --- | --- |
| Python | 最低 3.10，推荐 3.12 |
| 操作系统 | 使用有兼容 PyTorch 构建的系统。多卡 CUDA 示例使用 Linux。 |
| GPU | 可选。小模型（0.6B 级别）CPU 可跑通全流程 |
| 主干权重 | 一份**本地**的未量化文本模型目录，铺作不联网下载 |
| 磁盘 | 权重体积 + 合并导出副本 + 数据缓存，预留权重的 3 倍空间 |

---

## 二、安装

克隆仓库后，按设备选择安装方式。后续教程命令都在仓库根目录执行。每个 Python 环境只需安装一次。

```bash
git clone https://github.com/SolDawn/Puzuo.git
cd Puzuo
```

默认安装包含检查、训练、评测、导出和推理所需的依赖。开发 Puzuo 时使用 `pip install -e '.[dev]'`，它会一并安装构建、覆盖率、类型检查和 lint 工具。

### GPU 环境

```bash
pip install -e .
```

请选择适合设备的 PyTorch 构建版本。安装包声明支持的依赖范围。CI 同时验证 Transformers 5.12.1 的固定环境，以及由安装器选出的范围内最新版。当前内置主干都支持这套固定环境。Puzuo 按实际选中的权重和主干检查运行环境，当前依赖加载不了该主干时会给出提示。[CI 固定环境](../../.github/ci-constraints.txt) · [支持的依赖范围](../../pyproject.toml)

### 纯 CPU 环境

先装 CPU 版 torch，再装其余依赖，避免拉到 CUDA 轮子：

```bash
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
pip install -e .
```

纯 CPU 环境会自动使用 CPU。有 GPU 时也可以通过 `--device cpu` 指定在 CPU 上运行。

### 验证安装

```bash
puzuo --help
puzuo components list
```

帮助页列出可用命令。组件清单同时列出框架支持项和可选组件，查看清单无需加载权重。

---

## 三、准备主干权重

在仓库根目录下载 [Qwen3-0.6B 官方权重](https://huggingface.co/Qwen/Qwen3-0.6B)。示例配方已经指向下载目录。

```bash
hf download Qwen/Qwen3-0.6B --local-dir weights/Qwen3-0.6B
```

### 支持哪些模型

铺作支持 Qwen2/Qwen2.5、稠密 Qwen3、Qwen3.5、Qwen3 MoE、Llama 3.x、Mistral、Phi-3/Phi-4、Gemma 3 和 BERT。运行 `puzuo components list --kind backbones` 查看当前安装识别的 `model_type`。[权重参考](reference.md#支持的权重)列出了支持的注意力模式及部分架构的 LoRA 使用条件。

要用同一份数据试 BERT，把 `backbone.path` 指向本地 BERT 权重目录并省略 `backbone.attention`。独立题默认用 `prefix` 和 `question-mean`。要使用联合布局，设置 `question_layout: joint`，内置模板会用 `[SEP]` 标出每题的取分位置，布局会自动选择 `question-anchor`。

### 权重必须满足的条件

- 使用未量化的 checkpoint 和随附的分词器文件。铺作从 `backbone.path` 指向的本地目录加载权重。
- 权重的 `config.json` 必须声明受支持的 `model_type` 和文本配置。Gemma 3 和 Qwen3.5 的复合权重会加载其中的文本解码器。
- 调用 `chat()` 的模板使用分词器的对话模板。BERT、Mistral、Phi-3/Phi-4 和 Gemma 3 的内置布局使用纯文本。
- 要用 `candidate-last`，需选择因果解码器、fast 分词器以及标出了候选末端的模板。其他读出请对照[模板与读出要求](reference.md#readout--读出)。

独立题使用 SDPA 和支持打包的 `question-mean` 或 `question-last` 时，`prefix` 和 `blocks` 可共享材料。对于带滑动窗口的主干，`causal` 模式按独立序列处理，以保留权重的窗口设定。[注意力模式](reference.md#attention-模式)

---

## 四、示例配方

[recipes/example/model.yaml](../../recipes/example/model.yaml) 已经指向下载目录和仓库自带的数据。它使用独立题模板、`question-mean` 读出和 `linear` 评分头。

```yaml
name: review
backbone:
  path: ../../weights/Qwen3-0.6B
data:
  train: ../../data/example/train.jsonl
  validation: ../../data/example/validation.jsonl
training:
  epochs: 1
```

跟着教程直接使用这份配方即可。创建自己的模型时，可以复制到 `recipes/<名称>/model.yaml`，再设置名称、权重和数据路径。要切换评分头，可写 `head: mlp`。其他可用名称通过 `puzuo components list` 查看。

配方省略 `types` 时，逐候选读出自动选用 `choice`。独立布局的三种内置读出共用独立题模板，仅 `question-last` 在末尾插入取分锚点，请用目标分词器执行 `check`。

### 路径规则

- `model.yaml` 里的相对路径，以 **`model.yaml` 所在目录**为基准
- Jinja 模板正文写在一个文件中。Python 组件包可以用相对导入引用辅助模块，用 `__file__` 定位同包资源。
- 命令行 `--dir`、`--output` 这类相对路径，以**当前工作目录**为基准

### 产物目录默认在哪

`recipes/` 下的配方默认写到项目根目录的 `outputs/<name>/`。示例写入 `outputs/review/`，首次训练会创建 `outputs/review/v1/`。传配方目录和传该目录的 `model.yaml` 会得到同一位置。[产物路径规则](artifacts.md)

---

## 五、准备数据

把项目的 JSONL 放在根目录的 `data/<名称>/` 下，多份配方就能共用同一份数据。在 YAML 的 `data:` 段里，以配方所在目录为基准填写各分片路径。例如，`recipes/order-review/model.yaml` 可以把 `data.train` 设为 `../../data/order/train.jsonl`。

只调学习率后再次运行 `puzuo train`，训练会自动复用缓存里已分词的数据。若只改了验证集，训练集的分片仍可复用。[分片复用规则](artifacts.md#版本分片与共享缓存)

<div align="center">
<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="../../.github/assets/zh-CN/puzuo-data.svg#still">
  <img src="../../.github/assets/zh-CN/puzuo-data.svg" alt="一份 JSONL 数据被使用不同评分头的多个模型引用" width="100%">
</picture>
</div>

### 一行 JSONL 的结构

```json
{
  "state": "材料正文",
  "questions": {
    "题目ID": {"type": "题型", "instructions": "问题", "criteria": "选项定义"}
  },
  "targets": {"题目ID": "标注"},
  "stage": "可选的阶段标记"
}
```

| 字段 | 必填 | 说明 |
| --- | --- | --- |
| `state` | 是 | 材料。可以是字符串、对象、数组或 `null`。非字符串会被序列化成 JSON 文本再进提示词 |
| `questions` | 是 | 题目 ID → 题目对象，至少一题 |
| `targets` | 是 | 键集合必须与 `questions` **完全一致** |
| `stage` | 否 | 字符串。评测时会按 stage 分组出指标 |

题目对象只允许 `type`、`instructions`、`criteria` 三个键，多余字段报错。JSON 里重复键也报错。空行会被跳过。

### 三种题型

**`noul` · 是否题**（固定两个选项）

```json
{"state":"清单要求安装止水节。",
 "questions":{"q":{"type":"noul","instructions":"是否套用止水节安装？",
                   "criteria":{"false":"不套用","true":"套用"}}},
 "targets":{"q":true}}
```

`criteria` 必须同时给 `false` 和 `true` 两项。标注是布尔值。输出是 true 的概率。

**`choice` · 选择题**（选项上限由答案代号表决定，内置 `standard` 支持 255 项）

```json
{"state":"客户要求取消尚未发货的订单。",
 "questions":{"action":{"type":"choice","instructions":"应如何处理订单？",
                        "criteria":{"dispatch":"安排发货","cancel":"取消订单"}}},
 "targets":{"action":"cancel"}}
```

`criteria` 是「选项 ID → 选项文案」的映射。标注可以是一个选项 ID，也可以是由多个可接受答案组成的数组。模型输出一个选中的答案和各选项的概率。

**`score` · 等级评分题**（有序，内置 `standard` 最多支持 10 级）

```json
{"state":"提交截止时间还剩 30 分钟。",
 "questions":{"urgency":{"type":"score","instructions":"这项申请有多紧急？",
                         "criteria":["低","中","高"]}},
 "targets":{"urgency":2}}
```

`criteria` 是**从低到高**的等级文案数组。标注是等级下标（整数，从 0 开始）。输出是等级期望值（浮点）加各等级概率。

### 混合题型

当模型配方声明 `types: [noul, choice, score]` 时，同一份材料可以包含三种题型。

```json
{"state":"Two attached documents list different reference numbers.",
 "questions":{
   "needs_review":{"type":"noul","instructions":"Does this request need manual review?",
                   "criteria":{"false":"No review needed","true":"Manual review needed"}},
   "next_action":{"type":"choice","instructions":"What is the next action?",
                  "criteria":{"process":"Process","return":"Return","review":"Send for review"}},
   "priority":{"type":"score","instructions":"How urgent is this request?",
               "criteria":["Low","Medium","High"]}},
 "targets":{"needs_review":true,"next_action":"review","priority":2}}
```

仓库自带的 [data/example/](../../data/example/) 就是这种结构，可以直接拿来跑。

### 数据分片

| 分片 | 用途 |
| --- | --- |
| `train` | 必填。训练 |
| `validation` | 训练中验证（`eval_steps`）与默认评测集 |
| `calibration` | 拟合温度。配了它，`evaluate` 会自动校准，`export` 会自动带上温度 |
| `test` | 只用于 `evaluate --split test` |

**不同分片不能指向同一个文件，也不能内容完全相同**——铺作按文件标识和 SHA-256 双重检查，命中就报 `data.duplicate_split`。

### 先体检再训练

```bash
puzuo inspect recipes/review
```

不加载权重，直接统计原始 JSONL：各题型数量、标注分布、选项数分布、材料长度分位数、重复记录、重复题目、**标注冲突**（同一材料同一题却给了不同答案），以及分片之间的材料/题目重合。

---

## 六、跑通全链路

下面使用仓库自带的 `recipes/example/model.yaml`，所有命令都从仓库根目录执行。

### 第 1 步 · 检查

首次使用时可以先预览实际提示词和取分位置。确认配方后，后续训练可从第 2 步开始。

```bash
puzuo check recipes/example/model.yaml
```

不训练、不加载完整权重。它做四件事：

1. 解析 `model.yaml`，定位每个组件的实际文件
2. 比对组件之间的能力声明，找出搭不上的组合
3. 选用 LoRA 时在 meta 设备验证注入，在 CPU 用模拟隐藏状态检查读出与评分头的输出形状
4. 渲染所有分片并展示训练集前三条记录的提示词和取分位置。

输出大致长这样：

```
review  /path/to/Puzuo/recipes/example/model.yaml
output             /path/to/Puzuo/outputs/review
components         /path/to/Puzuo/recipes/example/components
backbone  /path/to/Puzuo/weights/Qwen3-0.6B  (qwen3)
attention causal
tasks     noul, choice, score
...
readouts/question-mean        bundled (default)
heads/linear                   bundled (default)
...
Sample 1, question needs_review (60 tokens)
Material:
...
mean_range           [0, 60]
options              {"false": "No review needed", "true": "Manual review needed"}
```

组合有冲突时退出码为 `2`，并打印建议改法：

```
[head.candidate_scores] the selected head cannot score candidate features
  Uses a shared linear weight row to score each candidate.
    head: candidate-linear
  Pools the full prompt and uses a linear head.
    readout: question-mean
    head: linear
```

预览验证集第 1 行的渲染结果：

```bash
puzuo check recipes/example/model.yaml --split validation --line 1
```

### 第 2 步 · 训练

```bash
puzuo train recipes/example/model.yaml
```

训练会自动准备数据，并在成功后打印本次版本目录的绝对路径。下面的命令以首次训练的 `outputs/review/v1` 为例。再次训练时，请使用终端打印的新版本路径。[命令说明](commands.md)

### 第 3 步 · 评测

```bash
puzuo evaluate outputs/review/v1 --output outputs/review/v1/reports/validation.json
```

默认评测已保存的验证集，报告可在 `runs show` 中查看。需要逐题结果时，在同一次调用追加 `--predictions outputs/review/v1/reports/predictions.jsonl`。如果训练时只配了训练集，可以用 `--data holdout.jsonl` 指定独立的带标注评测数据。只需要部署时可以直接导出。

### 第 4 步 · 导出

```bash
puzuo export outputs/review/v1
```

使用训练后的评分头与主干，LoRA 训练会同时合并适配器。产物写入 `outputs/review/v1/export/`。设 `training.export_on_finish: true` 可以在训练后自动合并。导出包含分词器、决策头、推理配置，以及所需的项目组件文件。

有校准分片时，导出会为所选检查点拟合温度。要复用第 3 步报告的温度，可在导出命令后加上 `--evaluation outputs/review/v1/reports/validation.json`。报告须使用同一检查点、部署策略和校准集。用 `--uncalibrated` 可以指定单位温度，用 `--sample recipes/example/request.json` 可以在产物发布前试跑一次预测。

### 第 5 步 · 推理

![三种推理结果示意。是否题返回复核概率，选择题返回选中的行动，等级题返回期望优先级。](../../.github/assets/zh-CN/puzuo-inference.svg)

```bash
puzuo infer --model outputs/review/v1/export \
  --request recipes/example/request.json
```

`--request` 指向一个 JSON 文件，内容是 `{"state": ..., "questions": {...}}`，**不需要 `targets`**。

输出：

```json
{
  "model": "review",
  "answers": {
    "needs_review": {"noul": 0.618, "type": "noul"},
    "next_action": {
      "choice": "review",
      "probabilities": {"process": 0.127, "return": 0.283, "review": 0.590},
      "confidence": 0.385,
      "type": "choice"
    },
    "priority": {
      "score": 1.436,
      "legend": {"0": "Low", "1": "Medium", "2": "High"},
      "probabilities": {"0": 0.200, "1": 0.164, "2": 0.636},
      "confidence": 0.154,
      "type": "score"
    }
  },
  "usage": {"input_tokens": 213, "answered_questions": 3}
}
```

以上为一次实际运行的结果，数值已四舍五入。不同训练运行的概率可能有变化。`choice` 的置信度衡量获胜选项的概率比均匀分布高出多少。`score` 的置信度衡量概率集中在最可能等级附近的程度。


---

## 七、常见报错

| 报错 | 原因 | 处理 |
| --- | --- | --- |
| `set backbone.path to your local checkpoint directory` | 权重路径还是 `null` | 填 `backbone.path` |
| `unsupported backbone model_type` | 框架尚未适配该权重类型 | 选用支持的权重，或为该模型族提交适配代码 |
| `expected an unquantized backbone` | 选择了量化权重作为训练主干 | 换成带受支持文本主干的未量化权重 |
| `missing LoRA target modules ...` | 权重缺少框架适配器声明的目标层 | 核对权重所属系列，若确实属于已支持系列，反馈缺失的层名 |
| `data.duplicate_split` | 两个分片指向同一文件或内容相同 | 换成真正独立的数据 |
| `training.eval_steps requires data.validation` | 开了训练中验证但没配验证集 | 配 `data.validation` 或关掉 `eval_steps` |
| `candidate scoring requires a fast tokenizer` | 分词器不是 fast 版 | 换带 `tokenizer.json` 的权重 |
| `render options_text or mark each candidate with candidate_end(option.key)` | 自写候选模板漏了锚点 | 每个候选末尾调一次 `candidate_end` |
| `resume definition differs in: ...` | 续训时权重/数据/组件/训练设置变了 | 按提示开新版本，不要强行续训 |
| `base weights differ from the run definition` | 权重文件被改过或换了路径 | 用 `--base` 指到新位置，或 `--verify-weights` 重核 |

配方校验会返回结构化的冲突码，并在有可用改法时给出已验证的建议。`puzuo check <模型.yaml> --json` 可以查看结构化报告及可用的建议。

---

## 下一步

- 调训练参数、换评分头 → [配置参考](reference.md)
- 查某个命令的完整参数 → [命令说明书](commands.md)
- 编写项目模板和评分头 → [组件与扩展](components.md)
- 理解产物目录、对接其他推理运行时 → [产物与部署](artifacts.md)
