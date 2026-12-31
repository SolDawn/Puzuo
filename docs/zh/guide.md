# 上手指南

[文档目录](README.md) · [配方库](../../recipes/README.md) · [组件索引](catalog.md) · [配置](reference.md) · [命令](commands.md) · [English](../en/guide.md)

本指南用本地 Qwen3-0.6B 权重和三条训练记录，带你完成审核模型的训练、评估、导出和首次预测。暂时没有权重时，可以先跑[离线示例](../../README.zh-CN.md#快速开始)。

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
| Python | 最低 3.11，推荐 3.12 |
| 操作系统 | 使用有兼容 PyTorch 构建的系统。多卡 CUDA 示例使用 Linux。 |
| GPU | 可选。小模型（0.6B 级别）CPU 可跑通全流程 |
| 主干权重 | 一份**本地**的未量化文本模型目录，铺作不联网下载 |
| 磁盘 | 权重体积 + 合并导出副本 + 数据缓存，预留权重的 3 倍空间 |

---

## 二、安装

建议在新虚拟环境里安装。下面以 Linux 和 macOS 为例，Windows PowerShell 用户可用 `.venv\Scripts\Activate.ps1` 激活。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

先按硬件选择一种 PyTorch 安装方式，再从源码和 PyPI 中选择一种方式安装铺作。

### 纯 CPU 环境

Linux 或 Windows 机器可以先安装 CPU 版 PyTorch，避免额外下载 GPU 依赖。

```bash
python -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
```

没有 GPU 时铺作自动使用 CPU。有 GPU 时也可以用 `--device cpu` 指定在 CPU 上运行。

### GPU 环境

按 [PyTorch 安装指南](https://pytorch.org/get-started/locally/)为当前硬件安装 PyTorch 2.13 或 2.14。使用 NVIDIA GPU 时，训练前先检查 CUDA 环境。

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
```

预期输出包含 `True`，设备数量至少为 1。若返回 `False`，先检查当前 Python 环境、驱动和 PyTorch 安装版本。

### 获取示例与源码

本教程会用到仓库里的 `recipes/`、`data/` 和 `examples/`。后续命令均在仓库根目录执行。若已安装对应版本的 wheel，跳过最后一行的可编辑安装。

```bash
git clone https://github.com/SolDawn/Puzuo.git
cd Puzuo
python -m pip install -e .
```

开发框架时可改用 `python -m pip install -e '.[dev]'`，同时安装构建、覆盖率、类型检查和代码检查工具。

### 使用 PyPI 包

只需要命令行工具和 Python 库时，可直接安装 wheel，跳过源码安装。本指南需要 1.0.0 或更高版本。若[软件源](https://pypi.org/project/puzuo/)只有 0.x，请使用上方的源码安装方式。

```bash
python -m pip install "puzuo>=1.0.0"
```

安装后可运行 `puzuo init` 创建自己的配方。wheel 不包含教程的示例文件。

<details>
<summary><b>从旧环境升级</b></summary>

从 Python 3.10 升级时，请新建 Python 3.11 或更高版本的环境。使用 TorchAO 0.18、Transformers 5.25.1 至 5.27.x，以及 PEFT 0.21 或 0.22。旧版 PEFT 在 VeRA 训练时会调用 TorchAO 已移除的接口。升级后请按 PyTorch 和 CUDA 版本重新安装 FlashAttention 等可选原生扩展。

完整 CI 会验证[固定环境](../../.github/ci-constraints.txt)和[依赖范围](../../pyproject.toml)内的最新版。对实际配方运行 `puzuo check`，检查所选权重与主干适配器是否匹配。

</details>

### 验证安装

```bash
python -m pip check
puzuo --help
puzuo components list
puzuo components show candidate-last
puzuo components compatible --readout candidate-last --type choice
```

帮助页列出可用命令。组件清单同时列出框架支持项和可选组件，查看清单无需加载权重。`show` 展示用途和限制，`compatible` 按已选条件筛选搭配。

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

跟着教程直接使用这份配方即可。创建自己的模型时，运行 [`puzuo init recipes/my-model`](commands.md#init--交互式生成配方)，选好本地权重和标注数据，按提示搭配组件，最后预览并确认 YAML。要切换评分头，可写 `head: mlp`。其他可用名称通过 `puzuo components list` 查看。

配方省略 `types` 时，逐候选读出自动选用 `choice`。独立布局的内置读出共用独立题模板，仅 `question-last` 在末尾插入取分锚点，请用目标分词器执行 `check`。

### 路径规则

- `model.yaml` 里的相对路径，以 **`model.yaml` 所在目录**为基准
- Jinja 模板正文写在一个文件中。Python 组件包可以用相对导入引用辅助模块，用 `__file__` 定位同包资源。
- 命令行 `--output` 这类相对路径，以**当前工作目录**为基准

### 产物目录默认在哪

`recipes/` 下的配方默认写到项目根目录的 `outputs/<name>/`。示例写入 `outputs/review/`，首次训练会创建 `outputs/review/v1/`。传配方目录和传该目录的 `model.yaml` 会得到同一位置。[产物路径规则](artifacts.md)

---

## 五、准备数据

把项目的 JSONL 放在根目录的 `data/<名称>/` 下，多份配方就能共用同一份数据。在 YAML 的 `data:` 段里，以配方所在目录为基准填写各分片路径。例如，`recipes/review/model.yaml` 可以把 `data.train` 设为 `../../data/order/train.jsonl`。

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

### 示例中的三种题型

这三种题型是整题读出的默认组合。多标签、回归、排序和序列标注的目标格式见[任务与数据](assembly.md#选择目标和数据)。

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
4. 渲染所有分片并展示训练集前三条记录的 token 数和取分位置。

输出大致长这样：

```
Puzuo  /  Check  /  review
  Result        Passed  |  scope train  |  model shapes verified
  Recipe        recipes/example/model.yaml
  Output        outputs/review
  Backbone      weights/Qwen3-0.6B  |  qwen3
  Layout        independent  |  causal
  Tasks         noul, choice, score

Components
  Component               Origin     Selection
  heads/linear            component  default
  readouts/question-mean  core       default
  ...

Training preview
  Sample  Question      Tokens  Readout
       1  needs_review      60  mean [0, 60)
  ...
```

例如，`candidate-last` 为每个候选项输出一个向量，`mlp` 需要每道题一个向量。遇到这组冲突，`check` 和新训练的预检会以退出码 `2` 停止。可以按行号找到两个选项，选择保留其中一个。

```text
Puzuo  /  Check  /  1 conflict
  Recipe        recipes/review/model.yaml

1  [head.candidate_scores] the readout returns one vector per candidate [B, C, H], but the head expects one per question [B, H]
  line 9        head: mlp
  line 8        readout: candidate-last
  Needs         readout.question_features
```

想保留逐候选读出，可以运行 `puzuo components compatible --type choice --readout candidate-last` 查看可选评分头和其他选项受限的原因。自行选择后重新运行 `puzuo check`。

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
puzuo export outputs/review/v1 --verify --bundle --sample recipes/example/request.json
```

默认合并主干、LoRA 适配器和评分头，写入 `outputs/review/v1/export/`。`--verify` 读取验证集，逐任务比较检查点和重新加载的模型。`--bundle` 会保存模型卡、依赖清单和 `--sample` 提供的样例。查看[交付文件](artifacts.md#验收后交付哪些文件)了解各项报告。

自己的数据只有训练集时，先去掉 `--verify`。有校准集时，导出会为所选检查点拟合温度。要复用第 3 步报告的温度，可加 `--evaluation outputs/review/v1/reports/validation.json`。报告须来自同一检查点、部署策略和校准集。`--uncalibrated` 指定单位温度。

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
| `render option.end after each candidate's text` | 自写候选模板漏了锚点 | 在每个候选文本末尾渲染一次 `option.end` |
| `resume definition differs in: ...` | 续训时权重/数据/组件/训练设置变了 | 按提示开新版本，不要强行续训 |
| `base weights differ from the run definition` | 权重文件被改过或换了路径 | 用 `--base` 指到新位置，或 `--verify-weights` 重核 |

运行 `puzuo check recipes/example/model.yaml --json` 查看冲突码、相关字段和缺失能力。

---

## 下一步

- 调训练参数、换评分头 → [配置参考](reference.md)
- 查某个命令的完整参数 → [命令说明书](commands.md)
- 编写项目模板和评分头 → [组件与扩展](components.md)
- 理解产物目录、对接其他推理运行时 → [产物与部署](artifacts.md)
