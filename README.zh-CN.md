<p align="center">
  <img src=".github/assets/zh-CN/puzuo-banner.svg" alt="铺作通过 model.yaml 将主干、题型、模板、答案代号、读出和评分头组装成文本决策模型。" width="100%">
</p>

<p align="center">
  <a href="README.md" lang="en">English</a> · <strong>简体中文</strong>
</p>

<h1 align="center">面向决策模型的灵活组装与加速训练框架</h1>

<p align="center" lang="zh-Hant">
  <sub><em>「今以枓栱層數相疊出跳多寡次序，謂之鋪作。」</em><br>
  <a href="https://zh.wikisource.org/wiki/%E7%87%9F%E9%80%A0%E6%B3%95%E5%BC%8F/%E7%AC%AC%E4%B8%80%E5%8D%B7#%E9%8B%AA%E4%BD%9C">〔宋〕李誡《營造法式》卷一〈鋪作〉</a></sub>
</p>

<p align="center">
  <a href="#快速开始">快速开始</a> · <a href="docs/zh/guide.md">使用指南</a> · <a href="docs/zh/reference.md">配置参考</a>
</p>

**铺作（Puzuo）是一个面向文本决策模型的组装与训练框架。** 用一份 `model.yaml` 配置主干、注意力模式、题型、模板、答案代号、读出和评分头。同一个主干可以换读出或评分头来试不同的组合，开训前可用 `puzuo check` 检查组件兼容性。 [组件与扩展](docs/zh/components.md)

**训练时可以跨题、跨实验复用计算结果。** 兼容的配方可让多道题共用一次材料前缀计算。支持的主干和显卡可用变长注意力跳过填充。在同一份数据上固定主干和读出，可以复用缓存特征训练不同评分头。多卡全参训练可用 FSDP2 分摊权重、梯度和优化器状态。 [训练加速](#训练加速)

## 快速开始

使用 Python 3.10 或更高版本，克隆仓库后安装铺作并下载示例权重。每个环境只需安装一次。纯 CPU 环境可参考[安装指南](docs/zh/guide.md#纯-cpu-环境)。

```bash
git clone https://github.com/SolDawn/Puzuo.git
cd Puzuo
pip install -e .
hf download Qwen/Qwen3-0.6B --local-dir weights/Qwen3-0.6B
```

[示例配方](recipes/example/model.yaml) 已指向这个权重目录，使用内置组件和 [`data/example/`](data/example/) 中的标注数据。接下来的命令同样在仓库根目录执行。

```bash
puzuo check recipes/example/model.yaml
puzuo train recipes/example/model.yaml
puzuo evaluate outputs/review/v1
puzuo export outputs/review/v1
puzuo infer --model outputs/review/v1/export --request recipes/example/request.json
```

首次训练写入 `outputs/review/v1`。再次训练时，后续命令使用终端打印的新版本路径。最后一条命令会对随仓的审核请求打分，返回包含复核概率、下一步行动和期望优先级的 JSON。示例数据用于跑通流程。 [示例请求](recipes/example/request.json) · [Qwen3-0.6B 官方权重](https://huggingface.co/Qwen/Qwen3-0.6B) · [完整上手指南](docs/zh/guide.md)

![审核示例的输出示意，展示复核概率、选中的下一步行动和期望优先级。](.github/assets/zh-CN/puzuo-inference.svg)

训练自己的模型时，把配方放在 `recipes/<名称>/model.yaml`，把 JSONL 放在 `data/<名称>/`。每个训练版本默认写到 `outputs/<名称>/vN/`。[修改示例配方](docs/zh/guide.md#四示例配方)

## 训练加速

| 训练场景 | 框架能力 |
| --- | --- |
| 同一份材料对应多道独立题 | 支持共享前缀的读出方式可以让多道题共用一次材料计算。训练时会权衡节省的计算量与打包引入的填充开销。 |
| 联合输入的长度差异大 | 支持的主干可以在双向联合布局中跳过填充，保留原有注意力边界。 |
| 在同一份数据上尝试不同的评分头 | 固定主干和读出后，可直接用缓存的特征、标签和选项映射训练新评分头。每批都能跳过主干前向计算和提示词填充。 |
| 在多张 GPU 上全参微调主干 | FSDP2 将权重、梯度和优化器状态分摊到多张 GPU。保存的分片检查点支持续训，也可以用单个进程导出模型。 |

用 `training.optimize_for` 选择节省显存（`memory`）、均衡（`balanced`）或速度优先（`speed`），框架会按配方和硬件选择可用的优化。默认同时训练评分头和 LoRA 适配器，也支持 LoRA+、DoRA、rsLoRA 和 PiSSA。[训练配置](docs/zh/reference.md#training--训练)

混合题型时，可用 `training.task_weights` 调整各题型的训练权重。评测既能读训练检查点，也能用带标注的 JSONL 验收导出产物，并报告不同置信度阈值下的覆盖率和错误率。

## 支持的主干、模式和组件

![每条分支是一份独立配方。Qwen3 搭配 score、independent、question-last、mlp 得到等级评分模型；搭配 choice、independent、candidate-last、candidate-linear 得到候选选择模型。两份配方都使用 standard 答案代号。](.github/assets/zh-CN/puzuo-assembly.svg)

图中每一行都是一份独立的 `model.yaml`，共用 Qwen3 权重和 `standard` 答案代号。上面这套读取提示词末尾的锚点来预测等级，下面这套分别读取各选项末端来选出答案。

### 主干

| 支持的模型家族 | 识别的 `model_type` |
| --- | --- |
| Llama 3.x 文本模型（验证权重为 Llama-3.2-1B-Instruct） | `llama` |
| Qwen2 / Qwen2.5 文本模型 | `qwen2` |
| Qwen3 稠密文本模型 | `qwen3` |
| Qwen3.5 文本模型 | `qwen3_5_text`、`qwen3_5`（使用文本主干） |
| Qwen3 MoE | `qwen3_moe` |
| Mistral | `mistral` |
| Phi-3 / Phi-4 文本模型 | `phi3` |
| Gemma 3 文本模型 | `gemma3_text`、`gemma3`（使用文本主干） |
| BERT 编码器 | `bert` |

BERT 支持 `prefix`、`blocks` 和 `bidirectional`。独立布局默认用 `prefix`。

### 注意力模式

上表中的解码器主干均支持以下四种 `backbone.attention` 模式。

| 注意力模式 | 哪些 token 可见 |
| --- | --- |
| `causal` | 从左往右读。解码器的独立布局默认使用 |
| `prefix` | 材料内部双向可见，题目可以读材料和题内前方的 token |
| `blocks` | 材料内部和单题内部均双向可见，每道题都可以读材料 |
| `bidirectional` | 同一块内的材料和所有题目双向可见。联合布局默认使用 |

`prefix` 和 `blocks` 使用模板声明的材料边界。Qwen3.5 通过全注意力层实现双向可见性，线性注意力层保持因果顺序。Mistral、Phi‑3/4 和 Gemma 3 在 `causal` 下保留权重的滑动窗口设定（如有）。[注意力与共享前缀](docs/zh/reference.md#attention-模式)

### 题型与返回值

`types` 选择这个模型要回答的题型。默认的整题读出支持混合三种题型，一条材料可以带多道题。一个模型共用一套模板、注意力模式、读出和评分头。

| 题型 | 在数据里怎么定义 | 推理返回什么 |
| --- | --- | --- |
| `noul` · 是非判断 | 分别描述 `false` 和 `true` 的含义，用布尔值标注 | 判断为 `true` 的概率 |
| `choice` · 选一项 | 用业务键描述各选项，例如 `review`、`return` | 选中的原始键、各选项概率和置信度 |
| `score` · 有序等级 | 按从低到高列出等级，用从 0 开始的下标标注 | 等级的期望值、各等级概率、等级说明和置信度 |

选择题默认用 `listwise` 一起给所有选项打分。`pointwise` 会把每个选项展开成一道是非题，再将结果合回原题。训练可用 `data.choice_strategy: both` 同时学习两种视图，评测和推理共用 `deployment.choice_strategy` 选定的一种。[选择题策略](docs/zh/reference.md)

### 模板与答案代号

模板负责**怎么排版**，答案代号负责**把选项显示成什么**。例如，提示词里显示的选项可以叫 `A`，推理仍会返回数据里的业务键 `review`。

| 配置 | 内置名称 | 适用方式 |
| --- | --- | --- |
| `template` | `independent` | 按模板格式逐题排版，标出材料边界和候选末端，仅在 `question-last` 下插入末尾取分锚点 |
| `template` | `joint` | 材料只写一次，逐题渲染选项并插入取分标记 |
| `labels` | `standard` | 为三种题型提供选项代号。项目可用一个具名 JSON 文件替换各题型的代号表 |

### 读出与取分位置

主干会为每个 token 产生一个向量。**读出**决定把哪些向量交给评分头。`question-last` 和 `question-anchor` 都用模板头的 `score_anchor` 声明标记，再用 `{{ question.set_score_anchor() }}` 放置它。独立布局的 `question-last` 把调用放在整段末尾，联合布局在循环中每题调用一次。

![四种读出位置。独立布局可以平均有效 token、读取整段末尾锚点，或逐选项读取末端；联合布局为每道题读取一个锚点。](.github/assets/zh-CN/puzuo-compose.svg)

| `readout` | 交给评分头的特征 | 使用条件 |
| --- | --- | --- |
| `question-mean`（默认） | 整段提示词所有非填充 token 的平均向量，包含材料 | 整题打分，支持共享前缀训练，无需取分锚点 |
| `question-last` | 整段最后一个 token 的向量 | 模板声明的 `score_anchor` 必须编码为单个 token，全文只出现一次且位于末尾。支持共享前缀训练 |
| `candidate-last` | 每个候选末端各一个向量 | 仅 `choice`，使用 `causal` 和 fast tokenizer。模板用 `options_text` 或 `candidate_end(option.key)` 标出候选末端 |
| `question-anchor` | 每道题在自己的锚点取一个向量 | 联合布局的默认读出，模板用 `q.set_score_anchor()` 为每题放置一次声明的标记 |

以一道有三个选项的题为例，`candidate-last` 取三个向量，每个选项各用一个。`question-anchor` 给这道题取一个向量，评分头用它算出三个选项的分数。

### 评分头

| `head` | 怎么产生分数 |
| --- | --- |
| `linear`（默认） | 线性打分，每个答案位置有独立权重 |
| `mlp` | 对整题向量做非线性变换，一次输出各答案分数，可调隐藏层宽度和 dropout |
| `candidate-linear` | 对每个候选向量使用同一行权重，得到可比较的候选分数 |
| `candidate-mlp` | 用同一个非线性网络给每个候选打分 |
| `candidate-set` | 结合当前候选向量和本题所有有效候选的平均表示打分 |
| `cosine` | 计算题目向量与各答案代号向量的余弦相似度，并学习分数缩放系数 |
| `gated-mixture` | 根据题目学习各专家的权重，加权合并专家分数 |
| `ordinal` | 逐级预测已达到当前等级时继续升到下一等级的概率 |

### 内置组件搭配速查

先选题目怎么放进提示词，再从同一行选择读出和评分头。按主干的注意力能力选择组合，默认使用 `labels: standard`。自定义答案代号时，代号表需要覆盖启用的题型，每种题型的代号都要够数据中的选项使用。

| 题目布局与默认模板 | 读出 `readout` | 注意力 `backbone.attention` | 支持的题型 | 可选评分头 |
| --- | --- | --- | --- | --- |
| `independent` · 每题单独输入 | `question-mean`（默认）或 `question-last` | `causal`（解码器默认）、`prefix`（BERT 默认）、`blocks` | `noul`、`choice`、`score` 可混用 | `linear`、`mlp`、`cosine`、`gated-mixture`。仅启用 `types: [score]` 时还可选 `ordinal` |
| `independent` · 逐个候选打分 | `candidate-last` | `causal`（仅解码器） | 仅 `choice` | `linear`、`candidate-linear`、`candidate-mlp`、`candidate-set` |
| `joint` · 多题放在同一段提示词里 | `question-anchor` | `bidirectional`（默认）或 `causal`（仅解码器） | `noul`、`choice`、`score` 可混用。选择题使用 `listwise` | `linear`、`mlp`、`cosine`、`gated-mixture`。仅启用 `types: [score]` 时还可选 `ordinal` |

设置 `question_layout: joint` 就会一起选好该布局的默认模板、读出和注意力。Llama 的两种内置布局和 Qwen 的内置联合布局需要分词器提供对话模板。BERT、Mistral、Phi‑3/4 和 Gemma 3 的内置布局使用纯文本。自定义模板时，选择同一布局的模板，并按读出要求放置取分标记。配好后可用 `puzuo check recipes/review/model.yaml` 核对。[各读出的取分位置](#读出与取分位置)

## 迭代与导出

用同一份数据反复调参时，改完配方直接再跑一次 `puzuo train`。只改学习率、批大小或训练轮数会复用分词后的分片。更换模板正文或分词器时会重新准备受影响的分片，已有匹配缓存时仍可复用。每个训练版本也会保存自己的分片，供评测、校准导出和续训使用。[缓存与产物说明](docs/zh/artifacts.md#版本分片与共享缓存)

用 `puzuo export outputs/review/v1 --quantization int8` 导出到 `export-int8/`。符合条件的主干线性层使用 INT8，评分头保留原精度。[导出格式](docs/zh/artifacts.md#int8-导出)

![配方和训练数据生成一个训练版本。评测从检查点生成报告，导出从同一检查点生成供推理使用的 export 目录。](.github/assets/zh-CN/puzuo-workflow.svg)

[命令手册](docs/zh/commands.md) · [贡献指南](CONTRIBUTING.md) · [更新记录](CHANGELOG.md) · [Apache-2.0 许可证](LICENSE)
