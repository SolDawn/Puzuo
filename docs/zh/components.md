# 组件与扩展

[README](../../README.zh-CN.md) · [上手指南](guide.md) · [配置参考](reference.md) · [命令说明书](commands.md) · [产物与部署](artifacts.md)

铺作的可组合性是怎么实现的，以及怎么往里加你自己的东西。

---

## 目录

- [模型的五个运行阶段](#模型的五个运行阶段)
- [能力协商](#能力协商)
- [组件目录的布局与解析](#组件目录的布局与解析)
- [backbone 适配器](#backbone-适配器)
- [模型启用的题型](#模型启用的题型)
- [模板](#模板)
- [读出](#读出)
- [评分头](#评分头)
- [三种扩展方式](#三种扩展方式)
- [项目组件目录与版本同步](#项目组件目录与版本同步)
- [接口版本](#接口版本)

---

## 模型的五个运行阶段

一次前向被切成五段，题型由模型配方选择：

| 组件 | 职责 | 输入 → 输出 |
| --- | --- | --- |
| **template** 模板 | 把材料 + 问题 + 选项渲染成提示词并分词 | JSON → token 序列 + 取分位置 |
| **task** 题型 | 定义选项语义、标签编码、损失、指标、解码 | 标注 → 训练目标；logits → 结构化答案 |
| **backbone** 主干 | 加载开源权重，产出隐藏状态 | token → hidden states |
| **readout** 读出 | 从隐藏状态里取出要打分的那一个（或几个）向量 | hidden states → 特征向量 |
| **head** 评分头 | 把特征向量映射成每个答案位置的分数 | 特征 → logits |

数据流：

```
JSON ──template──▶ tokens ──backbone──▶ hidden ──readout──▶ features ──head──▶ logits ──task──▶ 答案
                     │                                                              ▲
                     └──────────────── 取分位置 / 标签布局 ─────────────────────────┘
```

关键在于**模板和题型共同决定了「有多少个答案位置、取分位置在哪」**，读出和评分头必须与之匹配。铺作不靠文档约定这件事，而是让每个组件显式声明自己提供和需求什么能力，装配时逐项核对。

---

## 能力协商

每个组件有两个字符串集合：

- `provides`：我能提供什么
- `requires`：我需要什么

`puzuo check` 把五类组件的 `provides` 求并集，然后检查每个组件的 `requires` 是否都被覆盖。缺了就报冲突，并给出**可直接抄进 yaml 的替代配置**。

### 内置能力清单

| 能力 | 由谁提供 | 含义 |
| --- | --- | --- |
| `backbone.hidden_states` | backbone | 能产出逐 token 隐藏状态 |
| `backbone.output_embeddings` | backbone | 兼容的解码器可提供语言模型输出嵌入，用于 `token` 初始化 |
| `backbone.attention.causal` / `.prefix` / `.blocks` / `.bidirectional` | backbone | 支持该 attention 模式 |
| `backbone.packed` | backbone | 支持共享前缀打包 |
| `task.options` | task | 能把 `criteria` 解析成选项列表 |
| `task.answer_rows` | task | 能给出答案行布局 |
| `task.noul` | task | 启用了 `noul` 题型 |
| `task.pointwise` | task | 有题型支持逐候选展开 |
| `task.reorder` | task | 有题型支持选项换序 |
| `task.ordered` | task | 有有序题型（可用 ordinal 损失） |
| `task.choice_only` | task | 只启用了 `choice` |
| `task.score_only` | task | 仅启用有序评分题 `score` |
| `template.token_ids` | template | 能产出 token 序列 |
| `template.token_labels` | template | 答案代号能单 token 化 |
| `template.token_offsets` | template | 分词器提供 token 偏移（fast 分词器） |
| `template.question_positions` | template | 联合模板为每个题目 ID 标记取分位置 |
| `template.candidate_positions` | template | 模板给每个候选打了取分锚点 |
| `template.material_boundary` | template | 用 `material(...)` 声明了材料段 |
| `readout.question_features` | readout | 产出整题特征 |
| `readout.candidate_features` | readout | 产出逐候选特征 |
| `readout.packed` | readout | 支持共享前缀训练 |
| `head.option_scores` | head | 能给答案位置打分 |
| `head.question_scores` | head | 能给整题特征打分 |
| `head.candidate_scores` | head | 能给逐候选特征打分 |

### 内置组件的 requires

| 组件 | requires |
| --- | --- |
| backbone | `template.token_ids` |
| task | `head.option_scores` |
| template | `task.options`、`task.answer_rows` |
| readout（整题） | `backbone.hidden_states` |
| readout（联合布局逐题读出） | `backbone.hidden_states`、`template.question_positions` |
| readout（逐候选） | `backbone.hidden_states`、`template.candidate_positions`、`template.token_offsets`、`task.choice_only` |
| head | 匹配的特征能力；`token` 初始化时再加 `template.token_labels`、`backbone.output_embeddings` |

### 自定义能力与保留前缀

自定义组件可以声明**自己的**能力名，用来表达自己的额外前提。例如一个需要特殊主干支持的读出：

```python
class MyReadout:
    interface_version = 1
    supports_packed = False
    requires = {"mycompany.rotary_variant"}
```

配套的主干适配器声明 `provides = {"mycompany.rotary_variant"}`，两者就能配对；配错了 `check` 会明确指出缺哪个能力。

**限制**：自定义组件的 `provides` 里不能出现以 `backbone.`、`task.`、`template.`、`readout.`、`head.` 开头的能力名——这些是内置语义，保留给框架自己声明。违反会报：

```
readout 'my-readout' declares reserved capabilities: readout.packed
```

想要「支持 packed」就设 `supports_packed = True`，框架会据此生成对应能力，而不是让你自己写字符串。

---

## 组件目录的布局与解析

项目组件目录可以添加评分头、读出、模板和答案代号表。已安装的 Python 包还可以注册评分头和读出。新增题型需要修改框架的题型实现和注册表，新增主干系列需要在框架中注册适配器。用 `puzuo components list` 查看已安装版本支持的题型、权重的 `model_type` 和对应的 attention 模式。

### 目录结构

框架实现位于 `puzuo/core/`。随包内置组件位于 `puzuo/components/`，项目自定义组件默认放在 `./components/`。两处组件目录使用相同的四个分类。

```
components/
├── components.yaml          # 同步基线：组件公开名、源码路径、文件指纹
├── heads/                # .py    评分头
│   ├── linear.py             # linear, candidate-linear
│   ├── mlp.py                # mlp, candidate-mlp, candidate-set
│   ├── cosine.py
│   ├── mixture.py            # gated-mixture
│   └── ordinal.py
├── readouts/             # .py    读出
│   ├── question_last.py
│   ├── question_mean.py
│   ├── question_anchor.py
│   └── candidate_last.py
├── templates/            # .jinja 模板
│   ├── independent/
│   │   └── independent.jinja
│   └── joint/
│       └── joint.jinja
└── labels/               # .json  答案代号表
    └── standard.json
```

模板直接放在对应布局的子目录中。在配方里填写模板声明的公开名，例如 `template: independent`。同一组件目录内，两个布局中的模板公开名也必须唯一。

后缀是硬约定：

| 目录 | 后缀 | 引用方式 |
| --- | --- | --- |
| `labels` | `.json` | JSON 顶层的 `name` |
| `templates` | `.jinja` | 开头 Puzuo 注释里的 `name` |
| `heads` / `readouts` | `.py` | 按 **`COMPONENTS` 里的公开名** |

组件短名来自声明，移动文件时保留该声明即可继续使用原配置。每个类别内的公开名须唯一。模板开头写法如下。

```jinja
{# puzuo
name: independent
-#}
```

### Python 组件的声明规则

扩展作者从 `puzuo.api` 导入可选的评分头和读出类型协议。

每个 `.py` 文件（或含 `__init__.py` 的目录）必须在**模块顶层**有一个字面量字典：

```python
COMPONENTS = {"my-head": MyHead}
```

规则：

- 必须是非空字典字面量，键必须是字符串常量（不能是变量、拼接、推导式）
- 名称只允许 `[a-zA-Z0-9][a-zA-Z0-9_-]*`
- 同一文件内不能重名
- **同一目录下、同一类别内，公开名必须全局唯一**。两个文件都声明 `my-head` 会报 `multiple implementations for heads/my-head`
- 公开名与文件名、类名**完全无关**。`heads/foo.py` 里声明 `COMPONENTS = {"bar": X}`，那就用 `head: bar` 引用
- 一个文件可以声明多个组件

解析是**先做 AST 静态扫描**再导入的：框架先读源码找出所有 `COMPONENTS` 声明，定位到唯一匹配的文件，才真正 import。所以一个语法错误的文件不会影响其他组件的列出，只会让 `components list` 把它标成 `[invalid]` 并附原因。

### 组件公开名的解析位置

```yaml
components: ./components     # 显式指定目录
```

项目组件目录默认按项目声明、内置组件、已安装的 Python 扩展依次解析。需要跳过内置组件时设置 `components: {path: ./components, mode: standalone}`。`components list/check --dir ./components --mode standalone` 使用相同规则。

---

## backbone 适配器

铺作读取权重目录的 `config.json`，按 `model_type` 选择框架内的适配器。支持的架构及注意力模式见[权重列表](reference.md#支持的权重)。Qwen3.5 和 Gemma 3 的适配器可以从对应权重加载文本部分。配方填写 `backbone.path`，并可按需要设置 `backbone.attention`。

每个适配器在代码中声明 LoRA 目标层、支持的 attention 模式及共享前缀的条件。Qwen2 为 `blocks` 提供 FlashAttention 后端。Qwen3.5 适配器处理线性注意力层的递推状态，在 `prefix` 和 `blocks` 下支持共享前缀。

遇到未知模型类型时，配方校验会报错。新增主干需要在框架中实现并注册适配器，为支持的操作补充测试。见[贡献指南](../../CONTRIBUTING.md#add-a-supported-backbone)。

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

## 模板

在 YAML 里用 `template: independent` 选择模板。Llama 的两种内置布局都使用分词器的对话模板。BERT、Mistral、Phi-3/Phi-4 和 Gemma 3 的内置布局使用纯文本。下面以 Qwen 格式的独立题模板为例。

```jinja
{# puzuo
name: independent
material_separator: "<material_end>"
score_anchor: "<|fim_suffix|>"
-#}
<|im_start|>system
You are a text decision assistant.<|im_end|>
<|im_start|>user
Material:
{{ material_text }}
<material_end>

Question:
{{ question_text }}

Options:
{{ options_text }}
<|im_end|>
<|im_start|>assistant
{% if question_last %}{{ question.set_score_anchor() }}{% endif %}
```

- 三个占位符只填材料、题目和逐行的选项。系统文案、段落标题和角色标签都由文件里的原文决定。
- 在正文里写自定义分隔符，并把同样的文字填进顶部注释里的 `material_separator`。分隔符必须恰好出现一次，与 `score_anchor` 不同，可以由多个 token 组成。`prefix` 和 `blocks` 在分隔符之后划分 attention。用 `causal` 时可以同时省略声明和分隔符那一行。
- 用 `question-last` 时，`score_anchor` 必须编码成一个 token，在整段提示词里恰好出现一次，并位于最后。`puzuo check` 显示实际取分位置和 ID。
- `options_text` 也支持逐候选读出。需要自行排版选项时，可以循环 `options` 并用 `candidate_end(option.key)` 标记每个候选。其他模型的角色格式可以直接写进自定义模板，也可以在该文件里调用 `chat()` 使用 tokenizer 的聊天格式。

联合模板在头部声明 `score_anchor`，选择当前分词器可以编码为单个 token 的标记。在 `questions` 循环中，为每道题写一次 `{{ q.set_score_anchor() }}`，框架据此记录该题的取分位置。[联合模板示例](reference.md#多题联合布局)

---

逐候选（pointwise）展开时，模板额外收到 `candidate.key` 和 `candidate.description`，`question.instructions` 保留原题。可以用 `{% if candidate %}候选：{{ candidate.description | describe }}{% endif %}` 排版候选内容，并根据 `option.key` 的 `true` / `false` 值渲染中文标签。训练与部署使用同一模板。

## 读出

### 读出接口

框架按你实现了哪个方法来判断形态：

| 形态 | 方法 | 输出形状 |
| --- | --- | --- |
| 整题读出 | `__call__(hidden, mask, lengths, packed)` | `(batch, hidden)` |
| 逐候选读出 | `read_candidates(hidden, positions)` | `(batch, candidates, hidden)` |
| 联合布局逐题读出 | `read_questions(hidden, positions)` | `(questions, hidden)` |
| 输入感知读出 | `pool_from_inputs(hidden, mask, lengths, packed, inputs)` | `(batch, hidden)` |

参数含义：

| 参数 | 内容 |
| --- | --- |
| `hidden` | 主干最后一层隐藏状态 `(batch, seq, hidden)` |
| `mask` | 有效 token 布尔掩码 `(batch, seq)` |
| `lengths` | 每题有效长度 `(batch,)` |
| `packed` | 共享前缀训练的打包信息，非共享时为 `None` |
| `positions` | 逐候选读出使用 token 下标 `(batch, candidates)`，联合读出使用每道题的序列下标和 token 下标 `(questions, 2)` |
| `inputs` | 完整模型输入字典（`input_ids` 等） |

必需属性：

```python
interface_version = 1
supports_packed = False  # 必须是 bool
```

可选属性：

| 属性 | 用途 |
| --- | --- |
| `question_pooling` | `"last"` 或 `"mean"`，让 `check` 知道该打印 `anchor` 还是 `mean_range` |
| `configure(options)` | 实现它才能接受 `readout.options` |
| `provides` / `requires` | 自定义能力声明 |

### 最小例子

```python
class MeanReadout:
    interface_version = 1
    supports_packed = False
    question_pooling = "mean"

    def __call__(self, hidden, mask, lengths, packed):
        return hidden.float().masked_fill(~mask.unsqueeze(-1), 0).sum(
            1
        ) / lengths.unsqueeze(-1)


COMPONENTS = {"question-mean": MeanReadout}
```

带选项的版本：

```python
class WeightedMean:
    interface_version = 1
    supports_packed = False
    question_pooling = "mean"

    def __init__(self):
        self.tail = 32

    def configure(self, options):
        tail = options.get("tail", 32)
        if options.keys() - {"tail"} or type(tail) is not int or tail < 1:
            raise ValueError("weighted-mean accepts a positive integer tail")
        self.tail = tail

    def __call__(self, hidden, mask, lengths, packed): ...


COMPONENTS = {"weighted-mean": WeightedMean}
```

`configure` 拿到的是选项的**深拷贝**，且框架会先 `copy` 组件实例再配置——所以多次装配不会互相污染。

### supports_packed 的含义

置 `True` 表示你的读出能正确处理共享前缀训练：同一材料被多道题共用一段前缀 token，`packed` 参数会带上分组与偏移信息，你要据此把每题的特征取对。内置的 `question-last` 和 `question-mean` 均支持。逐候选读出**永远不支持** packed（框架强制 `supports_packed and not reads_candidates`）。

---

## 评分头

### 工厂接口

评分头组件是**工厂**，不是 `nn.Module`。它负责校验选项并构建模块；权重由构建出的模块持有。

| 成员 | 必需 | 说明 |
| --- | --- | --- |
| `interface_version = 1` | 是 | |
| `validate(options)` | 是 | 校验选项，非法就抛 `ValueError` |
| `build(input_size, output_size, options)` | 是 | 返回 `nn.Module` |
| `candidate_only` | 否 | `True` 表示只能给逐候选特征打分 |
| `score_candidates(module, features)` | 条件 | `candidate_only=True` 时**必须**实现 |
| `output_rows(label_count)` | 否 | 覆盖输出行数，默认等于 `label_count` |
| `supports_token_initialization` | 否 | `True` 才允许 `initialization: token` |

`input_size` 是主干 `hidden_size`；`output_size` 是答案行总数。构建出的模块会被 `.to(device, dtype=torch.float32)`——**评分头始终用 fp32**，即使主干是 bf16。

### 最小例子

```python
class TanhHead:
    interface_version = 1

    def validate(self, options):
        width = options.get("width", 32)
        if options.keys() - {"width"} or type(width) is not int or width < 1:
            raise ValueError("example-tanh accepts a positive integer width")

    def build(self, input_size, output_size, options):
        from torch import nn

        width = options.get("width", 32)
        return nn.Sequential(
            nn.Linear(input_size, width), nn.Tanh(), nn.Linear(width, output_size)
        )


COMPONENTS = {"example-tanh": TanhHead}
```

### 逐候选评分头

逐候选特征的形状是 `(batch, candidates, hidden)`，而普通 `nn.Module` 期望 `(batch, hidden)`。所以逐候选头要自己定义怎么把模块作用到每个候选上：

```python
class SharedRowHead:
    interface_version = 1
    candidate_only = True

    def validate(self, options):
        if options:
            raise ValueError("shared-row takes no options")

    def output_rows(self, label_count):
        return 1  # 所有候选共享一行权重

    def build(self, input_size, output_size, options):
        from torch import nn

        return nn.Linear(input_size, 1)

    def score_candidates(self, module, features):
        return module(features).squeeze(-1)


COMPONENTS = {"shared-row": SharedRowHead}
```

`output_rows` 返回 `1` 是关键：它告诉框架评分头只需要一行权重，而不是每个答案位置一行。内置 `candidate-linear` 就是这个模式；`linear` 则按位置用独立行。

需要有效选项数量的头可声明 `uses_option_counts = True`。整题模块接收 `forward(features, counts=None)`，逐候选工厂接收 `score_candidates(module, features, counts=None)`。counts 张量位于评分设备上，每题一个整数，范围从 1 到可用等级数或候选列数。只有当每一行的所有列都有效时才能传入 `None`。同一家族的多个头可以在同一 Python 文件的 `COMPONENTS` 字典中分别注册公开名。

对输出行排列有要求的评分头可实现 `validate_rows(rows)`。它接收按题型划分的输出行号，每种题型的行号按答案代号排序。遇到不兼容的映射时抛出 `ValueError`。组装配方和重载导出模型时都会检查。

### token 初始化

想支持从主干词嵌入初始化，必须同时满足：

- 工厂声明 `supports_token_initialization = True`
- `build` 返回的**恰好是** `torch.nn.Linear`（不能是 `Sequential` 包着的）

框架会把答案代号对应的嵌入行拷进 `head.weight`，并把 bias 清零。代号必须能单 token 化，否则准备阶段就报错。

---

## 三种扩展方式

### 一、组件目录中的单文件

将 Python 文件放在对应类别目录下，在 `COMPONENTS` 中声明公开名。Jinja 模板和 JSON 也放入对应目录，并声明 `name`。

```yaml
# 在 recipes/example/model.yaml 中会自动发现 recipes/example/components。
template: independent
head:
  name: example-tanh
  options:
    width: 64
```

### 二、组件目录中的 Python 包

把相关源码和资源收在同一个包内，并在入口汇总 `COMPONENTS`。

```text
components/heads/custom/
├── __init__.py          # COMPONENTS = {"my-head": MyHead}
└── layers.py
```

模型 YAML 中使用 `head: my-head`。

### 三、entry point（已安装包）

要跨项目复用、要版本管理，就做成 pip 包。两个 entry point 组：

| 组名 | 组件类别 |
| --- | --- |
| `puzuo.heads` | 评分头 |
| `puzuo.readouts` | 读出 |

`pyproject.toml`：

```toml
[project]
name = "my-puzuo-components"
version = "0.1.0"
dependencies = ["puzuo"]

[project.entry-points."puzuo.heads"]
my-head = "my_puzuo_components.heads:MyHead"

[project.entry-points."puzuo.readouts"]
my-readout = "my_puzuo_components.readouts:MyReadout"
```

装好后引用：

```yaml
head: my-head
```

规则：

- entry point 指向的类会被**实例化**（`load()()`），所以要有无参构造
- 实例的 `interface_version` 必须匹配，否则报错
- 同名 entry point 装了多个包会报 `multiple installed Puzuo heads extensions are named ...`
- 模板和标签表通过组件目录中的公开名选择

`puzuo check` 的 `extensions` 字段会显示每个外部组件的来源：本地路径，或 entry point 名 + 包名 + 版本。产物指纹里也会记下这些信息。

---

## 项目组件目录与版本同步

### 为什么使用项目组件目录

内置组件随 puzuo 版本走。你改了内置组件，升级 puzuo 就会覆盖你的修改。所以推荐：

```bash
puzuo components new head my-head
puzuo components check --dir ./components
```

在 `recipes/example/model.yaml` 中设置 `components: ../../components` 和 `head: my-head`，即可引用生成的评分头。组件目录的相对路径以 `model.yaml` 所在目录为准。运行 `puzuo check recipes/example/model.yaml`，核对组件组合和来源。在自己的仓库中，可以把项目组件目录和配方一起纳入版本管理，供团队共用。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="../../.github/assets/zh-CN/puzuo-extension.svg#still">
  <img src="../../.github/assets/zh-CN/puzuo-extension.svg" alt="my_head.py 在 COMPONENTS 中以 my-head 的名称公开 MyHead，model.yaml 再从项目组件目录按名称引用" width="100%">
</picture>

### components.yaml 基线

需要整套内置组件的受管副本时，先在项目根目录运行 `puzuo components init`，再添加自定义组件。该命令建立下方同步流程使用的基线。只写本地扩展时，直接用 `components new` 即可。

`components.yaml` 的 `components` 以 `group/name` 为键，`source` 记录源码相对路径。`files` 记录源码和配套文件的 SHA-256。同一份源码可以提供多个公开名，也可以包含多个配套文件。

### 同步流程

```bash
# 1. 升级 puzuo 后先看差异
puzuo components status --dir ./components

# 2. 有冲突就看清内容
puzuo components status --diff --dir ./components

# 3. 合并（只动没改过的文件）
puzuo components update --dir ./components

# 4. 确认组件仍然合法
puzuo components check --dir ./components

# 5. 确认配方仍然兼容
puzuo check ./recipes/order-review/model.yaml
```

`update` 的合并策略见 [命令说明书](commands.md#components--管理组件目录)。核心承诺：**你改过的文件永远不会被自动覆盖**，冲突文件原样保留等你处理。

### 重命名识别

本地移动源码后，`status` 按公开名报告 `renamed-local`，并显示新旧位置。上游也修改了该组件时，更新会报告冲突并保留本地文件。上游移动源码时，只有原组件未改动且目标可用，`update` 才会安装新文件并移除旧文件。

### 清理上游删掉的文件

```bash
puzuo components update --dir ./components --prune
```

只删「内置组件已移除**且**本地未修改」的副本。你改过的、你新增的，一律不动。

---

## 接口版本

产物为以下五个运行阶段分别记录接口版本。表中的 `tasks` 和 `backbones` 对应核心代码。

| 组 | 版本 |
| --- | --- |
| `backbones` | 1 |
| `heads` | 1 |
| `readouts` | 1 |
| `tasks` | 1 |
| `templates` | 1 |

版本号写进产物记录。加载旧产物时会校验版本是否仍受支持，不匹配就拒绝加载而不是勉强跑——避免用一个语义已经变了的组件去解释旧权重。

这意味着：**接口版本变更是破坏性的**。升级 puzuo 后若报接口版本不匹配，需要按新接口改组件并重新训练，不能直接复用旧产物。

---

## 相关文档

- 内置组件各自的可配选项 → [配置参考](reference.md)
- `components` 全部子命令 → [命令说明书](commands.md#components--管理组件目录)
- 组件源码如何被指纹化 → [产物与部署](artifacts.md)
