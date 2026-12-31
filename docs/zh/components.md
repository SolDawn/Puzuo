# 组件与扩展

[文档目录](README.md) · [配方库](../../recipes/README.md) · [组件索引](catalog.md) · [配置](reference.md) · [命令](commands.md) · [English](../en/components.md)

铺作的可组合性是怎么实现的，以及怎么往里加你自己的东西。

选组件时，先运行 `puzuo components show candidate-last` 查看用途和限制，再用 `puzuo components compatible --readout candidate-last --backbone qwen3` 筛选组合。为自定义评分头写一行类文档字符串，组件清单就能展示其用途。静态发现支持直接声明的类、同文件单继承和字面量能力声明。动态工厂或导入的基类需要用 `puzuo components check` 在可信项目中验证。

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
- [定义项目组件](#定义项目组件)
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

`puzuo check` 汇总所选组件的 `provides`，再检查各组件的 `requires`。缺少能力时，检查报告列出冲突原因、相关字段和缺失能力。

新增组件时，请写明输入和输出形状、适用任务及限制。把可静态判断的依赖写入声明，方便零件库在加载权重前解释不可选原因。至少测试一组兼容搭配和一组冲突搭配。对声明能判定的冲突，核对组件查询和完整检查给出的原因，并确认检查前后配方内容一致。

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

自定义组件可以声明**自己的**能力名，用来表达自己的额外前提。例如一个需要特殊主干支持的评分头：

```python
class MyHead:
    interface_version = 1
    requires = {"mycompany.rotary_variant"}
```

配套的主干适配器声明 `provides = {"mycompany.rotary_variant"}`，两者就能配对；配错了 `check` 会明确指出缺哪个能力。

**限制**：自定义组件的 `provides` 里不能出现以 `backbone.`、`task.`、`template.`、`readout.`、`head.` 开头的能力名——这些是内置语义，保留给框架自己声明。违反会报：

```
head 'my-head' declares reserved capabilities: head.option_scores
```


---

## 组件目录的布局与解析

项目组件和官方实现使用同一套接口。下图展示其中三个目录，其余类别见[完整清单](platform.md)。

### 目录结构

需要受管副本时可以运行 `puzuo components init`，也可以直接创建所需子目录。

```
components/
├── heads/                # .py    评分头
│   ├── linear.py             # linear, candidate-linear
│   ├── mlp.py                # mlp, candidate-mlp, candidate-set
│   ├── cosine.py
│   ├── mixture.py            # gated-mixture
│   └── ordinal.py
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
| `heads` | `.py` | 按 **`COMPONENTS` 里的公开名** |

组件短名来自声明，移动文件时保留该声明即可继续使用原配置。每个类别内的公开名须唯一。模板开头写法如下。

```jinja
{# puzuo
name: independent
-#}
```

### Python 组件的声明规则

扩展作者从 `puzuo.api` 导入可选的评分头类型协议。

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

### 项目根目录

从配方目录向上查找最近的 Git 仓库或 `pyproject.toml`，再尝试包含 `recipes/` 的上级目录。平铺项目使用配方目录。项目 `components/` 与内置组件共同参与解析。重名时可用 `sources` 指定来源。安装包组件需显式选择。

---

## backbone 适配器

铺作读取权重目录的 `config.json`，按 `model_type` 查找已注册的适配器。支持的架构及注意力模式见[权重列表](reference.md#支持的权重)。Qwen3.5 和 Gemma 3 的适配器可以从对应权重加载文本部分。配方填写 `backbone.path`，并可按需要设置 `backbone.attention`。

每个适配器在代码中声明 LoRA 目标层、支持的 attention 模式及共享前缀的条件。Qwen2 为 `blocks` 提供 FlashAttention 后端。Qwen3.5 适配器处理线性注意力层的递推状态，在 `prefix` 和 `blocks` 下支持共享前缀。

用 `puzuo components new backbone orchard` 创建适配器，声明 `model_types` 和目标模块。多个适配器匹配时用 `backbone.adapter` 指定。同一份代码可以在[独立包](../../examples/component-pack/README.md)中发布。

内置主干按模型家族存放在 [components/backbones](../../components/backbones/)。标准解码器可参考 [Qwen3](../../components/backbones/qwen3.py)，滑动窗口可参考 [Mistral](../../components/backbones/mistral.py)，编码器可参考 [BERT](../../components/backbones/bert.py)。需要辅助模块时，按 [Qwen3.5](../../components/backbones/qwen3_5/) 的布局使用包和相对导入。一个家族可以注册多个 `model_type`，例如 `gemma3` 和 `gemma3_text` 共用一个实现。

项目内适配从 `puzuo.plugins` 导入基类，在 `components/backbones/` 声明字面量 `COMPONENTS` 映射即可。运行 `puzuo components test backbone orchard --weights /path/to/weights` 验证。仅当要随框架分发时才需同步更新 `puzuo/core/component_manifest.py` 和 `pyproject.toml` 的打包清单。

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

## 模板

模板使用下列 Jinja 变量。文件头声明组件名称，可以附带 `syntax: jinja`。取分锚点和分隔符写在 `model.yaml` 的 `prompt` 下面。

```yaml
template: independent
prompt:
  score_anchor: "<|fim_suffix|>"
  material_separator: "<material_end>"
  binary_text:
    "false": "Incorrect"
    "true": "Correct"
```

```jinja
{# puzuo
name: independent
syntax: jinja
-#}
{{ input.material }}
{{ markers.material_separator }}
{{ question.text }}
{% for option in options %}
{{ option.label }}. {{ option.text }}{{ option.end }}
{% endfor %}
{% if question_last %}{{ question.anchor }}{% endif %}
```

| 变量 | 内容 |
| --- | --- |
| `input.material` | 两种布局都使用的材料文本 |
| `question.text`、`question.anchor` | 已格式化的题目文本和取分占位符 |
| `options` | 按展示顺序排列，包含 `key`、`label`、`text` 和 `end`。候选读出将 `end` 放在每个选项文字之后 |
| `questions` | 联合布局的题目列表。每题包含 `id`、`text`、`options` 和 `anchor` |
| `candidate.text`、`binary_text` | 逐候选视图的候选文本与 false/true 展示文案 |
| `model_type`、`question_last`、`markers.material_separator` | 主干类型、是否在最后一个 token 取分，以及材料分隔符 |

联合布局为每道题放一次取分占位符。使用 `question-last` 时把它放在提示词最末尾。只有实际使用锚点的读出才要求分词器将其编码为单个 token。只有 `prefix` 和 `blocks` 要求材料分隔符恰好出现一次。其他组合可以省略对应配置，保留内置模板的默认文字，也可以显式设为 null，让未使用的占位符不输出文字。`prompt.chat_system` 控制是否在渲染后应用主干分词器的聊天模板，可填系统文本、主干类型映射或 null。开训前可用 `puzuo check` 查看实际 token 位置。

部署包把模板单独保存为 `prompt.jinja`，在 `decision_config.json` 里记录解析后的标记和聊天设置。

## 读出

在 `model.yaml` 中用 `readout` 选择注册的实现。

| 名称 | 交给评分头的特征 |
| --- | --- |
| `question-mean` | 独立题目中有效 token 的平均向量 |
| `question-last` | 独立题目中最后一个取分 token 的向量 |
| `candidate-last` | 每个候选选项末尾的向量 |
| `question-anchor` | 联合提示词中每道题的锚点向量 |

`question-mean` 和 `question-last` 支持共享前缀训练。用 `puzuo components new readout pooling` 创建项目读出，按[接口](../../puzuo/plugins.py)实现并验证支持的布局。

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

## 定义项目组件

### 一、组件目录中的单文件

将 Python 文件放在对应类别目录下，在 `COMPONENTS` 中声明公开名。Jinja 模板和 JSON 也放入对应目录，并声明 `name`。

```yaml
# 选择 components/heads/example_tanh.py 声明的评分头。
template: independent
head:
  name: example-tanh
  options:
    width: 64
```

源码检出中附带这个评分头文件 `components/heads/example_tanh.py`。发行 wheel 不包含它；在已安装的版本中使用时，请把该文件复制到项目的 `components/heads/` 目录。

### 二、组件目录中的 Python 包

把相关源码和资源收在同一个包内，并在入口汇总 `COMPONENTS`。

```text
components/heads/custom/
├── __init__.py          # COMPONENTS = {"my-head": MyHead}
└── layers.py
```

模型 YAML 中使用 `head: my-head`。

`puzuo check` 会在 `component_sources` 中显示选中的文件。

---

## 项目组件目录与版本同步

### 为什么使用项目组件目录

项目里的评分头使用同一套注册和接口。可以直接改 `components/heads/linear.py`，配方继续写 `head: linear`，也可以在这个目录里注册新名字。把项目组件提交到 Git，安装包升级时就能保留这些修改。

```bash
puzuo components new head my-head
puzuo components check
```

在 `recipes/example/model.yaml` 里写 `head: my-head`，再运行 `puzuo check recipes/example/model.yaml` 核对组件。将根目录的 `components/` 和配方一起纳入版本管理，就能和团队共享。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="../../.github/assets/zh-CN/puzuo-extension.svg#still">
  <img src="../../.github/assets/zh-CN/puzuo-extension.svg" alt="my_head.py 在 COMPONENTS 中以 my-head 的名称公开 MyHead，model.yaml 再从项目组件目录按名称引用" width="100%">
</picture>

### components.yaml 基线

需要整套内置组件的受管副本时，先在项目根目录运行 `puzuo components init`，再添加自定义组件。该命令建立下方同步流程使用的基线。目录尚未创建时，首次运行 `components new` 也会初始化整套组件。

`components.yaml` 的 `components` 以 `group/name` 为键，`source` 记录源码相对路径。`files` 记录源码和配套文件的 SHA-256。同一份源码可以提供多个公开名，也可以包含多个配套文件。

### 同步流程

```bash
# 1. 升级 puzuo 后先看差异
puzuo components status

# 2. 有冲突就看清内容
puzuo components status --diff

# 3. 合并（只动没改过的文件）
puzuo components update

# 4. 确认组件仍然合法
puzuo components check

# 5. 确认配方仍然兼容
puzuo check ./recipes/review/model.yaml
```

`update` 的合并策略见 [命令说明书](commands.md#components--管理组件目录)。核心承诺：**你改过的文件永远不会被自动覆盖**，冲突文件原样保留等你处理。

### 重命名识别

本地移动源码后，`status` 按公开名报告 `renamed-local`，并显示新旧位置。上游也修改了该组件时，更新会报告冲突并保留本地文件。上游移动源码时，只有原组件未改动且目标可用，`update` 才会安装新文件并移除旧文件。

### 清理上游删掉的文件

```bash
puzuo components update --prune
```

只删「内置组件已移除**且**本地未修改」的副本。你改过的、你新增的，一律不动。

---

## 接口版本

31 类组件均使用接口版本 1。完整清单见 [kinds.py](../../puzuo/core/kinds.py)。Python 组件声明 `interface_version = 1`。

版本号写进产物记录。加载旧产物时会校验版本是否仍受支持，不匹配就拒绝加载而不是勉强跑——避免用一个语义已经变了的组件去解释旧权重。

这意味着：**接口版本变更是破坏性的**。升级 puzuo 后若报接口版本不匹配，需要按新接口改组件并重新训练，不能直接复用旧产物。

---

## 相关文档

- 内置组件各自的可配选项 → [配置参考](reference.md)
- `components` 全部子命令 → [命令说明书](commands.md#components--管理组件目录)
- 组件源码如何被指纹化 → [产物与部署](artifacts.md)

## 开发导出插件

把[可运行的 TorchScript 示例](../../examples/exporter/components/exporters/traced.py)复制到项目根目录的 `components/exporters/traced.py`。保留模块底部的 `COMPONENTS` 注册表，类声明 `interface_version = 1`。目录扫描会读取字面量声明，实际选择和导出会执行 Python 代码。只安装可信插件。

```bash
mkdir -p components/exporters
cp examples/exporter/components/exporters/traced.py components/exporters/
puzuo components show exporters/traced
puzuo export outputs/review/v1 --format traced --format-options '{"freeze":true}' --verify --bundle
```

示例适用于因果注意力的独立问题分类。用基础配方训练后，显式选择格式会写到 `outputs/review/v1/export-traced/`。其中的 `traced/classifier.pt` 可用 `torch.jit.load` 读取。发布时一起保留原生模型。要在训练前选中插件，在配方中写 `export: {format: {name: traced, freeze: true}, verify: true}`。Python 可用 `api.export(run, format="traced", format_options={"freeze": True}, verify=True)`。

### 选择导出接口

| `export_kind` | 必需方法 | 适用场景 |
| --- | --- | --- |
| `native`（默认） | `save(save_merged, arguments, options)` | 调用 `save_merged(**arguments)`，在原生包上调整分片或添加附件。保留已有 v1 接口 |
| `portable` | `convert(context, options)` | 读取 `context.native`，把独立格式写到已创建的 `context.output` 子目录。开启验收时还须实现 `load_logits` |
| `checkpoint` | `save_checkpoint(context, options)` | 从 `context.checkpoint` 保存独立的检查点文件，插件需创建 `context.output`。不支持回读验收、样例、权重平均和量化 |

- 在类上声明 `parameters`，框架按类型、范围、必填项及默认值校验选项。可选的 `validate(options)` 做跨参数检查，`validate_plan(spec, training, options)` 检查结构，`preflight(definition, options)` 在加载权重前检查依赖。冲突时抛出带字段和修改建议的 `ValueError`。工作台仅根据静态声明预筛选，运行时仍会检查。
- 从 `puzuo.plugins` 导入 `ExportContext` 查看字段。设置 `classifier = True` 后可用 `context.classifier()` 获取 [HF/ONNX 支持范围](training-export.md#选择可移植格式)内的 CPU 推理模块，按其 `inputs` 顺序传张量。自行转换其他网络时，读取原生包实现转换逻辑。
- `load_logits(folder, options)` 从新写出的独立目录加载，返回一个接受关键字张量的函数。输入与上述张量协议相同，输出为 CPU 上有限的浮点 logits，形状为 [问题数, 全部答案行数]。框架负责按题切片、校准、指标比较、生成清单和发布。模型不满足此协议时请勿声明支持验收。转换、回读或阈值检查失败时取消发布。
- 训练选择的实现和选项随版本保存。覆盖同名参数时沿用快照，显式指定其他格式时从当前项目解析。只写暂存目录，避免符号链接。请使用 [组件包](../../examples/component-pack/README.md)分发插件。
