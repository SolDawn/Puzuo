# 命令说明书

[文档目录](README.md) · [配方库](../../recipes/README.md) · [组件索引](catalog.md) · [配置](reference.md) · [English](../en/commands.md)

这里列出常用命令、参数和输出。运行 `puzuo --help` 查看完整命令列表，用 `puzuo export --help` 查看单条命令的选项。

---

## 目录

- [通用约定](#通用约定)
- [命令总览](#命令总览)
- [`init` · 交互式生成配方](#init--交互式生成配方)
- [`components` · 管理组件目录](#components--管理组件目录)
- [`inspect` · 体检原始数据](#inspect--体检原始数据)
- [`plan` · 查看执行计划](#plan--查看执行计划)
- [`check` · 校验配方并预览提示词](#check--校验配方并预览提示词)
- [`analyze` · `profile` · `tune`](#analyze--profile--tune)
- [`train` · 训练](#train--训练)
- [`runs`](#runs)
- [`cache`](#cache)
- [`evaluate` · 评测与温度校准](#evaluate--评测与温度校准)
- [`export` · 导出与验收](#export--导出与验收)
- [`infer` · 本地推理](#infer--本地推理)
- [退出码与错误约定](#退出码与错误约定)

---

## 通用约定

### 安装

在仓库根目录安装一次，即可使用全部命令。

```bash
pip install -e .
```

开发 Puzuo 时使用 `pip install -e '.[dev]'`，一并安装构建和代码检查工具。

### 路径规则

- `check` 和 `train` 可以接收配方文件，也可以接收目录。传目录会选择其中的 `model.yaml`，选择同一目录下的其他配方时传文件名。
- `model.yaml` 内的相对路径以**模型目录**为基准
- 命令行的相对路径以**当前工作目录**为基准
- `--output`、`--predictions` 和 `components init` 的目标路径**必须不存在**，不会覆盖已有内容

### `--json` 与标准流

`check --json` 把人类可读的过程信息写到 **stderr**，把机器可读报告写到 **stdout**。所以可以安全地重定向：

```bash
puzuo check ./recipes/review/model.yaml --json > report.json
```

交互终端中的 `evaluate` 显示指标表。使用 `--json`、管道或重定向时，stdout 输出完整 JSON。`inspect` 和 `infer` 始终输出 JSON。`inspect` 和 `evaluate` 可用 `--output FILE` 保存报告。设置环境变量 `NO_COLOR=1` 可关闭终端配色。

### Windows PowerShell

续行符是反引号 `` ` ``，不是反斜杠。本手册示例统一用 bash 写法，PowerShell 下请把 `\` 换成 `` ` ``，或干脆写成一行。设置环境变量用 `$env:HF_HUB_OFFLINE="1"`。

---

## 命令总览

| 命令 | 一句话 | 需要权重 | 需要 GPU |
| --- | --- | --- | --- |
| `init` | 按数据和主干筛选组件，检查后生成配方 | 是 | 否 |
| `components` | 浏览、校验、同步、新建组件目录 | 否 | 否 |
| `extract-embeddings` | [从本地 safetensors 单独提取词嵌入和分词器](networks.md) | 是 | 否 |
| `inspect` | 统计原始 JSONL 的标签分布与重复 | 否 | 否 |
| `data` | 查看、渲染、拆分和转换数据集 | 否 | 否 |
| `plan` | 解析组件、参数和执行路径 | 配置和分词器 | 否 |
| `analyze` | 分析数据、参数、张量形状和资源需求 | 本地配置和分词器 | 否 |
| `config` | 解析、比较配方或查看 Schema | 否 | 否 |
| `profile`、`tune` | 试跑并比较训练参数 | 是 | 建议 |
| `doctor` | 检查运行环境、设备、组件和存储 | 否 | 否 |
| `check` | 校验组件兼容性，预览真实提示词与取分位置 | 是 | 否 |
| `train` | 训练配方选定的参数 | 是 | 建议 |
| `runs list/show` | 查找运行版本、查看已保存的产物 | 否 | 否 |
| `runs tag/compare/report` | 注释、比较版本和导出报告 | 否 | 否 |
| `sweep` | 预检与调度组合实验，生成排行榜 | 执行时需要 | 可选 |
| `dashboard` | 启动 Web 工作台 | 仅训练与推理等操作需要 | 可选 |
| `models` | 注册、查看本地版本化部署副本 | 否（使用导出目录） | 否 |
| `serve` | 提供带动态批处理的本地推理服务 | 否（使用导出目录） | 否 |
| `errors` | 筛选预测并对比多个模型的错例 | 否 | 否 |
| `cache size/prune` | 统计和清理本机缓存 | 否 | 否 |
| `evaluate` | 算指标、拟合温度、导出预测 | 是 | 建议 |
| `export` | 导出模型或适配器，可选验收和打包 | 是 | 否 |
| `infer` | 用合并模型跑一条请求 | 否（用合并目录） | 否 |

首次使用时，按[快速开始](../../README.zh-CN.md#快速开始)下载权重，直接使用仓库里的 `recipes/example/model.yaml`。以下命令按顺序在仓库根目录执行。

```
check → train → evaluate → export → infer
```

需要统计标签时用 `inspect`，需要评测检查点时用 `evaluate`。训练会自动准备数据。`data`、`config`、`doctor`、`models` 和 `serve` 的用法见[平台与部署](platform.md)。

---

## `init` · 交互式生成配方

```bash
puzuo init
# 也可以指定存放配方的目录
puzuo init recipes/review
puzuo train recipes/review/model.yaml
```

1. 选择配方目录，默认是 `recipes/my-model`。目录名用作模型名，已有的 `model.yaml` 不会被覆盖。
2. 选择 `weights/` 下的主干，或输入本地权重目录。准备好配置、分词器和未量化权重。向导不会下载模型。向导会检查分词器的聊天模板、取分标记和词元位置支持，并在 `Unavailable` 中说明哪些选项不可用。
3. 输入训练 JSONL，可选填验证 JSONL。输入路径相对于当前工作目录，保存时会转换成相对于配方目录的路径。
4. 向导读取所有分片的题型和最大选项数，再按顺序筛选模板、读出、评分头、注意力模式和答案代号。题型可以扩充，必须覆盖数据中已有的题型。每步都列出可选项和不可选项。不可选项旁会说明原因，不能通过编号或名称选中。即使只有一个可选项，也要按 Enter 确认。
5. 核对 YAML 和组件目录，输入 `y` 执行与 `puzuo check` 相同的训练前检查。检查会执行选中的 Python 组件，请只使用可信项目。通过后才会保存配方，默认训练一个 epoch。检查失败可以返回修改。

在交互终端用 ↑ ↓ 选择、Enter 确认、Tab 补全路径，也可以输入编号或组件名。输入 `b` 回到上一次手动选择，输入 `q` 取消。最终确认时直接按 Enter 会取消。交互信息写入 stderr，成功后 stdout 只输出生成文件的绝对路径。

例如，纯 `choice` 数据搭配 `independent` 和 `candidate-last` 时，可以选择 `linear`、`candidate-linear`、`candidate-mlp` 或 `candidate-set`。`mlp` 会列在 `Unavailable` 下，因为它需要每道题一个向量。下一步只有 `causal` 可选。如果验证集还含有 `score`，向导会在读出这一步说明为什么不能选 `candidate-last`。

可选组件来自配方所在项目，无法静态解析的具名组件会列在不可选项中。用 `puzuo components check` 排查缺失项。`puzuo components init` 用于复制组件目录，创建配方时无需先运行它。

---

## `components` · 管理组件目录

这组离线命令用于管理 31 类组件。

```bash
puzuo components --help
puzuo components packs --json
puzuo components docs --lang zh
puzuo config schema > model.schema.json
puzuo doctor --verify-cache
```

### 共享独立零件包

`puzuo components pack examples/component-pack --output dist` 构建 wheel。`puzuo components inspect 包路径.whl --json` 在导入插件代码前检查接口、版本与依赖并生成来源锁定配置。使用 `puzuo components install 包路径.whl --sha256 可信摘要` 在当前环境离线安装。详见[打包与验证示例](../../examples/component-pack/README.md)。

### 项目根目录

组件命令统一使用项目根目录的 `components/`。目录尚不存在时，`list`、`show`、`compatible` 和 `check` 查看内置组件，`new` 会先初始化整套组件。[目录查找规则](components.md#项目根目录)

`list` 和 `check` 把实际查询的目录输出到 stderr，`--json` 的结果写入 stdout。

### `components list`

`components list --json` 列出来源、参数、能力和可用状态。可用 `--kind backbones`、`--kind tasks`、`--kind losses` 等筛选。

```bash
puzuo components list --kind backbones
puzuo components list --kind heads --json
```

| 参数 | 说明 |
| --- | --- |
| `--kind` | 组件分组名，如 `heads`、`losses`、`backbones`。详见 `puzuo components list --help` |
| `--json` | 输出 JSON 数组 |

清单按分组展示注册名、用途和可用的接口版本与文件路径。解析失败的文件显示为 `[invalid]` 并附错误原因。

### `components show` · `components compatible`

```bash
puzuo components show candidate-last
puzuo components show heads/ordinal --json
puzuo components compatible --readout candidate-last --backbone qwen3
puzuo components compatible --layout joint --type choice --type score
puzuo components compatible --shared-prefix --attention prefix --json
```

用 `show NAME` 查看组件用途、限制、可选搭配和一份 YAML 片段。多个分组有同名组件时，使用 `show heads/linear` 或 `show linear --kind heads`。

用 `compatible` 固定一个或多个条件。`--json` 输出中，`compatible` 列出可选项，`unavailable` 按类别和名称列出未选层的限制原因。每个候选项都能与当前条件组成至少一套完整搭配。继续添加条件可缩小选择范围。例如，`candidate-last` 支持 `linear` 和 `candidate-linear`。前者为不同候选位置分别学习权重，后者让所有候选共享权重。

| 参数 | 含义 |
| --- | --- |
| `--readout`、`--head`、`--template`、`--labels` | 对应分组的注册名 |
| `--type` | 重复指定时要求同时支持这些题型 |
| `--backbone` | 主干的 `model_type`。实际配方通过 `backbone.path` 选择权重 |
| `--layout`、`--attention` | 固定 `question_layout` 和 `backbone.attention` |
| `--shared-prefix` | 只保留支持共享前缀训练的搭配 |
| `--json` | 输出机器可读报告 |

没有可用组合时退出码为 `2`。`conflicts` 列出冲突原因，`diagnostics` 给出冲突码、相关字段和缺失能力。有匹配时，`example` 展示一组满足约束的搭配。

这两个命令只做静态筛选。它们不加载模型、不执行项目 Python 代码。无法静态确认的实现会列在 `issues` 中。合并示例时保留原配方的权重、数据路径和其他设置，再用 `puzuo check MODEL.yaml` 验证实际权重、分词器、选项和数据。

### `components check`

```bash
puzuo components check --json
```

不需要权重，逐个导入并校验组件的接口版本、`COMPONENTS` 声明、名称唯一性、选项校验函数。输出 `Checked N components` 或 `Checked N/M components; K failed`。JSON 的 `issues` 记录校验错误。

检查只涉及组件声明和接口。特定权重的取分锚点、注意力和评分头搭配需用 `puzuo check` 检查配方。

### `components init`

```bash
puzuo components init
```

把随包内置组件整份复制到新目录，并写入 `components.yaml` 基线，记录组件公开名、源码位置、文件 SHA-256 和来源版本。目标目录必须不存在。项目中的配方会自动发现这个目录。

### `components status`

加 `--diff` 可查看具体文件差异。

```bash
puzuo components status --json
```

三方对比：**本地当前内容** vs **本地基线** vs **当前随包内置组件**。输出：

```
Component directory: /path/to/components
Recorded release: 1.0.0
Bundled release: 1.0.0
renamed-local        heads/old.py -> heads/new.py (my-head)
modified-locally     heads/mlp.py
removed-in-bundle    heads/legacy.py
```

状态含义：

| 状态 | 含义 |
| --- | --- |
| `up-to-date` | 三方一致 |
| `modified-locally` | 你改过 |
| `deleted-locally` | 你删了 |
| `added-locally` | 你新增的 |
| `removed-upstream`（显示为 `removed-in-bundle`） | 新版内置组件删掉了它，本地还留着 |
| `renamed-local` | 文件改了名，但公开组件名没变，按重命名识别 |

### `components update`

```bash
puzuo components update
puzuo components update --prune
```

| 参数 | 说明 |
| --- | --- |
| `--prune` | 删除「内置组件已移除、且本地未修改」的副本 |

合并策略——**只动没改过的文件**：

| 情况 | 动作 |
| --- | --- |
| 内置新增文件 | `added` 复制进来 |
| 本地未改、内置有更新 | `updated` 覆盖 |
| 本地改过 | `modified-locally` **保留你的版本** |
| 本地删过 | `deleted-locally` **不恢复** |
| 内置删了、本地未改 | 默认 `removed-upstream` 留着；加 `--prune` 才 `pruned` |
| 两边都改了同一文件 | `conflict` **原样不动**，需人工处理 |

上游移动同名组件时，`update` 在替换文件全部就位后移除原路径。新位置冲突或原组件有本地改动时保留原组件。

### `components new`

```bash
puzuo components new head my-tanh
```

| 参数 | 说明 |
| --- | --- |
| `name` | 新组件的**公开名称** |

各 kind 的起始样板：

| kind | 拷贝自 | 说明 |
| --- | --- | --- |
| `head` | `starters/head.py.jinja` | 线性评分头 |
| `template` | `templates/independent/independent.jinja` / `templates/joint/joint.jinja` | Jinja 模板 |
| `labels` | `labels/standard.json` | 答案代号表 |

命令会显示创建的文件路径和对应的 `model.yaml` 写法。

在项目根目录运行 `puzuo components new template my-prompt`，再在 `recipes/review/model.yaml` 中填写 `template: my-prompt`。只添加一个模板可以直接运行这个命令。

创建联合模板用 `puzuo components new template my-joint --layout joint`，文件位于 `components/templates/joint/my-joint.jinja`。在模型配方中设置 `question_layout: joint` 和 `template: my-joint` 即可选用。

---

## `inspect` · 体检原始数据

```bash
puzuo inspect ./recipes/review --output reports/data.json
puzuo inspect --train data/order/train.jsonl --validation data/order/validation.jsonl
```

| 参数 | 说明 |
| --- | --- |
| `model` | 模型目录，从中读取分片路径与题型设置 |
| `--output` | 将 JSON 报告保存到新文件。使用 `model` 时也记录配方与组件目录路径 |
| `--train` / `--validation` / `--calibration` / `--test` | 直接指定 JSONL；会覆盖 `model` 里对应分片 |

至少要有一个分片，否则报错。给了 `model` 时会按你配置的题型和选项上限做严格校验；不给 `model` 时用内置默认题型。

输出 JSON：

```json
{
  "splits": {
    "train": {
      "path": "/abs/data/order/train.jsonl",
      "records": 1200,
      "questions": 1200,
      "unique_materials": 1180,
      "material_chars": {"min": 40, "p50": 320, "p95": 980, "max": 2100},
      "stages": {"intake": 800, "audit": 400},
      "by_task": {
        "choice": {
          "count": 1200,
          "accepted_labels": {"review": 700, "process": 400, "return": 100},
          "accepted_positions": {"3": 700, "1": 400, "2": 100},
          "option_counts": {"3": 1200}
        }
      },
      "duplicate_records": {"count": 0, "examples": []},
      "repeated_questions": {"count": 2, "examples": []},
      "conflicting_targets": {"count": 1, "examples": [{"first": {"line": 12, "question_id": "x"}, "repeated": {"line": 88, "question_id": "x"}}]}
    }
  },
  "overlap": {
    "train/validation": {
      "materials": {"count": 0, "examples": []},
      "questions": {"count": 0, "examples": []}
    }
  }
}
```

怎么读这份报告：

| 字段 | 看什么 |
| --- | --- |
| `accepted_labels` | 标签是否极度不均衡。某一类只有个位数就别指望学会 |
| `accepted_positions` | 正确答案是否总落在同一个位置。若是，模型会学到「猜位置」，开 `data.shuffle_choice` |
| `option_counts` | 选项数分布，可与所选标签表的代号数量对照 |
| `material_chars` 的 `p95` | 材料长度分位数。用来估 `max_prompt_tokens` 和显存 |
| `duplicate_records` | 整行完全重复（按内容指纹，不看行号） |
| `repeated_questions` | 同一材料 + 同一问题出现在多处 |
| `conflicting_targets` | 上一条里**答案还不一样**——这是标注冲突，必须人工裁决 |
| `overlap` | 分片之间的材料 / 问题重叠。验证集与训练集重叠会让指标虚高 |

每种问题最多列 5 个示例，`count` 是总数。

---

## `plan` · 查看执行计划

```bash
puzuo plan recipes/example/model.yaml
puzuo plan recipes/example/model.yaml --set tuner=norm --set backend=sdpa --json
```

先用 `plan` 查看参数来自哪个实现、哪些参数参与训练，以及哪些选项会在运行时自动决定。命令会执行所选项目代码并读取本地模型配置和分词器，请仅用于可信项目。它不加载权重张量，也不扫描训练集。装配冲突会返回退出码 2。

`--json` 输出的 `execution.parts` 包含来源、选项、依赖版本和代码指纹。`execution.fingerprint` 标识这次解析得到的配置和实现。用 `check` 验证数据，用 `analyze` 估算资源。参考[执行计划与零件生命周期](platform.md#执行计划与零件生命周期)。

---

## `check` · 校验配方并预览提示词

```bash
puzuo check ./recipes/review/model.yaml
puzuo check ./recipes/review/model.yaml --sample ./request.json --json
puzuo check ./recipes/review/model.yaml --split validation --line 37
```

| 参数 | 说明 |
| --- | --- |
| `model` | 模型 YAML 文件 |
| `--split NAME --line N` | 按 JSONL 的实际行号预览一个有标签的记录，行号从 1 开始 |
| `--sample` | 一条 JSON 请求，用来预览它渲染出的提示词 |
| `--json` | 输出机器可读报告到 stdout |

默认的训练检查可在 CPU 上完成。它用模拟隐藏状态检查所选读出与评分头，并在选用 LoRA 时验证适配器注入。

### 它检查什么

1. `model.yaml` 字段合法性、组件能否解析、外部 Python 组件 能否导入
2. 框架是否支持权重的模型类型和所选 attention 模式
3. 每个组件声明的 `requires` 能力是否被别的组件 `provides`
4. 逐候选打出的全套前提（题型、attention、fast 分词器、模板锚点、评分头）
5. 训练参数的取值范围与组合约束
6. 分词器渲染真实提示词，检查 token 上限、材料边界标记次数、答案代号可分词性
7. 评分头输出行数与标签行数是否一致
8. 检查读出输出的实际形状，并将其交给评分头

### `--sample` 的两种形态

```json
// 只有 state + questions：预览渲染结果，不需要标注
{"state": "...", "questions": {"needs_review": {"type": "noul", "criteria": {"false": "否", "true": "是"}}}}
```

```json
// 带 targets：同时校验标注能否编码
{"state": "...", "questions": {...}, "targets": {"needs_review": true}}
```

默认的 `--scope train` 扫描所有已配置分片，检查训练数据约束、选用 LoRA 时的注入和评分头形状。终端展示训练集前三条记录的 token 数和取分位置。用 `--split train --line N` 查看单条完整提示词。`--scope recipe` 检查配方、主干配置与分词器。`--scope data` 渲染所有已配置分片。`--sample request.json` 单独验证一份部署请求，可在填写训练集前使用。`coverage` 给出范围、已检查记录数、视图数和形状检查结果。

在 `--scope data`、`--sample` 或 `--split` 的详细预览中，联合布局按实际输入块展示，每块打印一次完整提示词和 token 数，下方按题目 ID 列出取分位置，以及答案代号、选项键和文案的对应关系。

### 输出

预览结果包含实际采用的注意力模式和取分位置。BERT 独立布局默认使用 `prefix`，联合布局使用 `bidirectional`。

默认输出示例：

```
Puzuo  /  Check  /  review
  Result        Passed  |  scope train  |  model shapes verified
  Recipe        recipes/review/model.yaml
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

JSON 报告的关键字段：

| 字段 | 内容 |
| --- | --- |
| `ok` | 是否全部通过 |
| `conflicts` | 每项包含 `code`、`component`、`message`、`missing`。可定位到配方字段时，`fields` 列出相关路径，如 `head` 和 `readout` |
| `resolved` | 实际解析出的 base、profile、attention、readout、head、tasks |
| `capabilities` | 五类组件各自的 `provides` / `requires` 能力清单与接口版本 |
| `component_sources` | 各组件的公开名、来源和选择方式（显式或默认） |
| `sources` | 每类组件的实际源文件路径 |
| `extensions` | 所选评分头的路径和指纹 |
| `samples` | 每条样本每个问题的 `prompt`、`tokens`、`rows`、`options` |

取分位置字段按读出类型出现其中一种：

| 字段 | 出现条件 | 含义 |
| --- | --- | --- |
| `anchor` | `question-last` | 取分 token 的位置、ID 和解码文本 |
| `mean_range` | `question-mean` | 参与平均的 token 区间 |
| `candidate_positions` | 逐候选读出 | 每个选项 key → 取分 token 位置 |
| `material_end` | `prefix`/`blocks` | 材料边界所在的 token 长度 |

### 定位拼装冲突

`check` 和新训练的配方预检将诊断写到 stderr。检查失败时，`check --json` 的 stdout 仍是完整 JSON。可根据方括号内的冲突码查找对应规则。

- `line N` 标注 YAML 键所在的行。`default` 表示默认值，`not set` 表示未设置。命令行覆盖值直接标注参数名，例如 `--eval-steps`。
- `Needs` 列出缺失的能力。可在 JSON 的 `capabilities` 中对照各组件的 `requires` 和 `provides`。
- 检查只针对当前配方和显式覆盖项。用 `puzuo components compatible` 查看可选组件和限制，自行调整后重新检查。

### 退出码

| 码 | 含义 |
| --- | --- |
| `0` | 全部通过 |
| `2` | 存在冲突，stderr 打印冲突原因及相关字段 |

CI 里直接用退出码即可：

```bash
puzuo check ./recipes/review/model.yaml || exit 1
```

---

## `analyze` · `profile` · `tune`

```bash
puzuo analyze recipes/assembly/model.yaml --json
puzuo profile recipes/example/model.yaml --steps 3
puzuo tune recipes/example/model.yaml --lr-find head_lr --trials 5
```

`analyze` 估算模型结构和显存，`quality` 列出重复、跨集重叠和标签冲突。`profile` 实际执行短训练。`tune` 比较候选设置，`--lr-find` 可以指定 `head_lr`、`lora_lr` 或 `backbone_lr`。三者都支持 `--device`、`--set` 和 `--json`。

调优默认按速度选择，`--objective` 也支持 `balanced`、`memory`、`stable` 和 `quality`。短跑训练损失只适合初筛，最终用独立验证集选模型。[自动规划与恢复](training-export.md#如何选择训练配置)

---

## `train` · 训练

训练会自动准备缓存。进度写到 stderr，成功后 stdout 输出本次版本目录的绝对路径，供评测、导出或续训使用。

首次训练会逐个读取主干权重分片和索引文件，计算 SHA-256。以后用同一主干目录新建训练版本时，只对新增或变动的文件重新计算。清理 `verified-weights` 缓存后，下次新建版本会重新校验全部权重。每个训练版本都保存自己的权重指纹。

交互终端自动刷新两行训练进度。重定向 stderr 时保留训练计划、验证、保存和结束摘要。`training.logging_steps` 控制[训练日志、指标与事件](artifacts.md)的记录间隔。

```bash
puzuo train ./recipes/review/model.yaml
```

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `model` | 新训练必填 | 配方 YAML 或其所在目录，使用 `--resume RUN` 从快照续训时可省略 |
| `--device` | 自动（CUDA 或 CPU） | torch 设备。CPU 用 `--device cpu` |
| `--save-steps` | 取自 yaml | 每 N 个优化器步存一次训练状态 |
| `--eval-steps` | 取自 yaml | 每 N 步验证一次，需要 `data.validation` |
| `--max-steps` | 取自 yaml | 优化器**总**步数上限，含已完成的步数 |
| `--resume` | 无 | 从已保存的检查点目录续训 |

命令行覆盖项只对本次运行生效，原配方可以继续复用。

### 版本化产物

每次训练在 `<output>/vN/` 下新建一个版本目录，`N` 自动递增，**不覆盖旧版本**。训练成功后，stdout 只输出版本目录的绝对路径，供后续 `evaluate` 和 `export` 使用。

```
/path/to/outputs/review/v3
```

### 断点续训

```bash
puzuo train --resume outputs/review/v3 --max-steps 400
```

分片直接从 run 读取。主干权重搬迁时，用 `--base DIR` 指向新位置。同时传入模型 YAML 时会另外核对该配方与原运行是否一致。两种形式都生成新版本。

`--max-steps` 是总步数（含已完成的），不是「再训多少步」。

### 分布式

用 `--gpus 0,1` 选择可见设备，`--gpus auto` 使用全部可见卡。也可以直接使用 `torchrun`。全参默认优先使用 FSDP2，LoRA 和只训评分头默认用 DDP。续训保持卡数和策略一致。多机、CPU 卸载和 ZeRO 示例见[分布式训练](assembly.md)。

```bash
puzuo train recipes/assembly/model.yaml --gpus 0,1 --save-steps 1 --max-restarts 1
torchrun --nproc_per_node=2 -m puzuo train ./recipes/review/model.yaml
```

### 常见报错

| 报错 | 原因 |
| --- | --- |
| `backbone.path is required` | yaml 里权重路径还是 `null` |
| `training.eval_steps requires data.validation` | 开了验证间隔但没配验证集 |
| `... readout does not support shared-prefix training` | 独立布局使用支持共享前缀的 `question-mean` 或 `question-last` |
| `resume definition differs in: component_code` | 组件源码变了 |
| CUDA out of memory | 降 `batch_size`、开 `gradient_checkpointing`、降 `max_prompt_tokens`、开 `bf16_autocast` |

---

## `runs`

`train --resume RUN --best`、`evaluate RUN --best` 和 `export RUN --best` 使用验证选出的检查点。标签、筛选、对比、报告和 `sweep`、`dashboard` 的完整示例见[实验与工作台](workbench.md)。

```bash
puzuo runs list
puzuo runs list ./outputs --json
puzuo runs show outputs/review/v3
```

默认从工作目录向下查找，也可指定项目或输出目录。结果包含每个有 `run.yaml` 快照的版本、最新检查点已保存的优化器步数、该检查点是否具备续训文件、默认导出目录 `export/` 及评测报告。实际续训时还会核对输入和环境。命令从版本根目录和 `reports/` 识别本次运行的 JSON 评测报告。用 `evaluate --output` 保存到其他位置时，框架会在可写的版本目录中记录报告位置。仅输出到终端的评测没有报告文件。

`runs show` 读取 `logs/metrics.jsonl` 中最近记录的更新步数、loss 和吞吐，同时显示各个 prepared 视图的逻辑大小，并按报告中记录的 UTC 保存时间 `saved_at` 选择最近一次已保存评测。摘要单独列出评测的 checkpoint 步数，按分片和题型显示题数、准确率和实际使用的温度。`score` 还显示等级期望值的平均绝对误差。运行 `puzuo evaluate outputs/review/v3 --output outputs/review/v3/reports/validation.json` 即可保存一份供此处查看的报告。

`Running` 表示本机仍有对应的训练进程。正常结束、暂停、失败和中断分别显示 `Completed`、`Paused`、`Failed` 和 `Interrupted`。缺少结束事件且无法确认进程仍在运行时显示 `Unfinished`。

## `cache`

可将 `PUZUO_CACHE` 设为绝对目录，为一个项目或作业隔离缓存。训练、查看占用和清理均使用该目录。省略时使用 `$XDG_CACHE_HOME/puzuo` 或 `~/.cache/puzuo`。

```bash
puzuo cache size
puzuo cache prune --older-than 30 --dry-run
puzuo cache prune --older-than 30
```

统计当前 Puzuo 缓存中已发布条目的数量和文件字节数，按 `prepared` 分词数据、`features` 固定主干读出特征和 `verified-weights` 权重校验记录分组。默认清理文件最后修改时间距今至少 30 天的条目。`--older-than 0` 选择所有年龄的条目，`--kind prepared`、`--kind features` 或 `--kind verified-weights` 可限定类别。用 `--dry-run` 预览数量和字节数。实际清理需要独占访问，正在使用缓存的任务会阻止删除。缓存跨项目共享。显示的字节数是选中条目的逻辑大小。带数据快照的 run 在清理后仍持有自己的分片文件。

## `evaluate` · 评测与温度校准

```bash
puzuo evaluate ./outputs/review/v3 --split test --device cuda:0 \
  --predictions ./reports/test-predictions.jsonl
puzuo evaluate outputs/review/v3 --data new.jsonl
puzuo evaluate outputs/review/v3 --split validation,test --predictions "reports/{split}.jsonl"
puzuo evaluate outputs/review/v3/export --data data/example/validation.jsonl \
  --compare outputs/review/v3/export-int8
```

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `directory` | 必填 | 版本目录、具体 checkpoint 或导出模型目录 |
| `--split` | `validation` | 从本次训练记录的 train、validation、test、calibration 中选择，可用逗号分隔多个 |
| `--data FILE` | 无 | 指定带标签的 JSONL。评测导出目录时必填，与 `--split` 互斥 |
| `--compare EXPORT` | 无 | 用同一份 `--data` 对照第二个导出目录 |
| `--base` | 取自产物记录 | 本机权重位置（换机器时用） |
| `--verify-weights` | 关 | 逐个重算权重文件 SHA-256 |
| `--json` | 重定向时自动开启 | 在终端输出完整 JSON 报告 |
| `--output` | 无 | 将完整 JSON 报告保存到这个路径 |
| `--predictions` | 无 | **新**文件路径，写逐题预测 JSONL |
| `--batch-size` | `1` | 必须为正整数 |
| `--device` | 自动（CUDA 或 CPU） | torch 设备 |

约束：

- 输出路径须各自独立且尚不存在。多分片评测在 `splits` 下分别报告，每个分片记录源文件及 SHA-256。评测多个分片时，预测文件路径须包含 `{split}`。
- `--split calibration` 时不再另外拟合温度（自己就是校准集）

评测导出目录会加载产物权重和保存的温度。若输入就是产物的校准集，报告会标记 `calibration_overlap`。该路径直接使用显式提供的带标注 JSONL。

### 温度校准

只要产物里有 `calibration` 分片，`evaluate` 就会**自动**在校准集上搜索温度：在 `logspace(-1, 1, 81)`（0.1 到 10，81 个对数等距点）里，为每个题型独立选出让校准损失最小的值。报告里的 `temperature` 字段形如：

```json
{"default": 1.0, "noul": 0.83, "choice": 1.2, "score": 0.95}
```

要复用已拟合的温度，可给 `export --evaluation` 传入训练检查点的评测报告。省略时按配置的校准集拟合。

### 报告内容

- `confidence_coverage` 按题型报告达到各档最高选项概率阈值的题量、占比和错误率。无题通过时，错误率为 `null`。等级评分的错误按最高概率等级计算。
- 导出评测记录权重文件字节数和 CUDA 峰值分配量。用 `--compare` 时同时报告可比较的题量、答案一致率和最高概率的平均绝对变化。
- 各题型的准确率、负对数似然和 Brier 分数。等级评分还会报告期望等级的平均绝对误差。
- `temperature`：这次评测实际使用的温度
- `choice_order`：配了 `evaluation_pair_fraction` 时给出 `flip_rate`（换序后冠军改变的比例）与 `mean_js`（平均 JS 散度）
- `head` 为评分头名称；`trainable` 和 `backbone_tuning` 记录训练对象与主干更新方式。
- `artifact_id`：绑定到具体训练检查点，`export` 会校验它

### 逐题预测 JSONL

`--predictions` 按原始问题写出 JSONL，每行包含问题 ID、目标、预测选项和概率。

---

## `export` · 导出与验收

```bash
puzuo export ./outputs/review/v3 --device cpu --output ./deploy/review
```

终端显示来源检查点、设备、量化方式、校准方式和温度。导出成功后显示模型目录。

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `directory` | 必填 | 版本目录（默认选最新 checkpoint）或具体 checkpoint 目录 |
| `--base` | 取自产物记录 | 本机权重位置 |
| `--verify-weights` | 关 | 重算权重 SHA-256 |
| `--output` | `<run>/export` | 目标目录必须不存在。显式指定 `--format onnx` 时默认写入 `export-onnx/` |
| `--format` | 配方或 `merged` | 导出器注册名。运行 `puzuo components list --kind exporters` 查看内置和本地格式 |
| `--format-options` | 配方或插件默认值 | JSON 对象，按插件声明校验。例 `--format sharded --format-options '{"max_shard_bytes":536870912}'` |
| `--quantization` | 沿用配方 | 原生合并模型可选 `bf16`、`fp16`、`int8` |
| `--precision` | 沿用配方 | ONNX 可用 `fp32`、`fp16`、`int8`、`int4`、`awq`、`gptq` |
| `--best` | 关 | 选择版本中按验证集指标保存的最佳检查点 |
| `--average` | 沿用配方 | `ema`、`swa` 或 `last:N`，需要对应状态或足够的检查点 |
| `--verify` | 沿用配方 | 按 `export.verify` 比较检查点与回读模型。任一任务超限则取消发布 |
| `--bundle` | 沿用配方 | 附带模型卡、依赖和说明。指定 `--sample` 时保存样例请求和回答 |
| `--no-verify`、`--no-bundle` | 关 | 本次分别跳过验收或省略额外交付文件，原配方不变 |
| `--sample` | 无 | 发布前试跑一条 JSON 请求 |
| `--include-component-code` | 关 | 随导出目录复制选中的评分头实现 |
| `--evaluation` | 无 | 温度报告路径 |
| `--device` | 自动（CUDA 或 CPU） | 合并、温度拟合和样本推理使用的设备 |

有校准分片时，手动导出和训练后的自动合并都会为所选检查点拟合温度。`--evaluation` 可复用同一检查点、部署策略和校准集的评估报告。`--uncalibrated` 显式使用单位温度。`--sample request.json` 在发布前对即将导出的模型执行一次推理。

`adapter` 需要原始基座，不支持 `--verify`、`--sample`、平均或量化。复杂投影链和多头模型优先选 `merged`。详见[格式限制和验收阈值](training-export.md#导出范围与验收)。

命令行未指定时沿用配方。工作台的「导出验收」和「交付内容」可分别选择沿用、开启或关闭。Python 中先执行 `from puzuo import api`。`api.export(run, verify=None, bundle=None)` 沿用配方，传 `True` 开启，传 `False` 关闭。关闭验收时不会生成一致性报告。

### 原生合并流程

1. 加载训练记录指定的主干和评分头（强制用 `sdpa`，不需要训练期的 attention kernel）
2. LoRA 训练合并适配器，全参训练使用保存的主干，只训 Head 使用固定主干
3. 写出完整的合并权重、分词器、评分头、决策模板配置

校准和样本验证在导出设备上执行。SDPA 支持 CPU 部署。

### 前置校验

- 部署模板的 attention 模式必须与训练时一致，否则报错
- 权重指纹必须匹配。权重搬迁后可用 `--base` 指向其新位置
- 组件版本必须仍然受支持

产物结构见 [产物与部署](artifacts.md)。

---

## `infer` · 本地推理

```bash
puzuo infer --model ./deploy/review --request ./request.json --device cpu
```

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--model` | 必填 | 导出后的模型目录，如 `v1/export/` |
| `--request` | 必填 | 一条 JSON 请求文件 |
| `--device` | 自动 | `cuda:0` / `cpu` 等 |
| `--attention-backend` | `sdpa` | 选择当前设备支持的推理实现 |

显式改变部署策略时使用单位温度。

注意：这里**没有** `both`，那是训练期的数据策略。

### 请求格式

```json
{
  "state": "两份附件的参考编号不一致，审核人必须在今天下午截止前解决。",
  "questions": {
    "needs_review": {
      "type": "noul",
      "instructions": "这条请求需要人工复核吗？",
      "criteria": {"false": "不需要", "true": "需要"}
    },
    "next_action": {
      "type": "choice",
      "instructions": "下一步做什么？",
      "criteria": {"process": "直接处理", "return": "退回补材料", "review": "转人工复核"}
    },
    "priority": {
      "type": "score",
      "instructions": "紧急程度？",
      "criteria": ["低", "中", "高"]
    }
  }
}
```

**推理请求不要带 `targets`**。题型必须是部署目录里启用的题型。

### 输出形态

```json
{
  "model": "review",
  "answers": {
    "needs_review": {"type": "noul", "noul": 0.93},
    "next_action": {"type": "choice", "choice": "review",
                    "probabilities": {"process": 0.05, "return": 0.11, "review": 0.84},
                    "confidence": 0.76},
    "priority": {"type": "score", "score": 1.65,
                 "legend": {"0": "低", "1": "中", "2": "高"},
                 "probabilities": {"0": 0.08, "1": 0.19, "2": 0.73},
                 "confidence": 0.61}
  },
  "usage": {"input_tokens": 862, "answered_questions": 3}
}
```

（概率数值为示意。）

| 题型 | 字段 |
| --- | --- |
| `noul` | `noul`：true 的概率。**只有这一个字段** |
| `choice` | `choice`：冠军选项 key；`probabilities`：各选项概率；`confidence` |
| `score` | `score`：**等级期望值**（浮点，不是下标）；`legend`：下标 → 等级文案；`probabilities`；`confidence` |

`usage.input_tokens` 是所有问题提示词 token 数之和，`answered_questions` 是回答的问题数。

两个 `confidence` 的算法不同：

- `choice`：`(冠军概率 − 1/选项数) / (1 − 1/选项数)`，即「超出均匀分布多少」。只有一个选项时固定 `1.0`
- `score`：`1 − 概率加权偏离众数的距离 / 均匀分布的平均偏离`，下限 `0`。分布越集中在某一等级越接近 1

`score` 返回期望值而非众数，是因为等级有序——「低 0.08 / 中 0.19 / 高 0.73」的期望是 1.65，比直接取「高」保留了更多信息。要众数自己从 `probabilities` 取 argmax。

### Python API

命令行只是薄封装，服务里直接用类：

```python
from puzuo.inference import DecisionModel

model = DecisionModel("./deploy/review", device="cpu")
result = model.predict(request)
```

`DecisionModel` 加载一次可反复 `predict`，不必每题重新加载。

### pointwise 推理

配方设为 `deployment.choice_strategy: pointwise` 后，导出的模型把每道 choice 题拆成多个逐选项二分类，各自打分后用 logit 差做 softmax 聚合回原问题。聚合逻辑与训练期一致。

---

## 退出码与错误约定

| 码 | 含义 | 哪些命令 |
| --- | --- | --- |
| `0` | 成功 | 全部 |
| `1` | 取消或输入结束，未生成配方 | `init` |
| `2` | 参数错误、配置冲突、数据非法 | 全部（argparse 的 `parser.error` / `parser.exit(2)`） |
| `130` | 按 Ctrl+C 中断 | `init` |

命令参数错误会在 stderr 中显示为以下格式。

```
puzuo <命令>: error: <具体原因>
```

配方冲突会返回退出码 `2`。`puzuo check` 不会生成替换配置、改写文件或启动训练。

未预期的异常（`ImportError`、CUDA 错误等）会抛出完整 traceback，通常意味着依赖或运行环境有问题。

---

## 相关文档

- 每个 yaml 字段的含义与默认值 → [配置参考](reference.md)
- 从零跑通一遍 → [上手指南](guide.md)
- 产物目录里到底有什么 → [产物与部署](artifacts.md)
