# 从组件到部署

[文档目录](README.md) · [配方库](../../recipes/README.md) · [组件索引](catalog.md) · [配置](reference.md) · [命令](commands.md) · [English](../en/platform.md)

> [先确认数据和资源](#先确认数据和资源) · [用 YAML 拼装](#用-yaml-拼装) · [扩展接口](#扩展接口) · [执行计划与零件生命周期](#执行计划与零件生命周期) · [数据处理与评测](#数据处理与评测) · [维护与部署](#维护与部署)

## 先确认数据和资源

```bash
puzuo doctor
puzuo doctor --verify-cache
puzuo plan recipes/example/model.yaml
puzuo components packs --json
puzuo components docs --lang zh
puzuo config schema > model.schema.json
puzuo config resolve recipes/lora/model.yaml
puzuo config diff recipes/quickstart/model.yaml recipes/lora/model.yaml
puzuo data inspect recipes/example/model.yaml
puzuo data validate recipes/example/model.yaml
puzuo data preview recipes/example/model.yaml --split validation --line 1
puzuo analyze recipes/lora/model.yaml --set training.batch_size=2
puzuo profile recipes/lora/model.yaml --device cuda --steps 3
puzuo tune recipes/lora/model.yaml --device cuda --steps 3 --trials 4 --margin 0.15
```

`doctor` 显示依赖版本、组件异常、可见显卡、缓存目录和可用空间。`config resolve` 展开默认值、路径、实际选择的组件及实现指纹。`config schema` 在编辑器可用的模型 Schema 上增加 `x-components` 元数据。`config diff` 对比解析后的配置。`--set` 的值按 YAML 解析，可以重复传入。只从快照恢复时使用保存的配置。

`analyze` 在 meta 设备上构造模型结构，列出参数量、LoRA 注入点、张量形状、步数、计算量和估算显存。自定义主干需实现 `meta_model` 才能分析。显存、FLOP 和时间是估计值，时间预算可用 `--tflops` 调整。`profile` 与 `tune` 会启动实际训练子进程，临时产物在结束后移除。调优会比较不同批次、累积步数、精度、重计算、注意力实现和数据加载设置，记录失败原因，按显存余量筛选。结果受输入长度和设备负载影响，推荐配置不会自动写回配方。

## 用 YAML 拼装

把下面的文件保存为 `recipes/review-demo/model.yaml`，先运行 `puzuo check recipes/review-demo/model.yaml`。

```yaml
extends: ../example/model.yaml
name: review-demo
tasks: [noul, choice, score]
head: {name: mlp, hidden_size: 128}
loss: {name: focal, gamma: 2}
tuner: {name: lora, rank: 8, alpha: 16}
optimizer: {name: adamw, lr: 1e-4}
scheduler: {name: linear, warmup_ratio: 0.1}
data:
  processors: [normalize, deduplicate]
  sampler: random
  collator: dynamic
metrics: [f1, brier, ece]
callbacks:
  - {name: loss_limit, limit: 50}
calibration: {name: temperature, resolution: 40}
training:
  eval_steps: 1
  best_model: {metric: f1, mode: max}
  oom_retries: 1
export:
  format: merged
  on_finish: false
```

`extends` 指向一个父配方。路径以声明它的文件为基准。映射逐层合并，列表整段替换。更换命名组件时应提供完整组件配置。`tasks` 和 `types` 二选一。`backbone.attention` 表示可见性模式，顶层 `attention` 选择构造掩码的组件。选择 `tuner` 时尽量集中在该节配置，避免与 `training.trainable` 冲突。`metrics` 能增加第三方标量，训练和评测还会提供适用的标准指标。`training.oom_retries` 默认关闭，只对符合条件的单进程新训练生效。重试会减小微批并从初始权重新开版本。恢复训练或多进程作业遇到 OOM 时需手动处理。

## 扩展接口

| 目录 | 配方字段 | 主要职责 |
| --- | --- | --- |
| `backbones` | `backbone.adapter` | 解析本地权重、载入主干、返回隐藏状态 |
| `attentions` | `attention` | 为指定注意力模式构造可见性掩码 |
| `backends`、`packers` | `backend`、`packing` | 选择注意力计算后端与训练序列拼接策略 |
| `sources` | `data.source` 或各分片的 `source` | 从输入文件读取带编号的记录 |
| `caches`、`runtimes` | `export.cache`、`export.runtime` | 控制联合提示的前缀缓存和预测调度 |
| `tasks` | `tasks` | 定义选项、目标编码、概率、损失和解码 |
| `templates`、`labels` | `template`、`labels` | Jinja 渲染和答案代号表 |
| `readouts`、`heads` | `readout`、`head` | 读取问题或候选向量并打分 |
| `processors`、`samplers`、`collators` | `data.processors`、`data.sampler`、`data.collator` | 逐条处理、排序和组批 |
| `tuners`、`losses` | `tuner`、`loss` | 参数训练策略和逐题损失变换 |
| `optimizers`、`schedulers` | `optimizer`、`scheduler` | 参数组更新和学习率调度 |
| `metrics`、`callbacks` | `metrics`、`callbacks` | 指标与事件处理 |
| `calibrators` | `calibration` | 拟合温度系数 |
| `exporters`、`quantizers` | `export.format`、`export.quantization` | 保存部署模型和量化权重 |

```bash
puzuo components list --kind backbones
puzuo components show losses/focal
puzuo components compatible --type choice --readout candidate-last --with losses/focal --with metrics/f1
puzuo components new backbone orchard
puzuo components test backbone orchard
```

编辑 `components/backbones/orchard.py`，按本地 `config.json` 设置 `model_types` 和实际 LoRA 目标层。若已有其他适配器支持相同类型，在配方中指定 `backbone.adapter: orchard`。执行 `puzuo components test backbone orchard --weights weights/Qwen3-0.6B --device cuda` 需要适配器声明 `qwen3`。其他组件用 `--recipe` 指定真实使用它的配方。短测试会训练一步、保存、从快照续到第二步，并用相同设置连续训练两步，对比两个导出模型在训练集第一条输入上的预测。该测试需要可复现的配方和足够的临时磁盘空间。

[公共接口](../../puzuo/plugins.py) 和 [独立安装示例](../../examples/component-pack/README.md) 给出了实现方式。每个 Python 组件用模块顶层字典 `COMPONENTS` 登记零参数工厂，声明 `interface_version = 1`。通过类文档字符串、`version`、`parameters`、`requires`、`provides`、`conflicts` 和 `dependencies` 描述用途、参数、能力与依赖。声明尽量使用字面量。`parameters` 可声明类型、默认值、必填项、枚举和数值区间。额外限制可以在 `validate(options)` 中抛出 `ValueError`。主干、题型、读出和评分头有专用契约。

项目 `components/` 可以只放新增文件。内置组件仍可使用。非受管目录与内置实现重名时，用 `sources: {heads/linear: project}` 或 `bundled` 指定来源。安装包在 `puzuo.components` 下声明入口，配方必须按 `组名/组件名` 显式选择来源。发现阶段读取静态声明。状态包含支持、有条件支持、不可用和待验证。可信项目中的 `check`、`components check`、训练和评测会执行所选实现。`init` 根据数据选项和组件能力缩小候选范围，最终检查以实际实现和权重为准。

## 执行计划与零件生命周期

[内置零件索引](catalog.md) 列出了配方字段、方法、参数和依赖。`puzuo components docs --lang zh` 包含当前项目声明。`config schema` 还会生成 `x-slots` 和扩展字段的参数规则。Web 配方编辑器从相同声明生成表单。`doctor --verify-cache` 只读检查准备文件、权重清单和特征数据库，发现损坏时返回 2。它不会重新计算原始模型权重的哈希。

`puzuo plan model.yaml --json` 与 `puzuo.api.plan(path)` 使用相同的配方编译过程。`execution.parts` 提供来源、文件、接口版本、代码指纹、参数、顺序和依赖版本。`execution.automatic` 列出需要结合设备或批次决定的设置。计划会加载所选 Python 实现、本地模型配置和分词器，请仅用于可信项目。计划指纹标识配置、路径和所选代码。`check` 验证真实数据，`analyze` 估算资源，训练快照另外记录权重和数据摘要。

下面的片段可放在 `recipes/example/variant.yaml`。训练只更新归一化参数和评分头，导出后使用串行请求调度。

```yaml
extends: model.yaml
name: norm-review
backend: sdpa
packing: padded
tuner: {name: norm, lr: 1e-4}
loss:
  - {name: nll, weight: 0.75}
  - {name: focal, gamma: 2, weight: 0.25}
  - {name: ordinal, weight: 0.1}
export:
  format: {name: sharded, max_shard_bytes: 1000000000}
  quantization: bf16
  runtime: serial
  cache: disabled
```

- `loss` 接受单项或列表，`losses` 可作为别名。每项从同一份逐题损失开始计算，按正权重相加。`ordinal` 只作用于有序题，`consistency` 需要 `data.choice_pair_fraction` 和支持重排的题型。保留至少一个逐题目标。旧的辅助权重可继续使用，同一参数的两个取值不一致时会报错。
- `puzuo components new tuner small` 生成可编辑的 `ParameterTuner`。实现 `select` 选择现有参数即可获得分组、增量保存、恢复和合并。新增网络层时可实现 `configure`、`apply`、`groups`、`save`、`resume`、`restore` 和 `merge`。FSDP 目前需要完整主干格式。用 `puzuo components test tuner small --recipe PATH` 验证完整流程。
- 主干可声明 `prompt_defaults`，设置 `score_anchor`、`independent` 和 `joint` 的默认系统提示。配方 `prompt` 可覆盖。离散题型通过 `ordered`、`pointwise`、`candidate_scoring` 和 `consistency` 声明能力。自由文本生成仍需扩展执行引擎。
- `attention` 控制可见性，`backend` 选择内核，`packing` 控制训练时的共享前缀，`export.cache` 控制联合推理的前缀复用。自定义遮罩只走支持它的路径。`export.runtime` 负责加载和单条、批量预测。`bf16` 转换主干精度，`int8` 使用 TorchAO 权重量化。两者保留原评分头。
- 数据分片可以是路径，也可以是 `data.train: {path: train.parquet, source: parquet}`。内置读取器按后缀识别 JSONL、JSON、CSV 和 Parquet。`data.source` 提供通用默认值，分片可覆盖。CSV 每个单元格使用 JSON 编码。Parquet 需要 `puzuo[parquet]`。自定义 `read(path, options)` 依次返回递增的正整数编号和记录。JSON 数组一次读入，其他内置读取器按行或批读取。
- `sources: {metrics/accepted_mass: lab==1.0.0}` 锁定来源版本。组件可声明 `requires_puzuo = ">=1,<2"` 和 `dependencies = ["torch>=2"]`。升级时先检查 `components packs`，更新来源约束，再执行 `plan`、`check` 和组件生命周期测试。

## 数据处理与评测

```bash
puzuo data browse data/example/train.jsonl --task choice --limit 5
puzuo data convert data/example/train.jsonl --output data/review.csv
puzuo data deduplicate data/example/train.jsonl --output data/clean.jsonl
puzuo data split data/clean.jsonl --validation 0.2 --seed 42 --output data/splits
run=$(puzuo train recipes/example/model.yaml)
puzuo evaluate "$run" --split validation --output "$run/reports/val.json" \
  --predictions "$run/reports/val.jsonl" --html "$run/reports/val.html"
puzuo errors "$run/reports/val.jsonl" --mode wrong --min-confidence 0.8
```

训练读取 JSONL。转换支持 JSON、JSONL、CSV 和 Parquet，后者需安装 `pip install '.[parquet]'`。CSV 中每个单元格是 JSON 值。拆分按相同材料分组以减少泄漏，实际比例可能略有偏差。转换和拆分应使用新路径。使用带配方的 `data validate` 检验自定义题型及实际渲染约束。

报告按任务显示准确率、NLL、Brier、ECE 和适用的精确率、召回率、F1、混淆矩阵及曲线。类别编号是选项位置，只有跨样本位置语义相同才适合解释逐类指标。缺少正例或负例时无法可靠计算 AUC。`errors` 可传多份逐题 JSONL，使用 `intersection` 或 `disagreement` 比较。附加 `--data 原始验证集 --output data/review-errors.jsonl` 可取回包含匹配题目的整条标注记录，供人工复核。

## 维护与部署

```bash
puzuo runs size outputs
puzuo runs verify "$run"
puzuo runs archive "$run" --output archives/review.zip --apply
puzuo runs restore archives/review.zip --output outputs/restored/v1 --apply
puzuo runs delete "$run" --mode optimizer
puzuo runs clean outputs --failed
puzuo export "$run"
puzuo models register "$run/export" --name review --report "$run/reports/val.json"
puzuo models show review/v1
puzuo serve review/v1 --port 8090 --batch-size 8 --wait-ms 5 --concurrency 64
```

运行管理基于目录和文件。修改类命令默认预览，传入 `--apply` 执行。`pin` 保护保留版本，`rename` 只修改显示名称。`delete --mode optimizer` 清除续训状态，`best` 保留最佳检查点，`reports` 只保留复查资料。回收站仍占磁盘，使用 `runs restore` 或 `runs purge` 对输出中的回收站路径操作。ZIP 包不包含外部基础权重和数据集。哈希校验只能检查文件是否与清单一致。

模型仓库将导出复制为独立版本。评测报告必须来自该导出或对应检查点。默认导出验证本地实现和依赖指纹。若使用 `--include-component-code`，在审查来源后用 `--trust-export-code` 显式允许执行。

```bash
curl -s http://127.0.0.1:8090/health
curl -s http://127.0.0.1:8090/predict -H 'Content-Type: application/json' \
  --data-binary @recipes/example/request.json
curl -s http://127.0.0.1:8090/metrics
```

`/batch` 接收请求数组，`/docs` 提供交互式接口说明。服务默认绑定回环地址。非本地监听需要 `PUZUO_SERVE_TOKEN`，客户端通过 `Authorization: Bearer <token>` 传入。工作台用 `puzuo dashboard .` 启动，支持数据预览、配方编辑、分析和调优、训练监控、评测、版本登记及本地服务测试。只在可信项目上开放编辑权限，详见[安全说明](../../SECURITY.md)。
