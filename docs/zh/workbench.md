# 实验与工作台

[文档目录](README.md) · [模型组合](assembly.md) · [组件索引](catalog.md) · [配置](reference.md) · [命令](commands.md) · [English](../en/workbench.md)

> [使用拼装画布](#使用拼装画布) · [从配方到预测](#从配方到预测) · [选择检查点](#选择检查点) · [查找、比较和报告](#查找比较和报告) · [组合搜索](#组合搜索) · [Python 与文件接口](#python-与文件接口) · [访问控制](#访问控制) · [多文件与多卡](#多文件与多卡)

在项目根目录执行 `puzuo dashboard`，打开 [本机工作台](http://127.0.0.1:7860)。工作台从磁盘读取 CLI 和网页创建的实验。页面资源随 Python 包安装，无需 Node、CDN 或独立数据库。

![实验总览](../../.github/assets/zh-CN/workbench.png)

还没有实验时，首页会列出项目中的配方。点击名称可编辑，点击“训练”可确认设备和步数。已有实验时，首页显示训练趋势和最近实验。点击 GPU 编号可以查看单卡详情，这不会更改训练设备。

按 `Ctrl+K`（macOS 用 `⌘K`）可搜索页面、配方路径和实验名称。用方向键选择，回车打开。组件库支持跨类别搜索，在“主干”中可查看每个适配器的源码入口、注册名和注意力模式。

在组件库点击「零件包索引」，按名称、来源或组件路径筛选，查看框架兼容范围、已安装版本与可用更新。设置 `PUZUO_INDEX` 可切换到[团队索引](../../examples/component-pack/README.md)。安装仍需在命令行明确指定本地 wheel 和摘要。

## 使用拼装画布

![多层特征和独立任务分支](../../.github/assets/zh-CN/canvas.png)

打开 [assembly 示例](../../recipes/assembly/model.yaml)。点击「主干权重」可选择主模型并勾选冻结辅助主干。各主干需共享词表和注意力模式。点击「取层」填写 `-1, -2`，按顺序融合最后两层。选择「特征融合」可更换融合方式。把变换拖入「添加变换层」，拖动已有行或使用上下箭头调整次序。点击行名编辑这一层的参数，重复使用同一种变换时每层独立保存。

在左侧零件库或「更多 → 全部组件参数」中查看已选项。点击「移除」从当前草稿去掉可选组件，点击「恢复默认」清除显式配置。任务行的 × 会一起移除该任务的独立评分头和损失，至少保留一个任务。如果变换层被后续层引用，先调整对应连接。误操作可以撤销，保存配方后才会写入文件。

点击「拆分评分头」会为每个任务复制共享头。点选某一行的评分头或损失后，左侧列出适合该分支的选项，并在不可选组件下面标出原因，也可以从零件库直接拖到任务行。多个任务损失可以分别设置权重，「恢复继承」让该任务重新使用全局损失。编辑器根据配方结构自动连线。主干、读出、变换链和任务分支的顺序由模型接口决定。

**检查维度与冲突**。连线显示批量 B、序列长度 L、有效位置 N、候选数 C 和特征宽度。静态检查使用组件声明和本地配置。红色标出直接冲突的节点，橙色虚线表示受上游冲突影响的分支。诊断会列出相关字段，点击带行号的字段可选中 YAML 对应行。遇到 `input_size` 不匹配时，画布展示上游宽度和当前层要求，保留原有约束和连接。

**分析草稿**。切换到「模型分析」并点击「计算参数与显存」。分析器会读取训练样本并在 meta 设备上构造模块，不会加载主干权重或写回配方。此操作会执行所选组件的 Python 代码，仅用于可信项目。查看每层参数量、可训练比例和权重、梯度、优化器、激活值占用。修改草稿后重新计算。显存为稳态估算，初始化、通信和缓存会影响实际峰值。

**导出结构图**。点击「结构图」预览连接关系。先分析可在图上显示参数量。导出的 SVG 可在浏览器中单独查看。选中单一 `sequence` 任务后，画布提供序列解码器。先选择 `joint` 模板和 `question-anchor` 读出。使用原始词序列数据时，在数据处理器中添加 `token-labels`。选择解码器会保留这些设置。请按数据修改 `tags`，使用 CRF 时选择全局 `nll`。

「撤销」保留最近 25 次画布修改，手工输入 YAML 或切换文件会清空历史。加载已安装零件包后重新打开工作台即可使用新零件。静态检查会读取声明和可用的模型层数，训练前仍需执行完整检查。

## 从配方到预测

1. 按[快速开始](../../README.zh-CN.md#快速开始)把本地权重放到 `weights/`，标注文件放到 `data/`。在组件库查看能力、依赖和限制。项目可以提供自己的 `components/`。
2. 打开配方编辑器，选已有配方或新建。点击主干切换权重，点击其余节点或拖动组件替换。按任务、模板、读出、评分头、注意力模式和答案代号逐步选择。修改上游组件后，画布保留下游选择并标出冲突。模板按钮标明对应布局。灰色选项只能查看原因。参数面板调整数据集、训练轮数、学习率和选优策略。YAML 支持直接编辑，图形编辑会重新序列化 YAML，注释与原排版不会保留。
3. 「更多 → 执行计划」和「检查」都读取内存中的草稿，不会保存文件。完整检查还会读取本地权重配置和实际样本。点击「开始训练」会先检查，冲突会阻止启动。新建或修改过的草稿需确认保存后才进入训练配置。若磁盘文件已变更，先下载草稿再重新加载。
4. 启动训练后查看任务详情和实验曲线。总览显示主机 GPU 的瞬时利用率、温度和显存，训练曲线中的显存是该进程的分配量。悬停可读出各步数值。长曲线分别抽样训练点与验证点，完整记录保存在磁盘。
5. 工作台发起的训练可在优化步结束后保存并暂停。续训会创建新版本。工作台训练要求保留可续训检查点。命令行启动的训练可观测，停止操作限本服务启动的任务。重启服务前先暂停作业，已分离的进程不会被新服务接管。
6. 在“检查点与导出”中选最新、最佳或指定步，评测、续训、导出或下载 ZIP。在推理测试中选一到两个导出目录，粘贴请求、导入 JSON 数组或 JSONL，查看各题预测与概率。标注文件只提取 `state` 和 `questions`，可下载预测 JSON。

终端每 50 个优化步最多显示一次重复的损失突增提醒，训练摘要显示累计次数。完整警告保存在运行目录的 `logs/events.jsonl`。

## 选择检查点

在[示例配方](../../recipes/example/model.yaml)中替换 `training` 段，保留 `data.validation`。

```yaml
training:
  epochs: 8
  eval_steps: 2
  save_steps: 4
  save_total_limit: 2
  best_model:
    metric: nll
    mode: min
    weights: {choice: 2, score: 1}
  early_stopping:
    patience: 3
    min_delta: 0.001
```

- `accuracy` 默认取最大值，`nll`、`brier`、`expected_level_mae` 默认取最小值。`choice.nll` 只观察选择题。等级误差仅适用于 `score`。
- 未指定权重时，按有观测的适用题型做宏平均。指定权重后，仅对列出的题型求加权平均。示例的验证分数为 `(2 × choice.nll + score.nll) / 3`。每个带权题型都要有验证样本。`training.task_weights` 独立控制训练损失。
- 单独开启早停时，默认按宏平均准确率选优。未指定 `eval_steps` 时按轮验证。`patience` 按验证次数计，改进量严格大于 `min_delta` 才重置等待计数。任何严格更好的结果都保存，平分保留最早一步。
- `save_total_limit` 在选优时至少为 1。检查点写完后才更新 `checkpoints/best.json` 并清理旧文件。最新与最佳始终保留，两者不同时即使限额为 1 也会保留两份。早停与暂停都保存最终状态。

```bash
puzuo train recipes/example/model.yaml
puzuo runs show outputs/review/v1
puzuo evaluate outputs/review/v1 --best --output outputs/review/v1/reports/best.json
puzuo export outputs/review/v1 --best
puzuo train --resume outputs/review/v1 --best
```

示例假定这是首次运行。默认使用最新检查点。`--best` 要求传入启用选优的运行目录。指定 `checkpoints/step-00000004` 可精确选步。续训受原配方轮数和调度上限约束，`--max-steps` 包含已完成的步数。进程异常退出后，从最后完整的检查点续训。检查权重、数据和运行环境是否仍满足快照要求。

## 查找、比较和报告

```bash
puzuo runs tag outputs/review/v1 baseline lora --note '第一次验证'
puzuo runs list outputs --search review --tag baseline --status Completed --sort created_at --desc
puzuo runs compare outputs/review/v1 outputs/review/v2 --split validation
puzuo runs report outputs/review/v1 outputs/review/v2 --output review.csv
```

`tag --remove TAG` 移除标签，`--replace` 整体替换。注释单独存入 `annotations.json`。排序支持 `path`、`name`、`step`、`created_at`、`best`、`duration`、`throughput`。`best` 按数值排序，先确认选优指标和方向一致。

比较按指定分片选择最新保存的评测报告。没有报告时，`validation` 回退到训练期间最后一次验证。训练的最后一步、最佳步、评测步可能不同。比较最佳模型前，分别用 `evaluate --best --output` 保存报告。

报告以首个版本为基准，列出组件、配置差异、分题型指标、训练损失、耗时、吞吐与显存。数据指纹、题数、选择策略、温度校准指纹或评测配对比例不同会隐藏质量差值。来源、步数、训练集或设备不同也会提示。`report` 接受单个或多个版本，支持 `.json`、`.csv` 和 `.md`，写入新文件。工作台可勾选多个实验叠加曲线。

## 组合搜索

参见[可运行的搜索配置](../../experiments/example/experiment.yaml)。路径相对于实验 YAML 解析，基础配方中的数据与权重路径相对于基础配方解析。点号展开嵌套参数，每条轴给出一组完整取值。不同试验共用数据文件。选优指标由 `training.best_model` 决定，跨试验排名由 `experiment.objective` 决定，建议保持一致。

```bash
puzuo sweep experiments/example/experiment.yaml --dry-run
puzuo sweep experiments/example/experiment.yaml
puzuo sweep list
puzuo sweep show outputs/sweeps/readout-study
puzuo sweep resume outputs/sweeps/readout-study
puzuo sweep export outputs/sweeps/readout-study
```

- `grid` 枚举去重后的组合。`search: random` 配合 `trials: 4` 和 `seed: 42` 可从合法组合中无放回抽样。预检仍逐一检查整个空间，展示排除原因，不训练或创建试验目录。
- 默认在一张可用 GPU 或 CPU 上串行执行。`--devices cuda:0,cuda:1` 在每张可见 GPU 上同时运行一个独立试验。`--retries 1` 允许额外尝试一次。准备数据与冻结特征按已有缓存规则复用。
- 每个试验在 `trials/<id>/` 下保存配方、日志、状态与版本。恢复时跳过成功项，未完成项尽可能从检查点继续。输入或计划变化时请换 `experiment.name`。不要在运行期间修改数据、组件或权重。
- 训练完成后自动评测最佳或最新检查点。`best/model.yaml` 可直接交给 `puzuo check` 和 `puzuo train`。`--export-best` 或 `export_best: true` 在全部试验成功后导出第一名。选型使用验证集，留出测试集做最终评估。

## Python 与文件接口

```python
from puzuo import api

recipe = "recipes/example/model.yaml"
assert api.compatible({"heads": "mlp", "types": ["choice"]})["ok"]
report = api.check(recipe)
if not report["ok"]:
    raise ValueError(report["conflicts"])
run = api.train(recipe, device="cpu", max_steps=1)
api.annotate(run, tags=["baseline"])
api.evaluate(run, output=run / "reports" / "validation.json")
model = api.load_model(api.export(run))
print(api.compare([run])["runs"][0]["quality"])
```

`model.predict(request)` 接受请求字典。`api.components()`、`api.runs()` 和 `api.sweep(path, dry_run=True)` 可用于发现、查询和预检。训练、评测和导出在独立进程执行，失败抛出 `subprocess.CalledProcessError`。项目组件的开发与版本规范见[组件与扩展](components.md)。

文件格式以 [model](../../puzuo/schemas/model.schema.json)、[experiment](../../puzuo/schemas/experiment.schema.json) 和 [event](../../puzuo/schemas/event.schema.json) 为准。事件与指标均为 UTF-8 JSONL，使用 `schema_version: 1`、`run_id`、UTC 时间、优化步和事件名关联。当前运行快照为 `puzuo-run-v12`，训练状态为 `puzuo-training-state-v5`，旧快照请在原环境中使用。

## 访问控制

默认监听 `127.0.0.1:7860`，本机访问者具有操作权限。共享机器应配置 `PUZUO_DASHBOARD_TOKEN`，可另设 `PUZUO_DASHBOARD_VIEW_TOKEN` 供观察者使用。两者不能相同。`--read-only` 禁止所有写入与任务启动。只读用户仍能读取日志、预测、权重与检查点，只向可信人员开放。操作权限可执行项目 Python。

在可信局域网内，从项目目录运行以下命令。

```bash
puzuo dashboard --lan
```

在另一台设备上打开终端显示的 `Network` 地址，输入 `Token` 登录。本机使用 `Local` 地址，也需要登录。未配置操作令牌时，每次启动会生成新令牌。重定向输出时，`Token file` 指向仅当前用户可读的临时文件。已配置的令牌不会回显。只需查看训练进度时，可以加 `--read-only`。

`--lan` 只监听本机回环地址和默认路由选中的私有 IPv4 地址。端口被占用时，可加 `--port 0` 自动选择。需要指定网卡时，先配置 `PUZUO_DASHBOARD_TOKEN`，再用 `--host <内网地址>` 替代 `--lan`。

工作台默认使用明文 HTTP。请勿直接暴露到公网。跨网络访问时，使用 SSH 隧道或配置 TLS 的反向代理。工作台作业与输入保存在 `.puzuo/jobs/`。详见[安全说明](../../SECURITY.md)。HTTP 客户端使用 `Authorization: Bearer <token>`，POST 另带 `X-Puzuo: 1`。`GET /api/state` 返回快照，`GET /api/events` 以服务器发送事件推送更新。

## 多文件与多卡

在数据与训练参数中添加多个文件。训练集权重控制各文件的相对采样比例，验证集按顺序读取。在零件参数面板中可以追加投影层，按层号编辑和移除重复层。在启动窗口勾选可见 GPU，多卡任务使用与命令行相同的启动器。分片策略、独立评分头和教师列表可在 YAML 中设置。
