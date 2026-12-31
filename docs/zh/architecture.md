# 架构总览

[文档目录](README.md) · [组件与扩展](components.md) · [组件索引](catalog.md) · [配置](reference.md) · [命令](commands.md) · [English](../en/architecture.md)

> [一次命令经过哪些阶段](#一次命令经过哪些阶段) · [代码目录](#代码目录) · [核心设计](#核心设计) · [扩展点在哪里](#扩展点在哪里) · [读源码的建议顺序](#读源码的建议顺序)

这篇文档面向想读懂源码或准备改代码的人。它说明铺作从一份 `model.yaml` 到可交付模型经过哪些阶段、代码分布在哪些目录，以及哪里是扩展点。只想使用框架的话，看[上手指南](guide.md)就够了。

## 一次命令经过哪些阶段

```
model.yaml
  │  读取、合并 extends、解析相对路径、展开默认值
  ▼
配置对象（Experiment / Definition）        puzuo/recipe/configuration.py
  │  汇总组件能力 provides / requires，检查冲突
  ▼
Plan（components + resolved + conflicts）  puzuo/core/contracts.py
  │  check / plan / components compatible 在这一步就能发现问题
  ▼
Assembly（模板、读出、主干、评分头、损失）  puzuo/recipe/assembly.py
  │  训练前准备数据划分，记录运行定义与指纹
  ▼
训练版本（run 快照、检查点、指标、事件）    puzuo/training/ + puzuo/runs/
  │  evaluate 和 export 读取检查点，导出时可加 --verify 对比预测结果
  ▼
导出目录（配置、权重、可选的验证报告）            puzuo/export.py + puzuo/artifacts/
  │
  ▼
puzuo infer / puzuo.api.load_model         puzuo/inference.py
```

几个关键约定：

- **预检不加载权重**。`puzuo check`、`puzuo plan`、`puzuo components compatible` 依靠组件声明和配方本身完成大部分判断，错误尽量在装配阶段以结构化冲突返回，而不是训练时抛 shape 错误。
- **训练版本是一次不可变快照**。每次 `train` 创建 `v1`、`v2` 这样的目录，保存解析后的配方、数据视图、组件指纹和检查点。评测与导出读取同一份快照，方便比较和续训。
- **导出验证可选**。`puzuo export --verify` 分别加载检查点和导出目录，在同一验证集上比较预测和概率漂移，把结论写入 `export/reports/verification.json`。
- **API 与 CLI 共用一套实现**。`puzuo/api.py` 中的 `train`、`evaluate`、`export` 通过子进程调用同一 CLI，避免把 CUDA 上下文和分布式状态带进调用方的 Python 进程；需要直接构造模型时使用 `load_model`。

## 代码目录

| 目录 | 职责 |
| --- | --- |
| `puzuo/recipe/` | 配方加载与合并、默认值、兼容性检查、字段发现、草稿、指纹与模型目录 |
| `puzuo/core/` | 组件注册与发现、能力契约（`Plan`、`Conflict`）、主干与读出、任务与评分头、模板、扩展与插件接口 |
| `components/` | 随包发布的组件实现，每个文件导出 `COMPONENTS = {名字: 工厂}`；打包后映射为 `puzuo.components` |
| `puzuo/data/` | JSONL 读取、格式校验、数据划分、序列标注数据与数据工具 |
| `puzuo/training/` | 训练循环、批量与调度、指标记录、检查点、分片与并行、OOM 重试、流式读取、前缀共享 |
| `puzuo/runs/` | 运行目录、快照、检查点发现、对比、报告与清理 |
| `puzuo/sweeps/` | 组合搜索的规划、引擎与执行 |
| `puzuo/artifacts/` | 原生/可移植/检查点导出、模型卡、验证报告、部署格式与转换 |
| `puzuo/cli/` | 命令分发与各子命令入口，按需导入以加快启动 |
| `puzuo/dashboard/` | FastAPI 服务与原生 ES 模块前端：配方编辑、拼装画布、结构图、训练监控、推理测试 |
| `puzuo/plugins.py` | 提供给组件作者的类型协议 |
| `puzuo/api.py`、`puzuo/workflow.py` | 公共 Python 接口 |
| `puzuo/schemas/` | 配方、实验、训练、事件、决策的 JSON Schema |
| `docs/` | 仓库文档，中英文各一套；官网文档源文件在独立的 [`Puzuo/puzuo.github.io`](https://github.com/Puzuo/puzuo.github.io) 仓库 |

小提示：`docs/` 下每篇文档开头都有一排导航链接，先从[文档目录](README.md)挑选任务对应的那一篇。

## 核心设计

**组件通过能力协商组合。** 每个组件声明自己提供（`provides`）和需要（`requires`）哪些能力，例如读出需要 `backbone.hidden_states`，候选读出还需要 `template.candidate_positions`。`puzuo/recipe/compatibility.py` 汇总这些声明并生成冲突列表，每条冲突带有错误码、说明和相关字段。组件也可声明 `interface_version` 和 `requires_puzuo` 版本区间，接口版本定义在 `puzuo/formats.py` 和 `puzuo/core/extensions.py`。

**组件发现分静态与动态两步。** `puzuo/core/catalog.py` 先通过 AST 读取 `COMPONENTS` 字典和类声明，用于 `components` 列表、兼容性查询和文档生成，不需要导入或执行组件代码；真正装配时才按需加载模块。项目根目录的 `components/` 会覆盖内置组件，第三方组件包通过 `puzuo.components` entry point 注册。静态解析只识别直接字面量、同文件单继承等简单写法，动态工厂需要运行 `puzuo components check` 验证。

**运行结果可追溯。** 每个训练版本记录解析后的配置、数据划分视图、组件快照与指纹，检查点里保存训练状态标识；续训、导出和评估前都会校验这些信息是否匹配，防止拿错配置或版本继续训练。

**导出与推理使用独立目录。** 导出目录包含模型配置、权重和必要的运行时代码，不依赖训练时的源码路径；原生导出可直接用 `puzuo infer` 或 `puzuo.api.load_model` 加载。可移植导出和 ONNX 导出会先验证 logits 与原生模型一致。

## 扩展点在哪里

| 想做的事情 | 改哪里 | 相关文档 |
| --- | --- | --- |
| 添加主干适配 | `components/backbones/`，声明 `model_types` 和 `COMPONENTS` | [组件与扩展](components.md) |
| 添加读出、评分头或损失 | `components/readouts/`、`components/heads/`、`components/losses/` | [组件索引](catalog.md) |
| 添加题型或解码器 | `components/tasks/`、`components/decoders/` | [组合模型](assembly.md) |
| 添加导出器 | `components/exporters/` | [训练规划和导出验收](training-export.md) |
| 调整配方字段与校验 | `puzuo/recipe/configuration.py`、`puzuo/recipe/compatibility.py`、`puzuo/schemas/model.schema.json` | [配置参考](reference.md) |
| 修改训练循环、并行或保存 | `puzuo/training/` | [多卡与故障恢复](assembly.md) |
| 修改工作台界面 | `puzuo/dashboard/` | [实验与工作台](workbench.md) |
| 修改文档 | `docs/zh/` 与 `docs/en/` 同步修改；官网正文在 [`Puzuo/puzuo.github.io/handbook/`](https://github.com/Puzuo/puzuo.github.io/tree/main/handbook) | [贡献指南](../../CONTRIBUTING.md) |

新增内置组件时，记得同时更新 `puzuo/core/component_manifest.py` 里的 `DEFAULT_COMPONENT_FILES` 和 `pyproject.toml` 的 `package-data`，保证源码安装与 wheel 打包包含相同文件。

## 读源码的建议顺序

1. 看 `recipes/example/model.yaml` 和 `recipes/assembly/model.yaml`，理解配方能写什么。
2. 顺着 `puzuo/recipe/configuration.py` → `puzuo/recipe/assembly.py` → `puzuo/training/runner.py` 读一条主路径。
3. 遇到不熟悉的组件，用 `puzuo components show <类别>/<名字>` 查看声明和参数，再打开 `components/` 下对应的小文件。
4. 想看结构如何可视化，从 `puzuo/dashboard/server.py` 和 `puzuo/dashboard/static/` 入手。
