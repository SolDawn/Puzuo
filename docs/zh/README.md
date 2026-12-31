# 铺作文档

[项目首页](../../README.zh-CN.md) · [配方库](../../recipes/README.md) · [English](../en/README.md) · [puzuo.github.io](https://puzuo.github.io/)

铺作是一个开源的模型组装与训练框架。你可以从[双塔检索](networks.md)、[图文匹配](vision.md)或[审核决策模型](guide.md)入手，用一份 YAML 配方完成模型组装、训练和导出。

| 手头已有的材料 | 建议起点 | 完成后看什么 |
| --- | --- | --- |
| 暂时没有模型权重 | [用 CPU 跑通两个小模型](../../README.zh-CN.md#快速开始) | 检查两份导出验收报告。 |
| 本地权重和标注数据 | [准备数据](guide.md#五准备数据)，运行 `puzuo init` | 正式训练前先预览一条真实样本。 |
| 一份待检查的配方 | 用 `puzuo dashboard` 打开[拼装画布](workbench.md#使用拼装画布) | 沿连线确认每个评分头收到的特征形状。 |
| 自己实现的模块 | [定义项目组件](components.md#定义项目组件) | 检查新组件和现有配方的兼容性。 |

## 从配方到可交付的模型

![配方和数据生成一个训练版本，评测与导出读取同一检查点，推理使用导出目录。](../../.github/assets/zh-CN/puzuo-workflow.svg)

| 当前目标 | 阅读入口 | 完成后检查 |
| --- | --- | --- |
| 准备数据 | [上手指南](guide.md) · [JSONL 格式](guide.md#五准备数据) | `puzuo check` 预览的材料、选项和取分位置是否正确 |
| 组装模型 | [多层融合和任务分支](assembly.md) · [双塔与计算图](networks.md) · [图文拼装与推理](vision.md) · [组件索引](catalog.md) | `puzuo plan` 解析的层、读出和评分头是否符合预期 |
| 安排训练 | [训练规划](training-export.md) · [多卡与恢复](assembly.md#多卡与故障恢复) | 设备、可训练参数、实际批量和峰值显存 |
| 检查训练效率 | [执行计划与实测指标](training-export.md#检查训练效果) · [复现性能对照](../../benchmarks/README.md#training-execution--训练执行优化) | 检查实际后端和共享批次，对比每秒问题数、峰值显存和总耗时 |
| 比较实验 | [工作台与组合搜索](workbench.md) · [基准报告](../../benchmarks/README.md) | 使用相同数据划分，按任务比较留出集指标和训练成本 |
| 验收并交付 | [导出格式与限制](training-export.md#导出范围与验收) · [开发导出插件](components.md#开发导出插件) · [产物目录](artifacts.md) | 验收报告是否通过，交付目录能否重新加载并回答样例 |

## 每篇文档讲什么

| 文档 | 适合谁 | 内容 |
| --- | --- | --- |
| [architecture.md](architecture.md) | 想读源码或改代码的人 | 从 `model.yaml` 到预测的完整阶段、代码目录分工、核心设计与扩展点 |
| [guide.md](guide.md) | 第一次使用 | 安装、准备权重和数据、五步跑通训练到推理、常见报错 |
| [reference.md](reference.md) | 写配方时查字段 | 顶层字段、组件引用、`extends`、`backbone`/`template`/`readout`/`head`/`data`/`training` 等配置表 |
| [assembly.md](assembly.md) | 组装复杂模型 | 多层特征、投影、任务分支、多任务损失、微调器、序列解码、多卡与恢复 |
| [networks.md](networks.md) | 做检索或多分支网络 | 双塔、跨模型、混合网络、计算图输入、检索损失与负样本 |
| [vision.md](vision.md) | 图文任务 | 原生 Qwen3.5 图文模型、图文检索与融合的权重和数据要求 |
| [components.md](components.md) | 想加或改组件 | 协议与能力协商、组件目录解析、各类组件的实现约定、导出插件 |
| [training-export.md](training-export.md) | 调训练和交付模型 | 训练策略、自动规划、显存优化、检查点、导出格式与验收标准 |
| [workbench.md](workbench.md) | 使用浏览器界面 | 拼装画布、检查与分析、结构图导出、训练监控、LAN 访问与权限 |
| [artifacts.md](artifacts.md) | 查产物文件 | 运行目录、检查点、日志、报告和导出目录里各文件的含义 |
| [platform.md](platform.md) | 部署与集成 | 诊断命令、组件包索引、模型仓库、HTTP 服务和推理接口 |
| [commands.md](commands.md) | 查命令参数 | 全部子命令、常用选项、退出码与错误约定 |
| [catalog.md](catalog.md) | 查内置组件 | 由 `puzuo components docs` 生成，按位置列出组件名、参数与依赖能力 |

仓库文档与官网的关系：`docs/` 随框架源码发布，方便离线查阅；[官网](https://puzuo.github.io/)的正文在独立仓库 [`Puzuo/puzuo.github.io/handbook/`](https://github.com/Puzuo/puzuo.github.io/tree/main/handbook) 里，内容更偏教程和交互式组件库。两边更新时请各自保持中英文一致。

## 查参数或添加组件

- 查配置时，从[配置参考](reference.md)定位字段，用[配方 Schema](../../puzuo/schemas/model.schema.json)启用编辑器补全。命令参数、退出码和排错见[命令手册](commands.md)。
- 选择组件时，`puzuo components show losses/focal` 查看用途和参数，`puzuo components compatible --readout candidate-last` 列出兼容组合。
- 接入新实现时，先按[组件与扩展](components.md)在项目里注册，再参考[独立组件包](../../examples/component-pack/README.md)共享给其他项目。[从组件到部署](platform.md)涵盖组件约定、模型仓库与 HTTP 服务。
