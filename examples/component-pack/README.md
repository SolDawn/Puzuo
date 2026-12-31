# Share a metric as a Python wheel · 独立零件包

[中文](#中文) · [English](#english) · [Local index / 本地索引](#local-index--本地索引)

| Project file · 项目文件 | Purpose · 用途 |
| --- | --- |
| [pyproject.toml](pyproject.toml) | Declare the package and entry point · 声明独立包及组件入口 |
| [model.yaml](model.yaml) | Pin the metric source and select parameters · 指定指标来源与参数 |
| [Base recipe / 基础配方](../../recipes/example/model.yaml) | Set the checkpoint and data paths · 设置权重与数据路径 |

## 中文

这个项目把 `metrics/accepted_mass` 放在独立 Python 包中。指标对每道题的可接受选项概率求和，再计算均值。降低 `ceiling` 可以排除简单样本，没有入选样本时返回 `None`。从 Puzuo 仓库根目录运行以下命令。构建环境需安装 `build`、`setuptools>=77` 和 `wheel`。

```bash
puzuo components pack examples/component-pack --output dist --json > /tmp/metric-pack.json
wheel=dist/puzuo_example_metrics-1.0.0-py3-none-any.whl
puzuo components inspect "$wheel"
digest=$(python -c "import json; print(json.load(open('/tmp/metric-pack.json'))['sha256'])")
puzuo components install "$wheel" --sha256 "$digest"
puzuo components packs
puzuo components show metrics/accepted_mass
puzuo check examples/component-pack/model.yaml
puzuo components test metric accepted_mass --recipe examples/component-pack/model.yaml --device cuda
```

1. **制作**。复制这个目录，在 [pyproject.toml](pyproject.toml) 中修改发行包名、版本、包目录与 `puzuo.components` 入口名。组件按标准目录放置，包含字面量 `COMPONENTS`、`interface_version`、`requires_puzuo` 与依赖声明。把额外文件列入包数据。构建会运行项目的构建后端，仅对可信项目执行。输出文件已存在时，选择新目录或提升版本。
2. **共享**。将 wheel 与配方一起发送给使用方，另行提供可信的 SHA-256。上述示例读取自己构建时记录的摘要。从他人处接收文件时，使用发布者通过可信渠道提供的摘要。散列可以检查文件是否变化，无法证明作者身份或代码安全。命令只在本地生成文件，不会上传。
3. **检查与安装**。`inspect` 静态读取声明，检查平台、Python、框架版本、组件接口和本地依赖。当前支持解压后总计不超过 128 MiB 的零件包，复杂的额外依赖和直链需单独处理。`install` 在当前 Python 环境调用离线 pip，不自动下载依赖。仅安装可信 wheel。建议使用独立虚拟环境。安装后重启工作台。
4. **选用**。将报告中的 `sources` 复制到配方，按需保留所用条目。[示例配方](model.yaml) 用 `lab==1.0.0` 精确选择来源和发行版本。运行测试前在[基础配方](../../recipes/example/model.yaml) 配置本地权重，CPU 环境将 `cuda` 改为 `cpu`。生命周期测试会在临时目录进行训练、续训、导出与预测比对。部署端也应安装同一零件包，或显式信任随模型导出的组件代码。

## English

Run the commands above from an installed checkout with `build`, `setuptools>=77` and `wheel`. The example computes the mean total probability of accepted answers and can exclude easy questions via `ceiling`. An empty selection returns `None`.

- Copy this project, rename the distribution, package and entry point in [pyproject.toml](pyproject.toml), and include the component files in the wheel. Declare the component interface, supported framework range and dependencies as literals. Build trusted projects only. The build backend runs locally, with no upload or overwrite.
- Share the wheel and recipe. Provide its SHA-256 through a trusted channel. The commands above read the producer's local build report. A receiver should use the publisher's trusted digest. A matching digest alone cannot establish authorship or safety.
- Inspection reads declarations without importing the plugin, checks platform tags, Python and Puzuo versions, interface compatibility and installed dependencies. Local inspection supports up to 128 MiB expanded, with ordinary package requirements. Installation uses offline pip with no dependency resolution. Use a separate environment, install only trusted packages and restart the dashboard.
- Copy the relevant `sources` entries from the report. The [recipe](model.yaml) pins `metrics/accepted_mass` to `lab==1.0.0`. Configure the local checkpoint in the [base recipe](../../recipes/example/model.yaml) and choose `cpu` or `cuda` for the temporary training, resume, export and prediction test. Install the same pack at deployment or explicitly trust component code bundled with your export.

## Local index · 本地索引

```bash
puzuo components search accepted
puzuo components info puzuo-example-metrics --json
puzuo components outdated
puzuo components index --index puzuo/starters/index.json
```

[内置索引](../../puzuo/starters/index.json)只包含仓库示例源码。将此 JSON 复制到团队共享目录，按发行包和版本各写一条记录。`sources` 的键是入口名，值是包内组件路径列表。为可分发版本增加相对于索引目录的 `wheel` 路径和可信的 64 位十六进制 `sha256`。用 `puzuo components index --index /path/to/index.json --verify` 核对每个本地 wheel 的摘要、包名、版本、组件和依赖。此命令在当前环境中检验兼容性，仅含源码的记录只检查格式。

设置 `PUZUO_INDEX` 或对任一索引命令传入 `--index`。搜索支持包名、简介、来源名和组件路径，优先列出与当前框架版本兼容的最新记录。`info` 列出全部版本及可直接用于配方的 `pins`。`outdated` 只比较已安装零件包与指定索引，稳定版不会提示升级到预发布版。浏览不会联网、加载第三方组件或安装软件。按前文步骤检查来源并显式安装。

The [bundled index](../../puzuo/starters/index.json) lists the example source project. Copy it to a shared directory with one entry per distribution and release. Map entry point names to component paths under `sources`. For a binary release include a `wheel` path relative to the index directory and a trusted 64-digit hexadecimal `sha256`. Run `puzuo components index --index /path/to/index.json --verify` to compare each wheel with the digest, distribution name, version, source pins and local dependencies. Source-only entries receive format checks.

Set `PUZUO_INDEX` or pass `--index` to any index command. Search matches package, summary, source or component and prefers the latest Puzuo-compatible match. Use `info` for all versions and recipe pins. `outdated` checks installed packs against that file and skips prereleases for stable installs. Browsing stays offline and never imports or installs indexed code. Follow the explicit inspection and installation steps above.
