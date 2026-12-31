# Contributing to Puzuo · 贡献指南

[Setup](#work-from-the-source-tree) · [Components](#add-components) · [Checks](#verify-a-change) · [Pull requests](#open-a-pull-request) · [Releases](#publishing-a-stable-release)

| Contribution · 贡献方向 | Where to start · 从这里开始 |
| --- | --- |
| Report a bug · 问题反馈 | [GitHub Issues](https://github.com/SolDawn/Puzuo/issues/new/choose) · [Private security reports / 私密安全报告](SECURITY.md) |
| Recipes and components · 配方与组件 | [Recipes / 配方库](recipes/README.md) · [Extension guide](docs/en/components.md) · [组件扩展](docs/zh/components.md) |
| Framework docs · 框架文档 | [English](docs/en/README.md) · [简体中文](docs/zh/README.md) |
| Online guides · 官网教程 | [Puzuo/puzuo.github.io](https://github.com/Puzuo/puzuo.github.io/blob/main/CONTRIBUTING.md) |

Use the [code of conduct](CODE_OF_CONDUCT.md) in project spaces and [report security issues privately](SECURITY.md). For general defects, open an issue with the command, a small recipe and synthetic data, the expected behavior, and relevant environment details.

New to the codebase? Start with the [architecture overview](docs/en/architecture.md) ([中文版](docs/zh/architecture.md)) for the data flow, module layout and extension points.

## Work from the source tree

The Python package is the root-level `puzuo/` directory. From the repository root, install Puzuo with the development tools for builds, coverage, linting and type checking. Use a PyTorch build appropriate for your machine.

```bash
pip install -e '.[dev]'
```

| Change area | Where to work |
| --- | --- |
| Recipe loading, compatibility checks and assembly | `puzuo/recipe/` |
| CLI dispatch and scaffolding | `puzuo/cli/`, `puzuo/starters/` |
| Recipe and training record schemas | `puzuo/schemas/` |
| Component loading, validation and shared execution contracts | `puzuo/core/` |
| Shipped implementations and project extensions | Root `components/` |
| Model export and inference | `puzuo/export.py`, `puzuo/artifacts/`, `puzuo/inference.py` |
| Mixed-task example and sample data | `recipes/example/model.yaml` and `data/example/` |
| JSONL validation, tokenization and split reuse | `puzuo/data/` |
| Training loop and checkpoint writing | `puzuo/training/` |
| Run snapshots, checkpoint discovery and evaluation reports | `puzuo/runs/` |
| Artifact and extension versions | `puzuo/formats.py` |

Use `recipes/<name>/model.yaml` for local recipes and `data/<name>/` for their JSONL data. In `model.yaml`, reference those files under `data` with paths relative to the recipe. The `example/` subdirectories contain the public walkthrough recipe and synthetic data.

## Add components

Put project implementations in the root `components/` directory. Every Python entry file uses a `COMPONENTS` dictionary with one or more public names and their zero-argument factories, for example `COMPONENTS = {"my-head": MyHead}`. Components declare `interface_version = 1`. Use the public name in `model.yaml`. A package exports `COMPONENTS` from `__init__.py` and uses relative imports within the package. Public names must be unique within a category.

- A head implements `HeadFactory` from `puzuo.api`. Candidate heads also implement `score_candidates(module, features)`.
- Templates declare their public name in the opening Puzuo comment. Label JSON files declare a top-level `name` and a `labels` mapping from task names to arrays of answer codes.

When the shipped file list changes, update `DEFAULT_COMPONENT_FILES` in `puzuo/core/component_manifest.py` and package data in `pyproject.toml`. The wheel takes those files from the root directory.

## Add a readout

Use `puzuo components new readout my-pooling`. Implement the pooling protocol from [puzuo.plugins](puzuo/plugins.py). Test the supported layouts, masks and attention modes.

## Add a question type

Start with `puzuo components new task route` and implement the options, target and decoding rules under `components/tasks/`. Supply a matching label table, select `tasks: [route]` and run `puzuo components test task route --recipe path/to/model.yaml`. See [the full catalog](docs/en/platform.md) for other hooks.

## Add a supported backbone

Create a file or package under `components/backbones/` with `puzuo components new backbone my-adapter`. Declare `model_types` and export a literal `COMPONENTS` mapping. Test with `puzuo components test backbone my-adapter --weights PATH`. For a composite checkpoint, resolve its text decoder and register both identifiers with the same adapter. Declare the supported attention modes, packed modes and LoRA targets. Include a tiny local checkpoint test covering validation, training, export and inference, plus tests for any new attention behavior. Submit the implementation and tests together in a pull request.

Users select the checkpoint directory with `backbone.path`. Puzuo selects the adapter from the checkpoint metadata. Joint layout and per-question readout use the same code across adapters. Add the text decoder to the offline fixtures so the joint visibility test exercises later-question context and padding isolation on real layers.

Artifact formats and plugin interface versions are defined in [puzuo/formats.py](puzuo/formats.py).

## Verify a change

```bash
python -m ruff check .
python -m ruff format --check .
python -m mypy
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 python -m coverage run -m unittest discover -s tests -v
python -m coverage report
git diff --check
```

The source suite runs the bundled example with tiny offline weights and checks inference for all three task types. The component matrix discovers files in the root `components/` and runs the compatible and incompatible assembly cases. Full CI requires 80% combined coverage. For new modules, add them to the mypy file list if their package is outside the checked paths. For component changes, run `puzuo check` with a representative sample and inspect the selected options, rendered text, token count, and output shape.

### GitHub Actions checks

- Pushes to `main` and pull requests check local documentation links, SVG syntax and source distribution contents. Changes limited to documentation, artwork or license metadata stop there.
- Other changes also test one pinned Python environment. The quick suite checks the installed CLI, lint, formatting, assembly, training, resume, export and inference.
- Use **Actions → CI → Run workflow** for the full suite, especially before merging dependency or architecture changes. This tests pinned Python 3.11 and 3.12 environments and the newest allowed dependencies on 3.12, including coverage, type checks, ONNX and Chromium across the matrix. A manual run never publishes a package. Stable releases run the full suite before the PyPI upload.

For a release, check `__version__` in `puzuo/__init__.py` and record user-facing changes in [CHANGELOG.md](CHANGELOG.md). The CI workflow tests the installed wheel and checks which recipe and data files enter the source distribution. If publishing model weights, record the base checkpoint and weight hashes, dataset splits, evaluation results, and deployment format. [CI workflow](.github/workflows/ci.yml)

## Open a pull request

- Describe the affected command or recipe and the intended behavior.
- Include the smallest reproducible sample and list the checks you ran.
- Update the relevant configuration or artifact documentation when changing a public field or file format. Update `docs/en/` and `docs/zh/` together; website prose lives in the separate [`Puzuo/puzuo.github.io/handbook/`](https://github.com/Puzuo/puzuo.github.io/tree/main/handbook).

For model configuration and project components, see the [user guide](docs/en/README.md) ([中文文档索引](docs/zh/README.md)).

## Workbench and release checks

The workbench uses browser ES modules under `puzuo/dashboard/static/`. Run `puzuo dashboard .` for local development. Test both languages, both themes, a small viewport, a project without weights and a read-only session. Full CI runs [the browser smoke test](.github/tests/dashboard.mjs) against the installed wheel in a temporary project. Run that script with Node, Playwright Core and Chromium. Set `CHROME` to use an existing Chromium binary.

### Publishing a stable release

The GitHub README and the [PyPI description](PYPI.md) have different audiences. Keep the package page self-contained and use absolute HTTPS links. The installed wheel test checks that these links work outside a checkout.

Before tagging a release, run **Actions → CI → Run workflow** on the intended commit. Check the three environments and run the [offline demo](examples/offline_demo.py) against the built wheel. Manual CI does not upload to PyPI.

1. Confirm the version in `puzuo/__init__.py` and the changelog. Prepare the release body in `.github/releases/` (see [v1.0.0](.github/releases/v1.0.0.md)). Check the wheel and source distribution with `python -m build` and `python -m twine check --strict dist/*` in a clean checkout.
2. Restrict the GitHub environment `pypi` to release tags matching `v*`. In the [PyPI publisher settings](https://pypi.org/manage/project/puzuo/settings/publishing/), verify the GitHub owner `SolDawn`, repository `Puzuo`, workflow filename `release.yml` and environment `pypi`. Use [Trusted Publishing](https://docs.pypi.org/trusted-publishers/adding-a-publisher/) without an API token in the repository.
3. When ready to publish, use a stable GitHub Release on the public `SolDawn/Puzuo` repository. Its tag must match the package version, including the leading `v`. The [workflow](.github/workflows/release.yml) runs CI and package checks before requesting a short-lived PyPI identity. Private repositories, forks, drafts, prereleases and standalone tag pushes cannot trigger this upload.
4. Check the new version on [PyPI](https://pypi.org/project/puzuo/). In a fresh environment, install that exact version, run `python -m pip check` and check `puzuo --help` outside the checkout.

## Share a component pack

Follow the [pack example and local index guide](examples/component-pack/README.md). Include the source, release version, supported Puzuo range, entry point names, component paths, a minimal recipe and contract tests. Run the pack and recipe checks in a fresh environment. Keep wheels outside Git. When sharing binaries, publish the expected digest through a trusted channel and check the local index with `puzuo components index --verify --index path/to/index.json`.
