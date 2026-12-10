# Contributing to Puzuo · 贡献指南

Use the [code of conduct](CODE_OF_CONDUCT.md) in project spaces and [report security issues privately](SECURITY.md). For general defects, open an issue with the command, a small recipe and synthetic data, the expected behavior, and relevant environment details.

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
| Backbone adapters, core readouts and component interfaces | `puzuo/core/` |
| Project heads, templates and label tables | Root `components/` |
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

When updating a shipped component, refresh its SHA-256 in `components/.puzuo-bundled.json`. If the shipped file list changes, update the package-data list in `pyproject.toml` as well. The wheel takes those files from the root directory.

## Add a readout

Implement and register the readout in `puzuo/core/readouts.py`. Add its name to the recipe and deployment schemas and test the layouts and attention modes that use it.

## Add a question type

Implement the type in `puzuo/core/tasks.py` and register it in `CORE_TASKS`. Update the question type enum in `puzuo/schemas/training.schema.json`, add its answer codes to the bundled label table, and test input validation, training and decoding. The registry supplies both `puzuo components list` and the default recipe `types` selection.

## Add a supported backbone

Implement the adapter and register its checkpoint `model_type` in `BUILTINS` in [puzuo/core/backbones.py](puzuo/core/backbones.py). For a composite checkpoint, resolve its text decoder and register both identifiers with the same adapter. Declare the supported attention modes, packed modes and LoRA targets. Include a tiny local checkpoint test covering validation, training, export and inference, plus tests for any new attention behavior. Submit the implementation and tests together in a pull request.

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

The source suite runs the bundled example with tiny offline weights and checks inference for all three task types. The component matrix discovers files in the root `components/` and runs the compatible and incompatible assembly cases. CI requires 80% combined coverage. For new modules, add them to the mypy file list if their package is outside the checked paths. For component changes, run `puzuo check` with a representative sample and inspect the selected options, rendered text, token count, and output shape.

For a release, check `__version__` in `puzuo/__init__.py` and record user-facing changes in [CHANGELOG.md](CHANGELOG.md). The CI workflow tests the installed wheel and checks which recipe and data files enter the source distribution. If publishing model weights, record the base checkpoint and weight hashes, dataset splits, evaluation results, and deployment format. [CI workflow](.github/workflows/ci.yml)

## Open a pull request

- Describe the affected command or recipe and the intended behavior.
- Include the smallest reproducible sample and list the checks you ran.
- Update the relevant configuration or artifact documentation when changing a public field or file format.

For model configuration and project components, see the [user guide](docs/en/README.md).
中文使用说明见 [铺作使用指南](docs/zh/README.md)。
