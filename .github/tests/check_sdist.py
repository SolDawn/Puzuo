from pathlib import Path
from tarfile import open

(source,) = Path("dist").glob("*.tar.gz")
with open(source) as archive:
    files = {entry.name.partition("/")[2] for entry in archive if entry.isfile()}

expected = {
    "examples/exporter/components/exporters/traced.py",
    "data/example/train.jsonl",
    "data/example/validation.jsonl",
    "recipes/example/model.yaml",
    "recipes/example/request.json",
    "recipes/sequence/native.yaml",
    "experiments/example/experiment.yaml",
}
for recipe in (
    "binary-classification",
    "candidate-ranking",
    "ordinal-scoring",
    "multiple-choice",
    "frozen-backbone",
    "full-finetuning",
    "multi-gpu",
    "multi-task",
    "quickstart",
    "lora",
    "assembly",
    "mixed-decisions",
    "sequence",
    "dual-tower",
    "hybrid",
    "cross-model",
    "siamese-retrieval",
    "cross-encoder",
    "textcnn",
    "gqa-encoder",
    "gated-fusion",
    "vision-language",
    "image-retrieval",
    "vision-fusion",
):
    expected.update(
        f"recipes/{recipe}/{name}" for name in ("model.yaml", "request.json")
    )
    if recipe in {
        "binary-classification",
        "candidate-ranking",
        "ordinal-scoring",
        "multiple-choice",
        "sequence",
        "mixed-decisions",
        "dual-tower",
        "siamese-retrieval",
        "vision-language",
    }:
        expected.update(
            f"recipes/{recipe}/{name}.jsonl" for name in ("train", "validation")
        )
expected.add("recipes/README.md")
actual = {
    path
    for path in files
    if path.startswith(("data/", "recipes/", "experiments/", "examples/exporter/"))
}
docs = {"README.md", "README.zh-CN.md", "PYPI.md", "examples/offline_demo.py"}
docs.update(path.as_posix() for path in Path("docs").rglob("*.md"))
docs.update(
    path.as_posix()
    for path in Path(".github/assets").rglob("*")
    if path.suffix in {".svg", ".png"}
)
if missing := (expected | docs | {"components/heads/example_tanh.py"}) - files:
    raise SystemExit(f"Missing walkthrough files: {sorted(missing)}")
if unexpected := actual - expected:
    raise SystemExit(f"Found {len(unexpected)} unexpected data or recipe files")
