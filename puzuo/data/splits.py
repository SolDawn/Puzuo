"""Prepare and reuse the training and evaluation views of a dataset."""

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from stat import S_ISREG
from tempfile import TemporaryDirectory

from ..cache import cache_root, cache_session
from ..core.catalog import using_components
from ..core.contracts import Conflict, DiagnosticError
from ..core.templates import DecisionPrompt
from ..formats import RUN_FILE
from ..recipe.assembly import compile_recipe, encode_spec, require_assembly
from ..recipe.configuration import DATA_DEFAULTS, file_sha256
from ..recipe.fingerprints import source_digest, stage_components, versions
from .prepare import prepare_file, prepared_header
from .prepared import check_base

PREPARATION_FIELDS = (
    "format_id",
    "question_layout",
    "body",
    "prompt",
    "types",
    "labels",
    "label_tokens",
    "max_prompt_tokens",
    "question_schema",
    "attention",
    "readout",
    "readout_options",
)
PREPARATION_MODULES = (
    "core/tasks.py",
    "core/pointwise.py",
    "core/templates.py",
    "core/readouts.py",
    "core/settings.py",
    "core/extensions.py",
    "core/catalog.py",
    "data/prepare.py",
    "data/prepared.py",
    "data/records.py",
    "data/sources.py",
    "data/sequence.py",
    "data/splits.py",
    "core/joint.py",
)
PREPARATION_PACKAGES = ("transformers", "tokenizers", "Jinja2")


@dataclass
class PreparedModel:
    assembly: object
    header: dict
    splits: dict[str, Path]
    data_files: dict
    specification: dict
    options: dict


def split_digests(by_size, fingerprint, duplicate):
    digests = {}
    for group in by_size.values():
        if not fingerprint and len(group) == 1:
            continue
        hashes = {}
        for split, source in group:
            digest = file_sha256(source)
            if digest in hashes:
                duplicate(split, hashes[digest], "contain identical JSONL data")
            hashes[digest] = split
            digests[source] = digest
    return digests


def check_data_files(experiment, *, fingerprint=False):
    files, identities = {}, {}
    by_size = defaultdict(list)

    def duplicate(split, other, reason):
        raise DiagnosticError(
            Conflict(
                "data.duplicate_split",
                "data",
                f"data.{split} and data.{other} {reason}",
                fields=(f"data.{split}", f"data.{other}"),
            )
        )

    from .sources import source_paths, combined_digest

    def register(split, source):
        try:
            info = source.stat()
        except FileNotFoundError:
            info = None
        if info is None or not S_ISREG(info.st_mode):
            raise DiagnosticError(
                Conflict(
                    "data.missing",
                    "data",
                    f"data.{split}: expected a JSONL file at {source}",
                    fields=(f"data.{split}",),
                )
            )
        identity = (info.st_dev, info.st_ino)
        if identity in identities:
            duplicate(
                split, identities[identity], f"point to the same JSONL file ({source})"
            )
        identities[identity] = split
        by_size[info.st_size].append((split, source))

    members = {}
    for split, source in experiment.data_files.items():
        if source is None:
            continue
        reader = getattr(experiment, "data", {}).get("readers", {}).get(split)
        paths = source_paths(source, reader)
        files[split] = {"source": str(source)}
        members[split] = paths
        for path in paths:
            register(split, path)

    digests = split_digests(by_size, fingerprint, duplicate)
    for split, paths in members.items():
        if all(path in digests for path in paths):
            files[split]["sha256"] = combined_digest([digests[path] for path in paths])
            if len(paths) > 1:
                files[split]["files"] = [
                    {"source": str(path), "sha256": digests[path]} for path in paths
                ]
    return files


@cache_session()
def prepare_model(model, base, *, inspect_model=False, device=None):
    with using_components(model.experiment.component_code):
        return _prepare_model(model.experiment, base, inspect_model, device)


def _prepare_model(experiment, base, inspect_model, device):
    data_files = check_data_files(experiment, fingerprint=True)
    plan = require_assembly(
        compile_recipe(experiment, base, inspect_model=inspect_model, device=device)
    )
    preparation = {
        "preparation_runtime": versions(PREPARATION_PACKAGES),
        "components": stage_components(plan.spec, "preparation"),
        "preparation_code": source_digest(PREPARATION_MODULES, semantic=True),
    }
    content = preparation_content(plan.spec, preparation)
    header = prepared_header(plan, base, content)
    paths, split_options = {}, {}
    for split, source in experiment.data_files.items():
        if source is None:
            continue
        evaluation = split_data_options(
            plan.data, plan.spec["deployment"], training=False, split=split
        )
        views = {split: evaluation}
        if split == "train":
            views["train"] = split_data_options(
                plan.data, plan.spec["deployment"], training=True
            )
            if views["train"] != evaluation:
                views["train-evaluation"] = evaluation
        for view, options in views.items():
            split_options[view] = options
            paths[view] = cached_split(
                source,
                data_files[split]["sha256"],
                content,
                header,
                options,
                lambda: plan.template,
            )
    return PreparedModel(plan, header, paths, data_files, preparation, split_options)


def split_data_options(data, deployment, *, training, split=None):
    options = (
        dict(data)
        if training
        else {
            **DATA_DEFAULTS,
            "seed": data["seed"],
            "preprocess_workers": data.get("preprocess_workers", 0),
            "group_material": False,
            "choice_strategy": deployment["choice_strategy"],
            "choice_pair_fraction": data["evaluation_pair_fraction"],
        }
    )
    options.pop("readers", None)
    if reader := data.get("readers", {}).get("train" if training else split):
        options["reader"] = reader
    options.pop("evaluation_pair_fraction")
    options.pop("max_prompt_tokens")
    return options


def preparation_content(spec, metadata):
    if (
        network := spec.get("components", {})
        .get("head", {})
        .get("graph", {})
        .get("network")
    ):
        metadata = {
            **metadata,
            "network_sources": [s["source"] for s in network["inputs"]],
        }
    return encode_spec(
        {**{key: spec[key] for key in PREPARATION_FIELDS if key in spec}, **metadata}
    )


def prepared_cache_path(header, options, digest):
    prepared = {**header, "preparation": {**options, "source_sha256": digest}}
    key = hashlib.sha256(encode_spec(prepared)).hexdigest()
    return cache_root() / "prepared" / key / "data.jsonl"


def cached_split(source, digest, content, header, options, build_template):
    preparation = {**options, "source_sha256": digest}
    expected = {**header, "preparation": preparation}
    output = prepared_cache_path(header, options, digest)
    entry = output.parent
    cache = entry.parent
    spec = entry / "preparation.json"
    if not entry.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache, prefix=".prepare-") as directory:
            pending = Path(directory) / "entry"
            prepare_file(
                source,
                pending / output.name,
                pending / spec.name,
                build_template(),
                content,
                header,
                options,
                source_sha256=digest,
            )
            try:
                pending.rename(entry)
            except OSError:
                if not entry.is_dir():
                    raise
    with output.open(encoding="utf-8") as stream:
        if json.loads(stream.readline()) != expected or spec.read_bytes() != content:
            raise ValueError(f"prepared cache entry does not match its key: {entry}")
    return output


def prepare_run_data(run, definition, path, digest, options, base):
    header = definition["prepared_header"]
    content = preparation_content(definition["decision"], definition["preparation"])
    if hashlib.sha256(content).hexdigest() != header["spec_sha256"]:
        raise ValueError(
            f"{run / RUN_FILE}: preparation configuration differs from the saved fingerprint"
        )

    def template():
        from transformers import AutoTokenizer

        preparation = definition["preparation"]
        if preparation["preparation_runtime"] != versions(
            PREPARATION_PACKAGES
        ) or preparation["preparation_code"] != source_digest(
            PREPARATION_MODULES, semantic=True
        ):
            raise ValueError(
                f"{run}: rebuilding prepared data requires the original Puzuo and tokenizer environment"
            )
        weights = base if base is not None else Path(definition["base"]["path"])
        check_base(weights, header)
        tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True)
        return DecisionPrompt(tokenizer, definition["decision"])

    return cached_split(path, digest, content, header, options, template)
