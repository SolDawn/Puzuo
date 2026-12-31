"""Create versioned snapshots and resolve the inputs saved with each run."""

from datetime import datetime, timezone
import socket
from errno import EACCES, EEXIST, EMLINK, ENOTEMPTY, EOPNOTSUPP, EPERM, EXDEV
import hashlib
import json
import os
from pathlib import Path
import re
from shutil import copyfile
from stat import S_ISREG
from tempfile import TemporaryDirectory
from uuid import uuid4

from .. import __version__
from ..cache import cache_root, cache_session
from ..core.catalog import (
    BUNDLED_COMPONENTS,
    registered_code,
    save_components,
    snapshot_components,
)
from ..core.extensions import verify_dependencies
from ..formats import DEFINITION_FORMAT, RUN_FILE
from ..recipe.assembly import encode_spec
from ..recipe.formatting import recipe_yaml
from ..recipe.configuration import DATA_SPLITS, definition as load_yaml, file_sha256
from ..recipe.fingerprints import extensions, package_digest, training_runtime, versions


def weight_stats(base):
    inventory = {}
    for file in sorted(base.iterdir()):
        if not file.name.endswith(
            (".safetensors", ".bin", ".safetensors.index.json", ".bin.index.json")
        ):
            continue
        stat = file.stat()
        if S_ISREG(stat.st_mode):
            inventory[file.name] = [
                stat.st_size,
                stat.st_mtime_ns,
                stat.st_ctime_ns,
                stat.st_dev,
                stat.st_ino,
            ]
    return inventory


def base_definition(base, *, expected=None, verified=None):
    stats = weight_stats(base)
    if expected is not None and expected.keys() != stats.keys():
        raise ValueError(f"base weights differ from the run definition: {base}")
    prior_stats = verified["weight_stats"] if verified else {}
    prior_weights = verified["weights"] if verified else {}
    weights = {}
    for name, signature in stats.items():
        digest = (
            prior_weights[name]
            if prior_stats.get(name) == signature
            else file_sha256(base / name)
        )
        if expected is not None and digest != expected[name]:
            raise ValueError(
                f"base weights differ from the run definition: {base / name}"
            )
        weights[name] = digest
    if weight_stats(base) != stats:
        raise ValueError(f"base weights changed while they were being checked: {base}")
    return {"path": str(base), "weights": weights, "weight_stats": stats}


def cache_weight_record(path, record):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent, prefix=".weights-") as pending:
            file = Path(pending) / path.name
            file.write_bytes(encode_spec(record))
            file.replace(path)
    except OSError:
        pass  # The checked fingerprints remain usable with a read-only cache.


def training_base_definition(base):
    """Reuse hashes of unchanged files when recording a new training version."""
    key = hashlib.sha256(os.fsencode(base)).hexdigest()
    cache = cache_root() / "verified-weights" / f"{key}.json"
    verified = None
    try:
        entry = json.loads(cache.read_bytes())
        record = entry["record"]
        if (
            record["path"] == str(base)
            and hashlib.sha256(encode_spec(record)).hexdigest() == entry["sha256"]
        ):
            verified = record
    except (OSError, ValueError, TypeError, KeyError):
        pass
    checked = base_definition(base, verified=verified)
    if checked != verified:
        cache_weight_record(
            cache,
            {
                "record": checked,
                "sha256": hashlib.sha256(encode_spec(checked)).hexdigest(),
            },
        )
    return checked


def publish_run(pending, output, identity):
    versions = (
        int(path.name[1:])
        for path in output.iterdir()
        if re.fullmatch(r"v[1-9][0-9]*", path.name)
    )
    number = max(versions, default=0) + 1
    while True:
        root = output / f"v{number}"
        (pending / RUN_FILE).write_text(
            recipe_yaml(
                {
                    **identity,
                    "version": number,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "owner": {"pid": os.getpid(), "host": socket.gethostname()},
                    "job_id": os.getenv("PUZUO_JOB_ID"),
                },
            ),
            encoding="utf-8",
        )
        try:
            # Publish a complete directory. Another trainer's published directory is nonempty.
            pending.rename(root)
        except OSError as exc:
            if exc.errno not in (EEXIST, ENOTEMPTY):
                raise
            number += 1
        else:
            return root


def create_run(model, base, prepared, *, training, resume=None, resume_controls=()):
    plan = prepared.assembly
    output = model.experiment.output_dir
    software = versions(
        ("puzuo", "torch", "transformers", "peft", "tokenizers", "Jinja2")
    )
    software["puzuo"] = __version__
    software["puzuo_source_sha256"] = package_digest()
    identity = {
        "format": DEFINITION_FORMAT,
        "model": str(model.sources["model"]),
        "name": model.name,
        "run_id": uuid4().hex,
        "decision": plan.spec,
        "decision_sha256": hashlib.sha256(plan.content).hexdigest(),
        "base": {
            **training_base_definition(base),
            "config_sha256": prepared.header["base_config_sha256"],
            "tokenizer": prepared.header["tokenizer_files_sha256"],
        },
        "data": prepared.data_files,
        "prepared": prepared.options,
        "snapshot_prepared": model.experiment.snapshot_prepared,
        "prepared_header": prepared.header,
        "preparation": prepared.specification,
        "prepared_sha256": prepared.header["spec_sha256"],
        "training": training,
        "training_runtime": training_runtime(),
        "software": software,
        "extensions": extensions(plan),
        "components": str(model.component_dir),
        "data_options": plan.data,
    }
    from ..core.ensemble import identities

    if extra := identities(plan.spec):
        identity["auxiliary_weights"] = extra
    if resume is not None:
        parent = resume.resolve().parent.parent
        saved = read_definition(parent)
        fixed = (
            "decision_sha256",
            "prepared",
            "prepared_sha256",
            "training_runtime",
            "extensions",
        )
        changes = [key for key in fixed if saved[key] != identity[key]]
        if identity.get("auxiliary_weights") != saved.get("auxiliary_weights"):
            changes.append("auxiliary_weights")
        if {k: v["sha256"] for k, v in saved["data"].items()} != {
            k: v["sha256"] for k, v in identity["data"].items()
        }:
            changes.append("data")
        if any(
            saved["base"].get(key) != value
            for key, value in identity["base"].items()
            if key not in {"weight_stats", "path"}
        ):
            changes.append("base")
        if any(
            saved["training"].get(key) != value
            for key, value in training.items()
            if key not in resume_controls
        ):
            changes.append("training")
        if changes:
            raise ValueError(
                f"resume definition differs in: {', '.join(changes)}; start a new run"
            )
        identity["resumed_from"] = str(resume.resolve())

    for field, path in model.sources.items():
        if file_sha256(path) != model.source_digests[field]:
            raise ValueError(
                f"{path} changed while preparing the run; start training again"
            )
    return write_run(output, identity, plan.component_code, prepared.splits)


def write_run(output, identity, component_code, views):
    identity.pop("launch_id", None)
    if (
        os.getenv("TORCHELASTIC_RUN_ID")
        and int(os.getenv("TORCHELASTIC_MAX_RESTARTS", "0")) > 0
    ):
        identity["launch_id"] = os.environ["TORCHELASTIC_RUN_ID"]
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output, prefix=".run-") as directory:
        pending = Path(directory) / "run"
        pending.mkdir()
        save_components(pending / "components", component_code)
        (pending / "logs").mkdir()
        if identity.get("snapshot_prepared", False):
            save_prepared_views(pending / "prepared", views)
        root = publish_run(pending, output, identity)
    return root


def save_prepared_views(directory, views):
    directory.mkdir()
    for view, source in views.items():
        dest = directory / f"{view}.jsonl"
        try:
            os.link(source, dest)
        except OSError as exc:
            if exc.errno not in (EXDEV, EPERM, EACCES, EMLINK, EOPNOTSUPP):
                raise
            copyfile(source, dest)


def read_definition(run):
    path = run / RUN_FILE
    saved = load_yaml(path)
    if saved.get("format") != DEFINITION_FORMAT:
        raise ValueError(f"{path}: expected {DEFINITION_FORMAT}")
    return saved


def run_components(run, definition):
    spec = definition["decision"]
    if hashlib.sha256(encode_spec(spec)).hexdigest() != definition["decision_sha256"]:
        raise ValueError(
            f"{run / RUN_FILE}: decision configuration differs from the saved fingerprint"
        )
    verify_dependencies(registered_dependencies(definition))
    manifest = spec["component_code"]
    bundled = set(definition.get("bundled_components", ()))
    if not bundled <= manifest.keys():
        raise ValueError(f"{run}: unknown bundled components in the run definition")
    bundled &= manifest.keys()
    code = snapshot_components(
        run / "components",
        {key: item for key, item in manifest.items() if key not in bundled},
    )
    for key in bundled:
        group, name = key.split("/", 1)
        installed = registered_code(BUNDLED_COMPONENTS, group, name)
        if installed is None or installed.manifest() != manifest[key]:
            raise ValueError(
                f"{run}: installed {key} differs from the saved run; "
                "restore the original Puzuo environment"
            )
        code[group, name] = installed
    return code


def registered_dependencies(definition):
    return {
        key: value
        for key, value in definition["extensions"].items()
        if "entry_point" in value
    }


def prepared_view_path(run, definition, view):
    if definition.get("snapshot_prepared", False):
        return run / "prepared" / f"{view}.jsonl"
    from ..data.splits import prepared_cache_path

    split = "train" if view == "train-evaluation" else view
    return prepared_cache_path(
        definition["prepared_header"],
        definition["prepared"][view],
        definition["data"][split]["sha256"],
    )


def saved_view(run, definition, view, *, base=None):
    split = "train" if view == "train-evaluation" else view
    if split not in DATA_SPLITS or view not in definition["prepared"]:
        raise ValueError(f"{run}: no {view} prepared view was configured")
    if not definition.get("snapshot_prepared", False):
        from ..data.splits import prepare_run_data

        data = definition["data"][split]
        return prepare_run_data(
            run,
            definition,
            Path(data["source"]),
            data["sha256"],
            definition["prepared"][view],
            base,
        )
    path = prepared_view_path(run, definition, view)
    preparation = {
        **definition["prepared"][view],
        "source_sha256": definition["data"][split]["sha256"],
    }
    with path.open("rb") as stream:
        if json.loads(stream.readline()) != {
            **definition["prepared_header"],
            "preparation": preparation,
        }:
            raise ValueError(f"{path}: prepared view differs from the run definition")
    return path


def run_split(run, definition, split, *, evaluation=False, base=None):
    if split not in definition["data"]:
        raise ValueError(f"{run}: no {split} split was configured")
    if evaluation and split == "train" and "train-evaluation" in definition["prepared"]:
        return saved_view(run, definition, "train-evaluation", base=base)
    return saved_view(run, definition, split, base=base)


@cache_session()
def run_base(definition, override, *, verify_weights=False):
    original = definition["base"]
    base = Path(override or original["path"]).expanduser().resolve()
    key = hashlib.sha256(encode_spec(original)).hexdigest()
    cache = cache_root() / "verified-weights" / f"{key}.json"
    verified = original["weight_stats"] if str(base) == original["path"] else {}
    if not verify_weights:
        try:
            saved = json.loads(cache.read_text(encoding="utf-8"))
            if (
                isinstance(saved, dict)
                and saved.get("path") == str(base)
                and saved.get("weights") == original["weights"]
                and isinstance(saved.get("weight_stats"), dict)
            ):
                verified = saved["weight_stats"]
        except (OSError, ValueError):
            pass
    checked = base_definition(
        base,
        expected=original["weights"],
        verified=None
        if verify_weights
        else {"weight_stats": verified, "weights": original["weights"]},
    )
    if checked["weight_stats"] != verified:
        cache_weight_record(cache, checked)
    return base
