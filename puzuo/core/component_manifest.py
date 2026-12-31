"""Track bundled components by public name and their installed files by digest."""

from collections import defaultdict
from contextlib import contextmanager, nullcontext
from difflib import unified_diff
import hashlib
import os
from pathlib import Path
import re
from shutil import copy2
from tempfile import TemporaryDirectory

from .. import __version__
from ..recipe.configuration import definition, file_sha256
from ..formats import COMPONENTS_FORMAT
from .catalog import (
    BUNDLED_COMPONENTS,
    COMPONENT_NAME_PATTERN,
    PYTHON_GROUPS,
    SUFFIXES,
    component_files,
    python_entry,
)

MANIFEST_FILE = "components.yaml"
# Match the assets in the wheel. A source checkout can also have project-only files.
BUNDLED_BACKBONES = (
    "bert.py",
    "distilbert.py",
    "electra.py",
    "gemma3.py",
    "llama.py",
    "mistral.py",
    "phi3.py",
    "qwen2.py",
    "qwen3.py",
    "qwen3_5/__init__.py",
    "qwen3_moe.py",
    "qwen2_moe.py",
    "qwen3_next.py",
    "qwen3_5_moe.py",
    "roberta.py",
    "xlm-roberta.py",
    "token_table.py",
)
DEFAULT_COMPONENT_FILES = frozenset(
    {
        "heads/cosine.py",
        "attentions/standard.py",
        *(f"backbones/{entry}" for entry in BUNDLED_BACKBONES),
        "backbones/qwen3_5/kernels.py",
        "calibrators/standard.py",
        "callbacks/standard.py",
        "callbacks/tracking.py",
        "collators/standard.py",
        "exporters/standard.py",
        "losses/standard.py",
        "metrics/standard.py",
        "optimizers/standard.py",
        "processors/standard.py",
        "quantizers/standard.py",
        "runtimes/standard.py",
        "fusions/standard.py",
        "projectors/standard.py",
        "encoders/qwen35.py",
        "transforms/rgb.py",
        "blocks/standard.py",
        "blocks/attention.py",
        "blocks/local.py",
        "decoders/standard.py",
        "sources/standard.py",
        "packers/standard.py",
        "caches/standard.py",
        "backends/standard.py",
        "readouts/pooling.py",
        "samplers/standard.py",
        "schedulers/standard.py",
        "tasks/categorical.py",
        "tasks/decisions.py",
        "optimizers/advanced.py",
        "schedulers/advanced.py",
        "losses/advanced.py",
        "losses/retrieval.py",
        "distillers/standard.py",
        "tuners/standard.py",
        "tuners/efficient.py",
        "tuners/conditioning.py",
        "heads/linear.py",
        "heads/mixture.py",
        "heads/mlp.py",
        "heads/ordinal.py",
        "labels/standard.json",
        "templates/independent/independent.jinja",
        "templates/joint/joint.jinja",
    }
)


@contextmanager
def component_update_lock(root):
    if os.name == "nt":
        import msvcrt

        with (root / ".components.lock").open("a+b") as lock:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fd = os.open(root, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)


def component_paths(root):
    return {
        path.relative_to(root).as_posix()
        for group in SUFFIXES
        for path in (root / group).rglob("*")
        if (path.is_file() or path.is_symlink())
        and not path.name.endswith((".pyc", ".pyo"))
        and all(
            not part.startswith(".") and part != "__pycache__"
            for part in path.relative_to(root).parts
        )
    }


def allowed_path(name):
    # Previously recorded files can belong to a group the bundle no longer ships.
    if not isinstance(name, str) or "\\" in name or "\0" in name:
        return False
    path = Path(name)
    return (
        not path.is_absolute()
        and path.as_posix() == name
        and (name == "README.md" or len(path.parts) >= 2)
        and all(
            not part.startswith(".") and part != "__pycache__" for part in path.parts
        )
    )


def read_manifest(root):
    path = root / MANIFEST_FILE
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError(f"{path}: expected a regular component manifest file")
    if not path.is_file():
        return None
    manifest = definition(path)
    components, files = manifest.get("components"), manifest.get("files")
    if (
        manifest.get("format") != COMPONENTS_FORMAT
        or not isinstance(manifest.get("source_version"), str)
        or not isinstance(components, dict)
        or not isinstance(files, dict)
    ):
        raise ValueError(f"{path}: expected a {COMPONENTS_FORMAT} manifest")
    for name, item in files.items():
        if (
            not allowed_path(name)
            or not isinstance(item, dict)
            or set(item) != {"sha256"}
            or (
                item["sha256"] is not None
                and (
                    not isinstance(item["sha256"], str)
                    or not re.fullmatch(r"[0-9a-f]{64}", item["sha256"])
                )
            )
        ):
            raise ValueError(f"{path}: invalid baseline for {name!r}")
    for name, item in components.items():
        group, _, public_name = (
            name.partition("/") if isinstance(name, str) else ("", "", "")
        )
        source = item.get("source") if isinstance(item, dict) else None
        if (
            not COMPONENT_NAME_PATTERN.fullmatch(group)
            or not COMPONENT_NAME_PATTERN.fullmatch(public_name)
            or not allowed_path(source)
            or Path(source).parts[0] != group
            or source not in files
        ):
            raise ValueError(f"{path}: invalid component baseline for {name!r}")
    return manifest


def file_state(root, name):
    path = root
    for part in Path(name).parts:
        if path.exists() and not path.is_dir():
            return "blocked", None
        path = path / part
        if path.is_symlink():
            return "blocked", None
    if path.is_file():
        return "file", file_sha256(path)
    return ("blocked" if path.exists() else "missing"), None


def bundled_hashes(bundled):
    entries = {}
    paths = (
        DEFAULT_COMPONENT_FILES
        if bundled == BUNDLED_COMPONENTS
        else component_paths(bundled)
    )
    for name in sorted(paths):
        if not allowed_path(name):
            raise ValueError(f"invalid bundled component path: {name!r}")
        state, digest = file_state(bundled, name)
        if state != "file":
            raise ValueError(f"{bundled / name}: expected a regular bundled file")
        entries[name] = digest
    return entries


def atomic_write(path, content, *, existing, guard=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".components-") as directory:
        pending = Path(directory) / path.name
        pending.write_bytes(content)
        if guard is not None and not guard():
            raise FileExistsError(f"{path}: changed while updating")
        if existing:
            pending.chmod(path.stat().st_mode & 0o777)
            pending.replace(path)
        else:
            os.link(pending, path)


def write_manifest(root, components, files, *, existing):
    import yaml  # type: ignore[import-untyped]

    manifest = {
        "format": COMPONENTS_FORMAT,
        "source_version": __version__,
        "components": {
            name: {"source": source} for name, source in sorted(components.items())
        },
        "files": {name: {"sha256": digest} for name, digest in sorted(files.items())},
    }
    atomic_write(
        root / MANIFEST_FILE,
        yaml.safe_dump(manifest, sort_keys=False).encode(),
        existing=existing,
    )


def init_components(destination, bundled):
    destination = destination.expanduser().absolute()
    if destination.exists() or destination.is_symlink():
        raise ValueError(
            f"component directory already exists: {destination}; use puzuo components status or puzuo components update"
        )
    files = bundled_hashes(bundled)
    components = bundled_components(bundled, files)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".components-") as directory:
        staging = Path(directory) / "components"
        for group in SUFFIXES:
            (staging / group).mkdir(parents=True)
        for name, digest in files.items():
            path = staging / name
            path.parent.mkdir(parents=True, exist_ok=True)
            copy2(bundled / name, path)
            if file_sha256(path) != digest:
                raise ValueError(
                    f"{bundled / name}: bundled file changed during initialization"
                )
        write_manifest(staging, components, files, existing=False)
        staging.rename(destination)


def compare_file(known, baseline, local_state, local, offered):
    if offered is None:
        return "removed-upstream" if known else "local-only"
    if local_state == "blocked":
        return "conflict"
    if local_state == "missing":
        return "deleted-locally" if known else "add-available"
    if local == offered:
        return "up-to-date"
    if not known or baseline is None:
        return "conflict"
    if offered == baseline:
        return "modified-locally"
    return "update-available" if local == baseline else "conflict"


def component_sources(root, *, strict=False, included=None):
    sources = defaultdict(set)
    for group in SUFFIXES:
        for item in component_files(root, group):
            entry = python_entry(item.path) if group in PYTHON_GROUPS else item.path
            source = entry.relative_to(root).as_posix()
            if included is not None and source not in included:
                continue
            if item.error is not None:
                if strict:
                    raise ValueError(f"{item.path}: {item.error}")
                continue
            for name in item.declarations:
                sources[f"{group}/{name}"].add(source)
    return sources


def bundled_components(root, files):
    result = {}
    for name, sources in component_sources(root, strict=True, included=files).items():
        if len(sources) != 1:
            raise ValueError(
                f"{root}: multiple implementations for {name}: {', '.join(sorted(sources))}"
            )
        result[name] = next(iter(sources))
    return result


def files_for_source(source, files):
    path = Path(source)
    if (
        len(path.parts) == 3
        and path.parts[0] in PYTHON_GROUPS
        and path.name == "__init__.py"
    ):
        prefix = path.parent.as_posix() + "/"
        return {name for name in files if name.startswith(prefix)}
    return {source} if source in files else set()


def upstream_moves(baseline, offered):
    links = defaultdict(set)
    old_sources, new_sources = set(baseline.values()), set(offered.values())
    for name in baseline.keys() & offered.keys():
        before, after = baseline[name], offered[name]
        if before != after:
            links[before].add(after)
            links[after].add(before)
    remaining = set(links)
    while remaining:
        paths, pending = set(), [min(remaining)]
        while pending:
            path = pending.pop()
            if path in paths:
                continue
            paths.add(path)
            pending.extend(links[path] - paths)
        remaining -= paths
        yield paths & old_sources, paths & new_sources


def install_move(root, bundled, old_files, new_files, offered, states):
    added, removed = [], []
    try:
        for name in sorted(new_files):
            if states[name] == ("missing", None):
                install_file(root, bundled, name, offered[name], states[name])
                added.append(name)
        if any(
            file_state(root, name) != ("file", offered[name]) for name in new_files
        ) or any(file_state(root, name) != states[name] for name in old_files):
            raise FileExistsError("component sources changed while moving")
        for name in sorted(old_files):
            if states[name][0] == "missing":
                continue
            path = root / name
            content, mode = path.read_bytes(), path.stat().st_mode & 0o777
            path.unlink()
            removed.append((path, content, mode))
    except OSError:
        for path, content, mode in reversed(removed):
            atomic_write(path, content, existing=False)
            path.chmod(mode)
        for name in reversed(added):
            if file_state(root, name) == ("file", offered[name]):
                (root / name).unlink()
        return False
    return True


def install_file(root, bundled, name, target, state):
    content = (bundled / name).read_bytes()
    if hashlib.sha256(content).hexdigest() != target:
        raise FileExistsError(f"{bundled / name}: bundled file changed during update")
    atomic_write(
        root / name,
        content,
        existing=state[0] == "file",
        guard=lambda: file_state(root, name) == state,
    )


def file_report(path, status, baseline, local, offered):
    return {
        "path": path,
        "status": status,
        "baseline_sha256": baseline,
        "local_sha256": local,
        "bundled_sha256": offered,
    }


def reconcile_moves(
    root,
    bundled,
    previous,
    current,
    baseline,
    offered,
    local_sources,
    local_paths,
    *,
    update,
):
    rows, installed, moved = {}, {}, set()
    for before, after in upstream_moves(previous, current):
        old_files = set().union(
            *(files_for_source(source, baseline) for source in before)
        )
        new_files = set().union(
            *(files_for_source(source, offered) for source in after)
        )
        local_files = set().union(
            *(files_for_source(source, local_paths) for source in before)
        )
        states = {name: file_state(root, name) for name in old_files | new_files}
        replacement_installed = all(
            states[name] == ("file", offered[name]) for name in new_files
        )
        safe = (
            not (old_files & offered.keys() or new_files & baseline.keys())
            and local_files <= old_files
            and all(
                states[name] == ("file", baseline[name])
                or (replacement_installed and states[name] == ("missing", None))
                for name in old_files
            )
            and all(
                states[name] in {("missing", None), ("file", offered[name])}
                for name in new_files
            )
            and all(
                local_sources.get(key, set()) <= {previous.get(key), source}
                for key, source in current.items()
                if source in after
            )
        )
        if safe and update:
            safe = install_move(root, bundled, old_files, new_files, offered, states)
        if safe and update:
            installed.update({name: offered[name] for name in new_files})
            moved.update(old_files)
        for name in sorted(old_files | new_files):
            status = ("moved" if update else "move-available") if safe else "conflict"
            rows[name] = file_report(
                name, status, baseline.get(name), states[name][1], offered.get(name)
            )
    return rows, installed, moved


def local_rename_conflicts(previous, current, baseline, offered, local_sources):
    conflicts = set()
    for name, source in previous.items():
        local = local_sources.get(name, set())
        if current.get(name) != source or len(local) != 1 or source in local:
            continue
        owned = files_for_source(source, baseline) | files_for_source(source, offered)
        changed = {path for path in owned if baseline.get(path) != offered.get(path)}
        if changed:
            conflicts.update(changed | {source})
    return conflicts


def component_status(root, bundled, *, update=False, prune=False):
    if update and root == bundled:
        raise ValueError(
            "puzuo components update expects a project component directory"
        )
    with component_update_lock(root) if update else nullcontext():
        return reconcile_components(root, bundled, update=update, prune=prune)


def protected_component_files(root, previous, current, baseline, local_paths):
    protected = set()
    for source in set(previous.values()):
        owned = files_for_source(source, baseline)
        if (
            files_for_source(source, local_paths) - owned
            or any(
                file_state(root, path)
                not in {("file", baseline[path]), ("missing", None)}
                for path in owned
            )
            or any(
                current.get(name) not in {None, source}
                for name, path in previous.items()
                if path == source
            )
        ):
            protected.update(owned)
    return protected


def describe_component_changes(previous, current, local_sources, rows):
    components, renames = {}, defaultdict(list)
    for name in sorted(previous.keys() | current.keys() | local_sources.keys()):
        before, upstream = previous.get(name), current.get(name)
        paths = sorted(local_sources.get(name, ()))
        local = paths[0] if len(paths) == 1 else None
        if len(paths) > 1:
            status = "conflict"
        elif (
            before
            and local
            and before != local
            and rows.get(local, {}).get("status") != "moved"
        ):
            if upstream and rows[upstream]["status"] == "conflict":
                status = "conflict"
            else:
                status = "renamed-local"
                renames[before, local].append(name.partition("/")[2])
        elif local and before is None and upstream is None:
            status = "local-only"
        else:
            source = upstream if upstream in rows else local or before
            status = rows.get(source, {}).get("status", "deleted-locally")
            if not local and status == "modified-locally":
                status = "deleted-locally"
        components[name] = {
            "status": status,
            "baseline_source": before,
            "local_sources": paths,
            "bundled_source": upstream,
        }
    return components, renames


def update_component_manifest(root, previous, current, recorded, rows, *, existing):
    sources = {name: source for name, source in previous.items() if source in recorded}
    for name, source in current.items():
        if source in recorded and rows[source]["status"] in {
            "up-to-date",
            "updated",
            "added",
            "moved",
        }:
            sources[name] = source
    sources = {
        name: source
        for name, source in sources.items()
        if current.get(name) == source
        or rows.get(source, {}).get("status") != "updated"
    }
    write_manifest(root, sources, recorded, existing=existing)
    return component_sources(root)


def reconcile_components(root, bundled, *, update, prune):
    manifest = read_manifest(root)
    offered = bundled_hashes(bundled)
    current = bundled_components(bundled, offered)
    previous = (
        {name: item["source"] for name, item in manifest["components"].items()}
        if manifest
        else {}
    )
    baseline = (
        {name: item["sha256"] for name, item in manifest["files"].items()}
        if manifest
        else dict.fromkeys(offered)
    )
    local_paths = component_paths(root)
    local_sources = component_sources(root)
    rows, installed, moved = reconcile_moves(
        root,
        bundled,
        previous,
        current,
        baseline,
        offered,
        local_sources,
        local_paths,
        update=update,
    )
    recorded = {
        name: digest for name, digest in baseline.items() if name not in moved
    } | installed
    if installed:
        local_sources = component_sources(root)
    rename_conflicts = local_rename_conflicts(
        previous, current, baseline, offered, local_sources
    )
    names_at_source = defaultdict(set)
    for name, source in current.items():
        names_at_source[source].add(name)
    protected = protected_component_files(
        root, previous, current, baseline, local_paths
    )

    for name in sorted((baseline.keys() | offered.keys() | local_paths) - rows.keys()):
        state, local = file_state(root, name)
        target = offered.get(name)
        if target is None and state == "missing":
            recorded.pop(name, None)
            continue
        status = compare_file(
            name in baseline, baseline.get(name), state, local, target
        )
        if name in rename_conflicts:
            status = "conflict"
        if status in {"add-available", "update-available"} and any(
            local_sources.get(key, set()) - {name} for key in names_at_source[name]
        ):
            status = "conflict"
        if update and status in {"update-available", "add-available"}:
            try:
                install_file(root, bundled, name, target, (state, local))
            except OSError:
                status = "conflict"
            else:
                status = "updated" if state == "file" else "added"
                recorded[name] = target
        elif update and status == "up-to-date":
            recorded[name] = target
        if (
            update
            and prune
            and status == "removed-upstream"
            and name not in protected
            and local is not None
        ):
            if file_state(root, name) == ("file", baseline[name]):
                (root / name).unlink(missing_ok=True)
                recorded.pop(name, None)
                status = "pruned"
        rows[name] = file_report(name, status, baseline.get(name), local, target)

    if update:
        local_sources = update_component_manifest(
            root, previous, current, recorded, rows, existing=manifest is not None
        )

    components, renames = describe_component_changes(
        previous, current, local_sources, rows
    )
    return {
        "directory": str(root),
        "source_version": __version__
        if update
        else manifest and manifest["source_version"],
        "bundled_version": __version__,
        "components": components,
        "files": [rows[name] for name in sorted(rows)],
        "renames": [
            {"from": before, "to": after, "components": names}
            for (before, after), names in sorted(renames.items())
        ],
    }


def component_diff(root, bundled, report):
    for entry in report["files"]:
        if entry["status"] in {"local-only", "up-to-date"}:
            continue
        name = entry["path"]
        if not any((entry["local_sha256"], entry["bundled_sha256"])):
            yield f"{name}: {entry['status']}"
            continue
        try:
            local = (
                (root / name).read_text(encoding="utf-8").splitlines()
                if entry["local_sha256"]
                else []
            )
            upstream = (
                (bundled / name).read_text(encoding="utf-8").splitlines()
                if entry["bundled_sha256"]
                else []
            )
        except UnicodeError:
            yield f"{name}: binary file ({entry['status']})"
            continue
        yield from unified_diff(
            local, upstream, f"project/{name}", f"bundled/{name}", lineterm=""
        )
