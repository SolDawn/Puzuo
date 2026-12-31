"""Resolve component files and load the exact Python code selected by a model."""

import ast
from copy import copy, deepcopy
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
from uuid import uuid4
from weakref import finalize

from ..recipe.configuration import definition
from .kinds import SLOTS
from .settings import QUESTION_LAYOUTS
from .extensions import (
    INTERFACE_VERSIONS,
    check_interface_version,
    load_extension,
)

PACKAGE_DIR = Path(__file__).resolve().parents[1]
# The wheel packages the root assets under puzuo.components.
BUNDLED_COMPONENTS = (
    PACKAGE_DIR.parent
    if (PACKAGE_DIR.parent / "pyproject.toml").is_file()
    else PACKAGE_DIR
) / "components"
SUFFIXES = {s.group: s.suffix for s in SLOTS}
PYTHON_GROUPS = frozenset(s.group for s in SLOTS if s.suffix == ".py")
COMPONENT_NAME_PATTERN = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]*")
TEMPLATE_HEADER = re.compile(r"\A\{#-?[ \t]*puzuo[ \t]*\r?\n(.*?)-?#\}", re.DOTALL)


def component_name(name):
    if not isinstance(name, str) or not COMPONENT_NAME_PATTERN.fullmatch(name):
        raise ValueError(f"invalid component name {name!r}")
    return name


def python_entry(path):
    if path.is_dir():
        entry = path / "__init__.py"
        return entry if entry.is_file() else None
    return path if path.suffix == ".py" and path.is_file() else None


def assignment(body, name):
    for node in reversed(body):
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name
            for target in node.targets
        ):
            return node.value
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == name
        ):
            return node.value
    return None


def component_body(entry, content):
    try:
        return ast.parse(content, filename=str(entry)).body
    except (SyntaxError, UnicodeError) as exc:
        raise ValueError(f"{entry}: invalid Python component: {exc}") from exc


def component_declarations(entry, body):
    exports = assignment(body, "COMPONENTS")
    if not isinstance(exports, ast.Dict) or not exports.keys:
        raise ValueError(
            f'{entry}: declare a nonempty COMPONENTS = {{"name": Factory}} dictionary'
        )
    components = {}
    for key, factory in zip(exports.keys, exports.values):
        if not isinstance(key, ast.Constant):
            raise ValueError(f"{entry}: COMPONENTS requires literal component names")
        try:
            name = component_name(key.value)
        except ValueError as exc:
            raise ValueError(f"{entry}: COMPONENTS: {exc}") from exc
        if name in components:
            raise ValueError(f"{entry}: COMPONENTS declares {name!r} more than once")
        components[name] = factory
    return components


def read_component_declarations(path):
    entry = python_entry(path)
    if entry is None:
        raise ValueError(f"{path}: expected a Python component file or package")
    body = component_body(entry, entry.read_bytes())
    return body, component_declarations(entry, body)


def component_names(path):
    _, declarations = read_component_declarations(path)
    return tuple(declarations)


@dataclass(frozen=True)
class PythonComponentFile:
    path: Path
    body: list[ast.stmt]
    declarations: dict[str, ast.expr]
    error: str | None = None


def python_component_files(component_dir, group):
    files = []
    for path in component_entries(component_dir, group):
        try:
            body, declarations = read_component_declarations(path)
        except (OSError, ValueError) as exc:
            error = str(exc).removeprefix(f"{path}: ")
            files.append(PythonComponentFile(path, [], {}, error))
        else:
            files.append(PythonComponentFile(path, body, declarations))
    return files


@dataclass(frozen=True)
class DataComponentFile:
    path: Path
    declarations: tuple[str, ...]
    error: str | None = None


def template_header(body):
    match = TEMPLATE_HEADER.match(body)
    return (
        definition("template header", content=match[1].encode("utf-8")) if match else {}
    )


def json_component(path, *, content=None):
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate key {key!r}")
            result[key] = value
        return result

    try:
        document = json.loads(
            path.read_bytes() if content is None else content,
            object_pairs_hook=unique_keys,
        )
    except ValueError as exc:
        raise ValueError(f"{path}: invalid component JSON: {exc}") from exc
    if not isinstance(document, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return document


def declared_data_name(metadata, path):
    if "name" not in metadata:
        raise ValueError(f"{path}: declare a component name in the file")
    try:
        return component_name(metadata["name"])
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def data_component_name(group, path, *, content=None):
    if group == "templates":
        body = (path.read_bytes() if content is None else content).decode("utf-8")
        metadata = template_header(body)
    else:
        metadata = json_component(path, content=content)
    return declared_data_name(metadata, path)


def data_component_files(component_dir, group):
    files = []
    for path in component_entries(component_dir, group):
        try:
            name = data_component_name(group, path)
        except (OSError, ValueError) as exc:
            files.append(
                DataComponentFile(path, (), str(exc).removeprefix(f"{path}: "))
            )
        else:
            error = None
            if group == "templates":
                folders = path.relative_to(component_dir / group).parts[:-1]
                if len(folders) != 1 or folders[0] not in QUESTION_LAYOUTS:
                    error = "place the template in templates/independent/ or templates/joint/"
            files.append(DataComponentFile(path, (name,), error))
    return files


def component_files(component_dir, group):
    return (
        python_component_files(component_dir, group)
        if group in PYTHON_GROUPS
        else data_component_files(component_dir, group)
    )


def project_root(start=None):
    directory = Path.cwd() if start is None else Path(start).resolve()
    ancestors = (directory, *directory.parents)
    for ancestor in ancestors:
        if (
            (ancestor / ".git/HEAD").is_file()
            or (ancestor / ".git").is_file()
            or (ancestor / "pyproject.toml").is_file()
        ):
            return ancestor
    for ancestor in ancestors:
        # A new recipe may be checked in memory before recipes/ exists.
        if (ancestor / "recipes").is_dir() or ancestor / "recipes" in directory.parents:
            return ancestor
    return directory


def project_component_dir(start=None):
    path = project_root(start) / "components"
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        raise ValueError(f"{path}: expected a project components directory")
    return path


def active_component_dir(start=None):
    path = project_component_dir(start)
    return path if path.is_dir() else BUNDLED_COMPONENTS


def python_interface_version(body, factory):
    if not isinstance(factory, ast.Name):
        return None
    for node in body:
        if isinstance(node, ast.ClassDef) and node.name == factory.id:
            version = assignment(node.body, "interface_version")
            if isinstance(version, ast.Constant) and type(version.value) is int:
                return version.value
    return None


def list_components(component_dir, groups):
    for group in groups:
        files = component_files(component_dir, group)
        for file in files:
            row = {"group": group, "path": str(file.path)}
            if file.error is not None:
                yield {
                    **row,
                    "name": None,
                    "interface_version": None,
                    "error": file.error,
                }
                continue
            for name in file.declarations:
                version = (
                    python_interface_version(file.body, file.declarations[name])
                    if isinstance(file, PythonComponentFile)
                    else None
                )
                result = {**row, "name": name, "interface_version": version}
                if group == "templates":
                    result["question_layout"] = file.path.parent.name
                try:
                    component_source(component_dir, group, name, files=files)
                except ValueError as exc:
                    result["error"] = str(exc)
                yield result


def invalid_declaration_details(files):
    return "\n".join(
        f"  {file.path}: {file.error}" for file in files if file.error is not None
    )


def component_source(component_dir, group, name, *, files=None):
    if files is None:
        files = component_files(component_dir, group)
    choices = [file for file in files if name in file.declarations]
    if len(choices) > 1:
        raise ValueError(
            f"multiple implementations for {group}/{name}: {', '.join(str(file.path) for file in choices)}"
        )
    if not choices:
        return None
    file = choices[0]
    if file.error:
        raise ValueError(f"{file.path}: {file.error}")
    return file.path


def missing_component(component_dir, group, name, field, files):
    from .contracts import Conflict, DiagnosticError

    message = f"{field}: {group}/{name} was not found in {component_dir / group}"
    choices = sorted(
        {key for file in files if not file.error for key in file.declarations}
    )
    if choices:
        message += "\n  Available     " + ", ".join(choices)
    if details := invalid_declaration_details(files):
        message += f"\nFiles with invalid declarations:\n{details}"
    return DiagnosticError(
        Conflict("component.missing", field, message, fields=(field,))
    )


def component_file(component_dir, group, name, field):
    name = component_name(name)
    files = component_files(component_dir, group)
    path = component_source(component_dir, group, name, files=files)
    if path is None:
        raise missing_component(component_dir, group, name, field, files)
    return path


def component_entries(component_dir, group):
    root = component_dir.resolve()
    directory = component_dir / group
    if not directory.resolve().is_relative_to(root) or not directory.is_dir():
        return []
    if group in PYTHON_GROUPS:
        return sorted(
            path
            for path in directory.iterdir()
            if not path.name.startswith((".", "_"))
            and path.resolve().is_relative_to(root)
            and (entry := python_entry(path)) is not None
            and entry.resolve().is_relative_to(root)
        )
    pattern = "**/*.jinja" if group == "templates" else "*" + SUFFIXES[group]
    return sorted(
        path
        for path in directory.glob(pattern)
        if path.is_file() and path.resolve().is_relative_to(root)
    )


def relative_file(value):
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError("component files must be relative paths")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError("component files must be inside the package")
    return path.as_posix()


@dataclass(frozen=True)
class ComponentCode:
    group: str
    name: str
    entry: Path
    files: tuple[tuple[str, bytes], ...]
    options: dict | None = None
    dependencies: dict | None = None
    order: int = 0
    origin: str | None = None

    @property
    def folder(self):
        return Path(self.group) / self.name

    @property
    def snapshot_files(self):
        return tuple(
            ("__init__.py" if name == self.entry.name else name, content)
            for name, content in self.files
        )

    def manifest(self):
        return {
            "source": "__init__.py",
            **({"origin": self.origin} if self.origin else {}),
            **({"options": self.options} if self.options else {}),
            **({"dependencies": self.dependencies} if self.dependencies else {}),
            **({"order": self.order} if self.order else {}),
            "interface_version": INTERFACE_VERSIONS[self.group],
            "files": {
                name: hashlib.sha256(content).hexdigest()
                for name, content in sorted(self.snapshot_files)
            },
        }

    def fingerprint(self):
        files = self.manifest()["files"]
        return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def python_code(group, path, *, name):
    entry = python_entry(path)
    if entry is None:
        raise ValueError(f"{path}: expected a Python component file or package")
    root = entry.parent.resolve()
    files = [entry]
    if path.is_dir():
        files = sorted(
            asset
            for asset in path.rglob("*")
            if asset.is_file()
            and not asset.name.endswith((".pyc", ".pyo"))
            and all(
                part != "__pycache__" and not part.startswith(".")
                for part in asset.relative_to(path).parts
            )
        )
    assets = []
    for asset in files:
        if not asset.resolve().is_relative_to(root):
            raise ValueError(f"{asset}: component file is outside {root}")
        assets.append((asset.relative_to(entry.parent).as_posix(), asset.read_bytes()))
    names = component_declarations(
        entry, component_body(entry, dict(assets)[entry.name])
    )
    if name not in names:
        raise ValueError(
            f"{entry}: no component named {name!r}. Available names: {', '.join(names)}"
        )
    return ComponentCode(group, name, entry, tuple(assets))


def registered_code(component_dir, group, name):
    path = component_source(component_dir, group, name)
    return python_code(group, path, name=name) if path is not None else None


def instantiate(code):
    component = load_component(code.entry, code.snapshot_files, code.name)
    if constraint := getattr(component, "requires_puzuo", None):
        from .registry import check_version

        check_version(constraint, code.name)
    check_interface_version(
        getattr(component, "interface_version", None), code.group, str(code.entry)
    )
    return component


@dataclass(frozen=True)
class ComponentModule:
    module: ModuleType


class ComponentInstance:
    def __init__(self, instance, loaded):
        self._instance = instance
        self._loaded = loaded

    def __getattr__(self, name):
        return getattr(self._instance, name)

    def __copy__(self):
        return type(self)(copy(self._instance), self._loaded)

    def __deepcopy__(self, memo):
        clone = type(self)(deepcopy(self._instance, memo), self._loaded)
        memo[id(self)] = clone
        return clone


class CallableComponentInstance(ComponentInstance):
    def __call__(self, *args, **kwargs):
        return self._instance(*args, **kwargs)


@lru_cache(maxsize=128)
def load_component(entry, files, name):
    try:
        loaded = load_component_module(files)
        exports = getattr(loaded.module, "COMPONENTS", None)
        factory = exports.get(name) if isinstance(exports, dict) else None
        if not callable(factory):
            raise ValueError(
                f"COMPONENTS must provide a zero-argument factory for {name!r}"
            )
        instance = factory()
        wrapper = CallableComponentInstance if callable(instance) else ComponentInstance
        return wrapper(instance, loaded)
    except Exception as exc:
        raise ValueError(f"{entry}: cannot load component {name!r}: {exc}") from exc


def release_component_package(package, staging):
    for name in tuple(sys.modules):
        if name == package or name.startswith(package + "."):
            sys.modules.pop(name, None)
    staging.cleanup()


@lru_cache(maxsize=128)
def load_component_module(files):
    # A private package gives relative imports and assets the same layout in live and exported components.
    staging = TemporaryDirectory(prefix="puzuo-component-")
    package = f"_puzuo_component_{uuid4().hex}"
    try:
        root = Path(staging.name)
        for relative_name, content in files:
            path = root / relative_name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        source = root / "__init__.py"
        spec = spec_from_file_location(
            package, source, submodule_search_locations=[str(source.parent)]
        )
        if spec is None or spec.loader is None:
            raise ValueError(f"unable to load {source}")
        module = module_from_spec(spec)
        sys.modules[package] = module
        spec.loader.exec_module(module)
        # The cache and live instances keep the package available for lazy imports and asset reads.
        loaded = ComponentModule(module)
        finalize(loaded, release_component_package, package, staging)
        return loaded
    except Exception:
        release_component_package(package, staging)
        raise


_selected: ContextVar[dict | None] = ContextVar("component_code", default=None)


@contextmanager
def using_components(code):
    token = _selected.set(code)
    try:
        yield
    finally:
        _selected.reset(token)


def implementation(group, name):
    if not isinstance(name, str) or not COMPONENT_NAME_PATTERN.fullmatch(name):
        return None
    if code := (_selected.get() or {}).get((group, name)):
        return instantiate(code)
    if code := registered_code(BUNDLED_COMPONENTS, group, name):
        return instantiate(code)
    return load_extension(group, name)


def component_manifest(code):
    return {
        f"{group}/{name}": item.manifest()
        for (group, name), item in sorted(code.items())
    }


def save_components(directory, code):
    for item in code.values():
        for name, content in item.snapshot_files:
            target = directory / item.folder / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)


def snapshot_components(directory, manifest):
    code = {}
    for key, metadata in manifest.items():
        group, _, name = key.partition("/")
        if group not in PYTHON_GROUPS:
            raise ValueError(f"invalid Python component group {group!r}")
        name = component_name(name)
        check_interface_version(metadata["interface_version"], group, key)
        root = (directory / group / name).resolve()
        if not root.is_relative_to(directory.resolve()):
            raise ValueError(f"{root}: component snapshot is outside {directory}")
        source = relative_file(metadata["source"])
        files = metadata["files"]
        if (
            source not in files
            or Path(source).name != source
            or Path(source).suffix != ".py"
        ):
            raise ValueError(f"{root}: invalid saved component entry")
        assets = []
        for filename, digest in sorted(files.items()):
            path = (root / relative_file(filename)).resolve()
            if not path.is_relative_to(root):
                raise ValueError(f"{path}: component file is outside {root}")
            if not path.is_file():
                raise ValueError(f"{path}: component snapshot file is missing")
            content = path.read_bytes()
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(
                    f"{path}: component source differs from the saved fingerprint"
                )
            assets.append((filename, content))
        deps = metadata.get("dependencies")
        if deps:
            from .registry import dependency_versions

            if dependency_versions(deps) != deps:
                raise ValueError(
                    f"{key}: dependency versions differ from the saved run"
                )
        code[group, name] = ComponentCode(
            group,
            name,
            root / source,
            tuple(assets),
            metadata.get("options"),
            deps,
            metadata.get("order", 0),
            metadata.get("origin"),
        )
    return code


def selected_codes(group):
    return tuple(
        sorted(
            (
                code
                for (kind, _), code in (_selected.get() or {}).items()
                if kind == group
            ),
            key=lambda c: c.order,
        )
    )


@lru_cache(maxsize=64)
def _builtin_files(group, name):
    return registered_code(BUNDLED_COMPONENTS, group, name).snapshot_files


def uses_builtin(group, name):
    """Accelerated paths may bypass only the exact, unconfigured shipped implementation."""
    selected = selected_codes(group)
    if not selected:
        return True
    code = selected[0]
    return (
        len(selected) == 1
        and code.name == name
        and not code.options
        and code.snapshot_files == _builtin_files(group, name)
    )


def plugins(group):
    for code in selected_codes(group):
        yield code.name, instantiate(code), dict(code.options or {})


def plugin(group, default):
    selected = next(plugins(group), None)
    if selected:
        return selected[1:]
    return default_plugin(group, default), {}


@lru_cache(maxsize=64)
def default_plugin(group, default):
    return instantiate(registered_code(BUNDLED_COMPONENTS, group, default))


@lru_cache(maxsize=None)
def bundled_module(group, filename):
    """Load only the explicitly shipped implementation used by the built-in defaults."""
    path = BUNDLED_COMPONENTS / group / filename
    item = python_code(group, path, name=component_names(path)[0])
    return load_component_module(item.snapshot_files)


def bundled_factories(group, filename):
    return bundled_module(group, filename).module.COMPONENTS
