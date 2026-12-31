"""Static component discovery, source selection and parameter contracts."""

import ast
from functools import cached_property
from importlib.metadata import entry_points, version, PackageNotFoundError
from pathlib import Path
import math

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet, InvalidSpecifier
from .. import __version__
from . import catalog

from .kinds import BY_GROUP


def check_version(constraint, name):
    try:
        if constraint and (
            not isinstance(constraint, str)
            or __version__ not in SpecifierSet(constraint)
        ):
            raise ValueError(
                f"{name} requires puzuo{constraint}, installed {__version__}. Use a compatible release."
            )
    except InvalidSpecifier as exc:
        raise ValueError(f"{name}: invalid requires_puzuo {constraint!r}") from exc


def validate_contract(group, name, instance):
    check_version(getattr(instance, "requires_puzuo", None), f"{group}/{name}")
    methods = BY_GROUP[group].methods
    if group == "exporters":
        kind = getattr(instance, "export_kind", "native")
        entrypoints = {
            "native": "save",
            "checkpoint": "save_checkpoint",
            "portable": "convert",
        }
        if not isinstance(kind, str) or kind not in entrypoints:
            raise ValueError(f"exporters/{name}: unknown export_kind {kind!r}")
        methods = (entrypoints[kind],)
    for method in methods:
        if not callable(getattr(instance, method, None)):
            raise ValueError(f"{group}/{name} must implement {method}()")
    if group == "tuners":
        from .tuning import validate_tuner

        validate_tuner(instance, name)
    if group == "readouts" and not any(
        callable(getattr(instance, key, None))
        for key in ("read_candidates", "read_questions", "__call__")
    ):
        raise ValueError(f"readouts/{name} must implement a pooling method")


def metadata(file, name):
    """Only literal declarations are evaluated. Dynamic contracts stay unverified."""
    result = {
        "version": "1.0.0",
        "parameters": {},
        "requires": [],
        "provides": [],
        "dependencies": [],
        "conflicts": [],
    }
    if not isinstance(file, catalog.PythonComponentFile):
        return result
    factory = file.declarations[name]
    cls = next(
        (
            n
            for n in file.body
            if isinstance(n, ast.ClassDef) and n.name == getattr(factory, "id", None)
        ),
        None,
    )
    if cls is None:
        return result
    # Read simple, local single-inheritance declarations without importing plugin code.
    classes = {n.name: n for n in file.body if isinstance(n, ast.ClassDef)}
    lineage = [cls]
    while len(lineage[-1].bases) == 1:
        parent = classes.get(getattr(lineage[-1].bases[0], "id", ""))
        if parent is None or parent in lineage:
            break
        lineage.append(parent)
    result["description"] = (
        ast.get_docstring(cls)
        or ast.get_docstring(ast.Module(body=file.body, type_ignores=[]))
        or name
    )
    for key in (
        *result,
        "model_types",
        "attention_modes",
        "packed_attention_modes",
        "question_layout",
        "interface_version",
        "mode",
        "direction",
        "uses_schedule",
        "scope",
        "batch_negatives",
        "modality",
        "native_backbone",
        "checkpoint_family",
        "size_multiple",
        "structured",
        "export_kind",
        "classifier",
        "label",
        "target_kinds",
        "output_kind",
        "requires_puzuo",
        "prompt_defaults",
        "supports_fsdp",
        "supports_ddp",
        "supports_token_initialization",
        "checkpoint_files",
        "pointwise",
        "ordered",
        "consistency",
        "candidate_scoring",
        "binary",
        "embedding_only",
        "arity",
        "shape",
        "min_options",
        "max_options",
    ):
        node = next(
            (
                value
                for base in lineage
                if (value := catalog.assignment(base.body, key)) is not None
            ),
            None,
        )
        if node is not None:
            try:
                if (
                    key == "parameters"
                    and isinstance(node, ast.Dict)
                    and None in node.keys
                ):
                    # Recognize {**Base.parameters, ...} without importing extension code.
                    value = {}
                    for k, item in zip(node.keys, node.values, strict=True):
                        if k is not None:
                            value[ast.literal_eval(k)] = ast.literal_eval(item)
                        else:
                            if not (
                                isinstance(item, ast.Attribute)
                                and item.attr == "parameters"
                                and isinstance(item.value, ast.Name)
                                and item.value.id in classes
                            ):
                                raise ValueError("dynamic parameter schema")
                            base_node = catalog.assignment(
                                classes[item.value.id].body, key
                            )
                            if base_node is None:
                                raise ValueError("missing parameter schema")
                            value.update(ast.literal_eval(base_node))
                else:
                    value = ast.literal_eval(node)
                result[key] = sorted(value) if isinstance(value, set) else value
            except (ValueError, TypeError):
                continue
    return result


def dependency_versions(names):
    result = {}
    for name in names:
        if not isinstance(name, str):
            raise ValueError("dependencies must be requirement strings")
        req = Requirement(name)
        if req.url or req.extras or req.marker:
            raise ValueError(
                "component dependencies must use a package name and optional version constraints"
            )
        try:
            installed = version(req.name)
            if req.specifier and installed not in req.specifier:
                raise ValueError(
                    f"dependency {name} is incompatible with installed {installed}"
                )
            result[name] = installed
        except PackageNotFoundError:
            raise ValueError(
                f"missing dependency {name!r}. Install it before using this component"
            ) from None
    return result


def parameters(schema, options, field):
    if options.keys() - schema.keys():
        raise ValueError(
            f"{field}: unknown parameters {', '.join(sorted(options.keys() - schema.keys()))}"
        )
    values = {}
    types = {
        "integer": (int,),
        "number": (float, int),
        "string": (str,),
        "boolean": (bool,),
        "array": (list,),
        "object": (dict,),
    }
    for key, rule in schema.items():
        if key not in options and "default" not in rule:
            if rule.get("required"):
                raise ValueError(f"{field}.{key} is required")
            continue
        value = options.get(key, rule.get("default"))
        kind = rule.get("type")
        if not isinstance(kind, str) or kind not in types:
            raise ValueError(f"{field}.{key}: unsupported parameter type {kind!r}")
        if type(value) not in types[kind] or (
            "enum" in rule and value not in rule["enum"]
        ):
            raise ValueError(f"{field}.{key}: expected {rule}, got {value!r}")
        if kind in ("integer", "number") and (
            not math.isfinite(value)
            or not rule.get("minimum", -math.inf)
            <= value
            <= rule.get("maximum", math.inf)
            or value >= rule.get("exclusiveMaximum", math.inf)
            or value <= rule.get("exclusiveMinimum", -math.inf)
        ):
            raise ValueError(f"{field}.{key}: outside allowed range {rule}")
        if kind == "array":
            if len(value) < rule.get("minItems", 0) or len(value) > rule.get(
                "maxItems", math.inf
            ):
                raise ValueError(f"{field}.{key}: invalid number of items")
            if rule.get("uniqueItems") and any(
                v in value[:i] for i, v in enumerate(value)
            ):
                raise ValueError(f"{field}.{key}: duplicate items")
            if "items" in rule and rule["items"].get("type"):
                for i, item in enumerate(value):
                    parameters(
                        {str(i): rule["items"]}, {str(i): item}, f"{field}.{key}"
                    )
        values[key] = value
    return values


class Registry:
    """Combine project, bundled and explicitly selected installed component packs."""

    def __init__(self, directory=None, sources=None):
        self.directory = Path(directory or catalog.active_component_dir()).resolve()
        self.sources = sources or {}
        self.cache = {}

    @cached_property
    def packs(self):
        result = {}
        for entry in entry_points(group="puzuo.components"):
            name = catalog.component_name(entry.name)
            if name in result or name in {"bundled", "project"}:
                raise ValueError(f"duplicate component source {name!r}")
            if not entry.dist or not all(
                s.isidentifier() for s in entry.value.split(".")
            ):
                raise ValueError(f"{name}: expected an installed package directory")
            root = Path(
                str(entry.dist.locate_file(entry.value.replace(".", "/")))
            ).resolve()
            info = getattr(entry.dist, "metadata", {})
            result[name] = {
                "package": info.get("Name"),
                "version": info.get("Version"),
                "path": str(root),
            }
        return result

    @cached_property
    def roots(self):
        roots = {"bundled": catalog.BUNDLED_COMPONENTS}
        if self.directory != catalog.BUNDLED_COMPONENTS:
            roots["project"] = self.directory
        roots.update({name: Path(pack["path"]) for name, pack in self.packs.items()})
        return roots

    def files(self, group):
        if group not in catalog.SUFFIXES:
            raise ValueError(f"unknown component group {group!r}")
        if group not in self.cache:
            self.cache[group] = [
                (origin, file)
                for origin, root in self.roots.items()
                for file in catalog.component_files(root, group)
                if origin != "bundled"
                or not self.directory.is_dir()
                or self.directory == root
                or self.is_shipped(root, file)
            ]
        return self.cache[group]

    @staticmethod
    def is_shipped(root, file):
        from .component_manifest import DEFAULT_COMPONENT_FILES

        path = catalog.python_entry(file.path) if file.path.is_dir() else file.path
        return path.relative_to(root).as_posix() in DEFAULT_COMPONENT_FILES

    def resolve(self, group, name, field=None):
        name = catalog.component_name(name)
        key = f"{group}/{name}"
        wanted, sep, pin = self.sources.get(key, "").partition("==")
        if sep and (not pin or self.packs.get(wanted, {}).get("version") != pin):
            actual = self.packs.get(wanted, {}).get("version", "missing")
            raise ValueError(
                f"{key}: requires source {wanted}=={pin}, installed {actual}. Install the pinned pack or update sources.{key}."
            )
        matches = [
            (origin, file)
            for origin, file in self.files(group)
            if name in file.declarations
            and (origin == wanted if wanted else origin in ("project", "bundled"))
        ]
        if (
            not wanted
            and len(matches) == 2
            and {o for o, _ in matches} == {"project", "bundled"}
        ):
            # A managed local copy is the user's declared fork of that bundle.
            project = next(file for origin, file in matches if origin == "project")
            if (self.directory / "components.yaml").is_file() or self.identical(
                group, name, matches
            ):
                matches = [("project", project)]
        if len(matches) > 1:
            raise ValueError(
                f"multiple implementations for {key}: {', '.join(str(f.path) for _, f in matches)}. Set sources.{key} to choose one."
            )
        if not matches:
            if wanted:
                raise ValueError(f"{key} not found in source {wanted!r}")
            raise catalog.missing_component(
                self.directory,
                group,
                name,
                field or group,
                [f for _, f in self.files(group)],
            )
        origin, file = matches[0]
        if file.error:
            raise ValueError(f"{file.path}: {file.error}")
        return origin, file

    @staticmethod
    def identical(group, name, matches):
        def digest(f):
            if group in catalog.PYTHON_GROUPS:
                return catalog.python_code(group, f.path, name=name).fingerprint()
            return f.path.read_bytes()

        return digest(matches[0][1]) == digest(matches[1][1])

    def adapter(self, model_type):
        names = set()
        for origin, file in self.files("backbones"):
            for name in file.declarations:
                if (
                    origin not in ("project", "bundled")
                    and self.sources.get("backbones/" + name, "").partition("==")[0]
                    != origin
                ):
                    continue
                aliases = metadata(file, name).get("model_types", (name,))
                if model_type in aliases:
                    names.add(
                        model_type
                        if model_type in file.declarations
                        and getattr(file.declarations[model_type], "id", None)
                        == getattr(file.declarations[name], "id", None)
                        else name
                    )
        if len(names) > 1:
            raise ValueError(
                f"ambiguous adapters for {model_type}: {sorted(names)}. Set backbone.adapter explicitly"
            )
        return next(iter(names), None)

    def rows(self, group):
        seen = set()
        for location, declared in self.files(group):
            origin, file = location, declared
            if file.error:
                yield {
                    "group": group,
                    "path": str(file.path),
                    "source": origin,
                    "name": None,
                    "interface_version": None,
                    "error": file.error,
                }
            for name in declared.declarations:
                origin, file = location, declared
                if name in seen and origin in ("project", "bundled"):
                    continue
                if origin in ("project", "bundled"):
                    seen.add(name)
                    try:
                        origin, file = self.resolve(group, name)
                    except ValueError as exc:
                        yield {
                            "group": group,
                            "path": str(file.path),
                            "source": origin,
                            "name": name,
                            "interface_version": None,
                            "error": str(exc),
                        }
                        continue
                row = {
                    "group": group,
                    "name": name,
                    "source": origin,
                    "path": str(file.path),
                    "interface_version": None,
                    **metadata(file, name),
                    **({"pack": self.packs[origin]} if origin in self.packs else {}),
                }
                if group == "templates":
                    row["question_layout"] = file.path.parent.name
                yield row


def negotiate(components, code):
    """Combine declared requirements with the runtime contracts resolved by the renderer."""
    from .contracts import Component, Conflict, capability_set

    forbidden = {}
    for (group, name), item in code.items():
        instance = catalog.instantiate(item)
        key = group + "/" + name
        forbidden[key] = capability_set(getattr(instance, "conflicts", ()))
        if BY_GROUP[group].extension:
            kind = BY_GROUP[group].kind
            components[key] = Component.describe(
                kind, name, implementations=(instance,)
            )
    available = set().union(
        *(c.provides for c in components.values()), forbidden.keys()
    )
    result = []
    for key, conflicts in forbidden.items():
        if clashes := sorted(conflicts & available):
            result.append(
                Conflict(
                    "component.conflict",
                    key,
                    f"{key} conflicts with {', '.join(clashes)}. Replace one of these components.",
                    fields=(key,),
                )
            )
    return result


def recipe_parameters(group, uses_schedule=True):
    # These options configure the training plan before the factory is called.
    if group == "losses":
        return {"weight": {"type": "number", "exclusiveMinimum": 0, "default": 1.0}}
    if group == "optimizers":
        return {
            "lr": {"type": "number", "exclusiveMinimum": 0},
            "layer_decay": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
            "weight_decay": {"type": "number", "minimum": 0},
        }
    if group == "schedulers" and uses_schedule:
        return {
            "warmup_ratio": {"type": "number", "minimum": 0, "maximum": 1},
            "steps": {"type": "integer", "minimum": 1},
        }
    return {}
