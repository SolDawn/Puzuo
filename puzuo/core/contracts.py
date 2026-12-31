"""The resolved assembly contract shared by the five model components."""

from dataclasses import dataclass, field, replace
from typing import Any, Iterable

from .extensions import COMPONENT_GROUPS, INTERFACE_VERSIONS

BUILTIN_PREFIXES = ("backbone.", "task.", "template.", "readout.", "head.")


def capability_set(values):
    if not isinstance(values, (set, frozenset, list, tuple)) or any(
        not isinstance(value, str) or not value for value in values
    ):
        raise ValueError(
            "component capabilities must be a collection of nonempty strings"
        )
    return frozenset(values)


@dataclass(frozen=True)
class Component:
    kind: str
    name: str
    interface_version: int
    provides: frozenset[str]
    requires: frozenset[str]

    @classmethod
    def describe(cls, kind, name, *, provides=(), requires=(), implementations=()):
        providers = capability_set(provides)
        requirements = capability_set(requires)
        for implementation in implementations:
            extra = capability_set(getattr(implementation, "provides", ()))
            reserved = sorted(
                value
                for value in extra - providers
                if value.startswith(BUILTIN_PREFIXES)
            )
            if reserved:
                raise ValueError(
                    f"{kind} {name!r} declares reserved capabilities: {', '.join(reserved)}"
                )
            providers |= extra
            requirements |= capability_set(getattr(implementation, "requires", ()))
        return cls(
            kind,
            name,
            INTERFACE_VERSIONS[COMPONENT_GROUPS[kind]],
            providers,
            requirements,
        )

    def as_dict(self):
        return {
            "kind": self.kind,
            "name": self.name,
            "interface_version": self.interface_version,
            "provides": sorted(self.provides),
            "requires": sorted(self.requires),
        }


@dataclass(frozen=True)
class Conflict:
    code: str
    component: str
    message: str
    missing: tuple[str, ...] = ()
    fields: tuple[str, ...] = ()
    expected: int | None = None
    actual: int | None = None

    @classmethod
    def rule(
        cls,
        code: str,
        component: str,
        message: str,
        *,
        missing: Iterable[str] = (),
        fields: Iterable[str] = (),
    ) -> "Conflict":
        return cls(code, component, message, tuple(missing), tuple(fields))

    def as_dict(self):
        return {
            "code": self.code,
            "component": self.component,
            "message": self.message,
            "missing": list(self.missing),
            **({"fields": list(self.fields)} if self.fields else {}),
            **(
                {"expected": self.expected, "actual": self.actual}
                if self.expected is not None
                else {}
            ),
        }


class WidthMismatch(ValueError):
    """An operation can report widths without knowing its position in the recipe."""

    def __init__(self, expected: int, actual: int):
        self.expected = expected
        self.actual = actual
        super().__init__(f"expected width {expected}, received {actual}")

    def at(self, index: int, key: str) -> Conflict:
        path = f"projector.{index}.{key}"
        return Conflict(
            f"projector.{key}",
            "projector",
            f"{path}: {self}",
            fields=(path,),
            expected=self.expected,
            actual=self.actual,
        )


@dataclass(frozen=True)
class Plan:
    resolved: dict = field(default_factory=dict)
    components: dict[str, Component] = field(default_factory=dict)
    conflicts: tuple[Conflict, ...] = ()
    assembly: Any = None

    @property
    def ok(self):
        return self.assembly is not None and not self.conflicts

    def with_conflicts(self, *conflicts: Conflict) -> "Plan":
        return replace(self, conflicts=(*self.conflicts, *conflicts))

    def report(self):
        return {
            "ok": self.ok,
            "resolved": self.resolved,
            "capabilities": {
                kind: component.as_dict() for kind, component in self.components.items()
            },
            "conflicts": [conflict.as_dict() for conflict in self.conflicts],
        }


class AssemblyError(ValueError):
    """Keep structured diagnostics available when an assembly cannot proceed."""

    def __init__(self, report):
        self.report = report
        super().__init__(format_conflicts(report))


class DiagnosticError(AssemblyError):
    """A failure with a machine-readable code and the affected fields."""

    def __init__(self, conflict: Conflict):
        self.conflict = conflict
        super().__init__(Plan(conflicts=(conflict,)).report())


def format_conflicts(report):
    lines = []
    for conflict in report["conflicts"]:
        code = conflict["code"]
        lines.append(f"[{code}] {conflict['message']}")
    return "\n".join(lines)
