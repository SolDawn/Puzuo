"""The resolved assembly contract shared by the five model components."""

from dataclasses import dataclass, field, replace
from textwrap import indent

import yaml  # type: ignore[import-untyped]
from typing import Any, Iterable, Mapping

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
    alternatives: tuple[tuple[Mapping[str, Any], str], ...] = ()

    @classmethod
    def rule(
        cls,
        code: str,
        component: str,
        message: str,
        *,
        missing: Iterable[str] = (),
        alternatives: Iterable[tuple[Mapping[str, Any], str]] = (),
    ) -> "Conflict":
        return cls(code, component, message, tuple(missing), tuple(alternatives))

    def as_dict(self):
        return {
            "code": self.code,
            "component": self.component,
            "message": self.message,
            "missing": list(self.missing),
        }


def recipe_fragment(changes):
    fragment: dict[str, Any] = {}
    for key, value in changes.items():
        section, dot, option = key.partition(".")
        if dot:
            fragment.setdefault(section, {})[option] = value
        else:
            fragment[section] = value
    return fragment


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
            "alternatives": [
                {
                    "conflict": conflict.code,
                    "changes": recipe_fragment(changes),
                    "impact": impact,
                }
                for conflict in self.conflicts
                for changes, impact in conflict.alternatives
            ],
        }


class DiagnosticError(ValueError):
    """A failure with a machine-readable code and suggested configuration changes."""

    def __init__(self, conflict: Conflict):
        self.conflict = conflict
        super().__init__(format_conflicts(Plan(conflicts=(conflict,)).report()))


def format_conflicts(report):
    lines = []
    for conflict in report["conflicts"]:
        code = conflict["code"]
        lines.append(f"[{code}] {conflict['message']}")
        for alternative in report["alternatives"]:
            if alternative["conflict"] == code:
                lines.append(f"  {alternative['impact']}")
                lines.append(
                    indent(
                        yaml.safe_dump(
                            alternative["changes"], sort_keys=False, allow_unicode=True
                        ).rstrip(),
                        "    ",
                    )
                )
    return "\n".join(lines)
