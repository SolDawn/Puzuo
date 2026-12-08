"""Read question or candidate features from backbone hidden states."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, TypeGuard

from copy import copy, deepcopy

from .catalog import implementation
from .tasks import CORE_TASKS

if TYPE_CHECKING:
    from torch import Tensor


class Readout(Protocol):
    interface_version: int
    supports_packed: bool


class QuestionReadout(Readout, Protocol):
    def __call__(
        self, hidden: Tensor, mask: Tensor, lengths: Tensor, packed: Any, /
    ) -> Tensor: ...


class CandidateReadout(Readout, Protocol):
    def read_candidates(self, hidden: Tensor, positions: Tensor, /) -> Tensor: ...


class InputReadout(Readout, Protocol):
    def pool_from_inputs(
        self,
        hidden: Tensor,
        mask: Tensor,
        lengths: Tensor,
        packed: Any,
        inputs: dict[str, Any],
        /,
    ) -> Tensor: ...


class AnchorReadout(Readout, Protocol):
    def read_questions(self, hidden: Tensor, positions: Tensor, /) -> Tensor: ...


ReadoutImplementation = (
    QuestionReadout | CandidateReadout | InputReadout | AnchorReadout
)


def reads_candidates(readout: Readout) -> TypeGuard[CandidateReadout]:
    return callable(getattr(readout, "read_candidates", None))


def default_types(readout: Readout) -> list[str]:
    return ["choice"] if reads_candidates(readout) else list(CORE_TASKS)


def supports_packed(readout: Readout) -> bool:
    return readout.supports_packed and not reads_candidates(readout)


def resolve_readout(
    name: str, *, options: dict | None = None, shared_prefix_training: bool = False
) -> ReadoutImplementation:
    if not isinstance(name, str) or not name:
        raise ValueError("readout must be a nonempty name")
    readout = implementation("readouts", name)
    if (
        not callable(readout)
        and not callable(getattr(readout, "pool_from_inputs", None))
        and not reads_candidates(readout)
        and not callable(getattr(readout, "read_questions", None))
    ) or type(getattr(readout, "supports_packed", None)) is not bool:
        raise ValueError(f"unknown or invalid Puzuo readout {name!r}")
    if options:
        readout = copy(readout)
        configure = getattr(readout, "configure", None)
        if not callable(configure):
            raise ValueError(f"{name!r} readout does not accept options")
        configure(deepcopy(options))
    if shared_prefix_training and not supports_packed(readout):
        raise ValueError(f"{name!r} readout does not support shared-prefix training")
    return readout
