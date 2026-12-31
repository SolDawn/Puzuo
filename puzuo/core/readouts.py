"""Read question or candidate features from backbone hidden states."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Protocol, TypeGuard

from . import catalog
from .tasks import DEFAULT_TASKS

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
    return [
        k
        for k, t in DEFAULT_TASKS.items()
        if not reads_candidates(readout) or t.candidate_scoring
    ]


def supports_packed(readout: Readout) -> bool:
    return readout.supports_packed and not reads_candidates(readout)


READOUTS: dict[str, Callable[[], ReadoutImplementation]] = catalog.bundled_factories(
    "readouts", "pooling.py"
)


def resolve_readout(
    name: str, *, options: dict | None = None, shared_prefix_training: bool = False
) -> ReadoutImplementation:
    readout = next(
        (
            catalog.instantiate(c)
            for c in catalog.selected_codes("readouts")
            if c.name == name
        ),
        None,
    )
    if readout is None and (not isinstance(name, str) or name not in READOUTS):
        raise ValueError(
            f"unknown Puzuo readout {name!r}; choose from {', '.join(READOUTS)}"
        )
    if options:
        raise ValueError(f"{name!r} readout does not accept options")
    if readout is None:
        readout = READOUTS[name]()
    if shared_prefix_training and not supports_packed(readout):
        raise ValueError(f"{name!r} readout does not support shared-prefix training")
    return readout
