"""Read question or candidate features from backbone hidden states."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Protocol, TypeGuard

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


class MeanReadout:
    interface_version = 1
    supports_packed = True
    question_pooling = "mean"

    def __call__(self, hidden, mask, lengths, packed):
        if packed is not None:
            return packed.mean(hidden, lengths)
        return hidden.float().masked_fill(~mask.unsqueeze(-1), 0).sum(
            1
        ) / lengths.unsqueeze(-1)


class LastReadout:
    interface_version = 1
    supports_packed = True
    question_pooling = "last"

    def __call__(self, hidden, mask, lengths, packed):
        if packed is not None:
            return packed.read(hidden, hidden.device)
        import torch

        return hidden[torch.arange(hidden.shape[0], device=hidden.device), lengths - 1]


class CandidateLastReadout:
    interface_version = 1
    supports_packed = False

    def read_candidates(self, hidden, positions):
        import torch

        batch = torch.arange(hidden.shape[0], device=hidden.device)[:, None]
        return hidden[batch, positions]


class QuestionAnchor:
    interface_version = 1
    supports_packed = False

    def read_questions(self, hidden, positions):
        return hidden[positions[:, 0], positions[:, 1]]


READOUTS: dict[str, Callable[[], ReadoutImplementation]] = {
    "question-mean": MeanReadout,
    "question-last": LastReadout,
    "candidate-last": CandidateLastReadout,
    "question-anchor": QuestionAnchor,
}


# Older Puzuo artifacts recorded these builtins as Python component files.
LEGACY_READOUT_SHA256 = {
    "question-mean": "336045fcb6c15f175e8eca0fdb18257383df6f50597768e46bb9cea99edefa0a",
    "question-last": "417e1cd14e9d00eaebcd4949f11081dcdd07f093ff06543ed9a6521150b353fe",
    "candidate-last": "9cd9331a95da0f93a7afd60a46682478cdb0a52daf0e472917310cc7a1fb0c9d",
    "question-anchor": "2cc8532477bc66e5e37fd4bfbd04f99a69e2a3e44e9894e1f1ce27b54603b3dc",
}


def without_legacy_readout(manifest, readout):
    code = {}
    for key, metadata in manifest.items():
        if key.startswith("readouts/"):
            digest = LEGACY_READOUT_SHA256.get(readout)
            if (
                not digest
                or key != f"readouts/{readout}"
                or metadata
                != {
                    "source": "__init__.py",
                    "interface_version": 1,
                    "files": {"__init__.py": digest},
                }
            ):
                raise ValueError(
                    f"{key}: custom readouts require their original Puzuo environment"
                )
        else:
            code[key] = metadata
    return code


def resolve_readout(
    name: str, *, options: dict | None = None, shared_prefix_training: bool = False
) -> ReadoutImplementation:
    if not isinstance(name, str) or name not in READOUTS:
        raise ValueError(
            f"unknown Puzuo readout {name!r}; choose from {', '.join(READOUTS)}"
        )
    if options:
        raise ValueError(f"{name!r} readout does not accept options")
    readout = READOUTS[name]()
    if shared_prefix_training and not supports_packed(readout):
        raise ValueError(f"{name!r} readout does not support shared-prefix training")
    return readout
