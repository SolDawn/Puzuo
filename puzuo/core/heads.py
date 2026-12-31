"""Construct trainable decision heads from portable component settings."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Protocol, TypeGuard

from .catalog import implementation

if TYPE_CHECKING:
    from torch import Tensor, device as TorchDevice, nn


class Head(Protocol):
    """The scoring interface. The PyTorch module owns the persistent weights."""

    @property
    def module(self) -> nn.Module: ...

    @property
    def output_rows(self) -> int: ...

    @property
    def candidate_only(self) -> bool: ...

    def score_questions(
        self, features: Tensor, counts: Tensor | None = None
    ) -> Tensor: ...

    def score_candidates(
        self, features: Tensor, counts: Tensor | None = None
    ) -> Tensor: ...


class HeadFactory(Protocol):
    """Required methods for a head entry point."""

    def validate(self, options: dict[str, Any], /) -> None: ...

    def build(
        self, input_size: int, output_size: int, options: dict[str, Any], /
    ) -> nn.Module: ...


class CandidateHeadFactory(HeadFactory, Protocol):
    def score_candidates(self, module: nn.Module, features: Tensor, /) -> Tensor: ...


def _option_counts(
    features: Tensor, counts: Tensor | None, width: int
) -> Tensor | None:
    import torch

    if width < 1:
        raise ValueError("scoring requires at least one option")
    if counts is None:
        return None  # Every column is active for an unpadded input.
    if (
        not isinstance(counts, torch.Tensor)
        or counts.shape != (features.shape[0],)
        or counts.dtype
        not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
    ):
        raise ValueError("option counts must contain one integer per question")
    counts = counts.long()
    if not ((counts >= 1) & (counts <= width)).all():
        raise ValueError(f"option counts must be between 1 and {width}")
    return counts.to(features.device, non_blocking=True)


@dataclass(frozen=True)
class DecisionHead:
    module: nn.Module
    output_rows: int
    candidate_only: bool
    candidate_scorer: Callable[..., Tensor] | None = None
    uses_option_counts: bool = False
    _factory: HeadFactory | None = field(default=None, repr=False, compare=False)

    def score_questions(self, features: Tensor, counts: Tensor | None = None) -> Tensor:
        if self.candidate_only:
            raise ValueError("this head only supports candidate scoring")
        if self.uses_option_counts:
            return self.module(
                features, _option_counts(features, counts, self.output_rows)
            )
        return self.module(features)

    def score_candidates(
        self, features: Tensor, counts: Tensor | None = None
    ) -> Tensor:
        if self.candidate_scorer is None:
            raise ValueError("this head does not support candidate scoring")
        if self.uses_option_counts:
            return self.candidate_scorer(
                self.module,
                features,
                _option_counts(features, counts, features.size(1)),
            )
        return self.candidate_scorer(self.module, features)


def check_head_factory(factory: Any, name: str) -> None:
    if not callable(getattr(factory, "validate", None)) or not callable(
        getattr(factory, "build", None)
    ):
        raise ValueError(f"unknown Puzuo head {name!r}")
    if hasattr(factory, "validate_rows") and not callable(factory.validate_rows):
        raise ValueError(f"head {name!r} must define validate_rows as a method")
    if type(getattr(factory, "uses_option_counts", False)) is not bool:
        raise ValueError(f"head {name!r} must declare uses_option_counts as a boolean")
    candidate_only = getattr(factory, "candidate_only", False)
    if type(candidate_only) is not bool or (
        candidate_only and not scores_candidates(factory)
    ):
        raise ValueError(
            f"head {name!r} must define score_candidates when candidate_only is enabled"
        )


def resolve_head(config: dict[str, Any]) -> tuple[HeadFactory, dict[str, Any]]:
    name = config.get("type")
    if not isinstance(name, str) or not name:
        raise ValueError("model.head.type must name a registered head")
    factory = implementation("heads", name)
    check_head_factory(factory, name)
    initialization = config.get("initialization", "random")
    if initialization not in ("random", "token") or (
        initialization == "token"
        and not getattr(factory, "supports_token_initialization", False)
    ):
        raise ValueError("token initialization requires a compatible linear head")
    options = deepcopy(
        {
            key: value
            for key, value in config.items()
            if key not in {"type", "initialization", "interface_version", "graph"}
        }
    )
    factory.validate(options)
    if hasattr(factory, "parameters"):
        from .registry import parameters

        options = parameters(getattr(factory, "parameters"), options, "head")
    return factory, options


def scores_candidates(factory: HeadFactory) -> TypeGuard[CandidateHeadFactory]:
    return callable(getattr(factory, "score_candidates", None))


def head_output_rows(factory: HeadFactory, label_count: int) -> int:
    output_rows = getattr(factory, "output_rows", None)
    return output_rows(label_count) if callable(output_rows) else label_count


def build_head(
    config: dict[str, Any],
    input_size: int,
    output_size: int,
    device: str | TorchDevice,
    initial_weight: Tensor | None = None,
) -> DecisionHead:
    import torch

    if "graph" in config:
        from .structure import graph_head

        return graph_head(config, input_size, output_size, device)
    factory, options = resolve_head(config)
    head = factory.build(input_size, output_size, options).to(
        device=device, dtype=torch.float32
    )
    if initial_weight is not None:
        if not isinstance(head, torch.nn.Linear):
            raise ValueError("token initialization requires a torch.nn.Linear head")
        with torch.no_grad():
            head.weight.copy_(initial_weight)
            if head.bias is not None:
                head.bias.zero_()
    return DecisionHead(
        head,
        head_output_rows(factory, output_size),
        getattr(factory, "candidate_only", False),
        factory.score_candidates if scores_candidates(factory) else None,
        getattr(factory, "uses_option_counts", False),
        factory,
    )


def head_config(spec):
    return spec["components"]["head"]
