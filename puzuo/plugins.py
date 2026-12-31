"""Public contracts for Puzuo component packages.

Raise ValueError for an invalid configuration or result. Factories take no
arguments. Instances must be stateless. Per-split processor state is explicit.
"""

from __future__ import annotations

from typing import Any, Protocol, TYPE_CHECKING, Callable, Iterable
from random import Random

from .artifacts.formats import ExportContext as ExportContext
from .core.backbones import (
    TransformersBackbone as TransformersBackbone,
    SharedPrefixBackbone as SharedPrefixBackbone,
    SlidingWindowBackbone as SlidingWindowBackbone,
)
from .core.tuning import ParameterTuner as ParameterTuner
from .core.tasks import CategoricalTask as CategoricalTask
from .core.heads import HeadFactory as HeadFactory
from .core.readouts import (
    QuestionReadout as QuestionReadout,
    CandidateReadout as CandidateReadout,
    AnchorReadout as AnchorReadout,
)
from .core.registry import Registry as Registry
from .media import FeatureStream as FeatureStream

if TYPE_CHECKING:
    from pathlib import Path
    from torch import Tensor, nn
    from torch.optim import Optimizer
    from .training.batching import TrainingBatch

Options = dict[str, Any]


class Plugin(Protocol):
    interface_version: int
    parameters: Options

    def validate(self, options: Options) -> None: ...


class InputTransform(Protocol):
    modality: str

    def validate_input(self, value: Any, options: Options) -> None: ...
    def batch(self, values: list[Any], options: Options) -> Any: ...


class ModalityEncoder(Protocol):
    modality: str

    def profile(self, directory: Path, options: Options, transform: dict) -> dict: ...
    def load(
        self, path: Path, profile: dict, device: Any, exported: bool
    ) -> nn.Module: ...
    def encode(self, model: nn.Module, values: Any, profile: dict) -> FeatureStream: ...
    def save(self, model: nn.Module, directory: Path) -> None: ...


class Loss(Protocol):
    """Map accepted-set losses [B], logits [B,C], counts [B], targets [B,C] to [B]."""

    def compute(
        self,
        losses: Tensor,
        logits: Tensor,
        counts: Tensor,
        targets: Tensor,
        options: Options,
    ) -> Tensor: ...


class Metric(Protocol):
    """Return a finite scalar or None for an inapplicable task."""

    direction: str

    def compute(
        self,
        probabilities: Tensor,
        counts: Tensor,
        targets: Tensor,
        summary: Options,
        options: Options,
    ) -> float | None: ...


class Attention(Protocol):
    """Return a padding mask [B,L] or visibility matrix [B,1,L,L]."""

    def mask(
        self, mask: Tensor, prefixes: Tensor, mode: str, options: Options
    ) -> Tensor: ...


class Source(Protocol):
    """Yield a positive source location and a record or its JSON representation."""

    def read(
        self, path: Path, options: Options
    ) -> Iterable[tuple[int, Options | str]]: ...


class Backend(Protocol):
    def select(self, options: Options) -> str | None: ...

    def resolve(
        self,
        plan: Any,
        config: Options,
        device: Any,
        amp: Any,
        automatic: Callable,
        options: Options,
    ) -> str | None: ...


class Packer(Protocol):
    enabled: bool

    def pack(
        self,
        build: Callable,
        rows: list[Options],
        pad_token_id: int,
        attention: str,
        max_tokens: int | None,
        options: Options,
        **limits: Any,
    ) -> Any: ...


class Cache(Protocol):
    def states(
        self,
        chunks: Iterable,
        model: nn.Module,
        adapter: Any,
        device: Any,
        options: Options,
    ) -> Iterable[tuple[Any, Any]]: ...


class Runtime(Protocol):
    def load(
        self,
        model: Any,
        directory: Path,
        spec: Options,
        backend: str | None,
        options: Options,
    ) -> None: ...

    def predict(
        self, model: Any, request: Options, strategy: str | None, options: Options
    ) -> Options: ...

    def batch(
        self,
        model: Any,
        requests: list[Options],
        batch_size: int,
        token_limit: int | None,
        options: Options,
    ) -> list[Options]: ...


class Projector(Protocol):
    """Return a trainable transform and its output width."""

    def build(self, width: int, options: Options) -> tuple[nn.Module, int]: ...


class Fusion(Protocol):
    """Fuse the penultimate dimension of [..., count, width]."""

    def build(
        self, width: int, count: int, options: Options
    ) -> tuple[nn.Module, int]: ...


class OptimizerFactory(Protocol):
    def build(
        self, groups: list[Options], config: Options, options: Options
    ) -> Optimizer: ...


class SchedulerFactory(Protocol):
    def build(
        self, optimizer: Optimizer, warmup: int, steps: int, options: Options
    ) -> Any: ...


class Tuner(Protocol):
    """Apply a standard checkpoint mode or inherit ParameterTuner for custom updates.

    Context holds training, profile, distributed run, root and resume. Custom modes
    also implement configure, groups, save, resume, restore and merge.
    """

    mode: str

    def apply(
        self, backbone: nn.Module | None, context: tuple, options: Options
    ) -> tuple[nn.Module | None, float | None]: ...


class Processor(Protocol):
    def process(
        self, record: Options, state: dict, options: Options
    ) -> Options | None: ...


class Sampler(Protocol):
    def order(self, lengths: list[int], rng: Random, options: Options) -> list[int]: ...


class Collator(Protocol):
    def collate(
        self, rows: list[Options], build: Callable, options: Options
    ) -> TrainingBatch: ...


class Calibrator(Protocol):
    def fit(
        self,
        task: CategoricalTask,
        logits: Tensor,
        counts: Tensor,
        targets: Tensor,
        options: Options,
    ) -> float: ...


class Callback(Protocol):
    def on_event(self, event: str, payload: Options, options: Options) -> None: ...


class CheckpointExporter(Protocol):
    def save_checkpoint(self, context: ExportContext, options: Options) -> None: ...


class PortableExporter(Protocol):
    """Convert a native bundle in staging. load_logits is required for --verify."""

    def convert(self, context: ExportContext, options: Options) -> None: ...
    def load_logits(self, folder: Path, options: Options) -> Callable: ...


class Exporter(Protocol):
    def save(
        self, save_merged: Callable, arguments: Options, options: Options
    ) -> None: ...


class Quantizer(Protocol):
    """Optionally provide preflight(options) and validate_checkpoint(metadata, stored, options)."""

    def quantize(
        self, model: nn.Module, device: Any, options: Options
    ) -> nn.Module: ...
