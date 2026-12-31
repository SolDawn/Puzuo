"""Public stream representation and explicit client-side image loading."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True)
class FeatureStream:
    tokens: Tensor
    mask: Tensor
    modality: str
    positions: Tensor | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self, batch_size, width):
        import torch

        if (
            not isinstance(self.tokens, torch.Tensor)
            or self.tokens.ndim != 3
            or self.tokens.size(0) != batch_size
            or self.tokens.size(-1) != width
            or not isinstance(self.mask, torch.Tensor)
            or self.mask.dtype != torch.bool
            or self.mask.shape != self.tokens.shape[:2]
            or self.mask.device != self.tokens.device
            or (
                self.positions is not None
                and self.positions.shape[:2] != self.mask.shape
            )
        ):
            raise ValueError(
                f"expected {self.modality} tokens [B,L,{width}], boolean mask [B,L] and optional positions [B,L,...]"
            )
        return self


def image_input(path: str | Path) -> str:
    """Embed a local PNG or JPEG in a request. No remote paths are opened by the model."""
    with Path(path).open("rb") as source:
        data = source.read(8 * 1024 * 1024 + 1)
    if len(data) > 8 * 1024 * 1024:
        raise ValueError("image exceeds 8 MiB")
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        kind = "png"
    elif data.startswith(b"\xff\xd8"):
        kind = "jpeg"
    else:
        raise ValueError("expected a PNG or JPEG file")
    return f"data:image/{kind};base64," + base64.b64encode(data).decode("ascii")
