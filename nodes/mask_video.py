"""Shape handling shared by the temporal mask nodes."""
from __future__ import annotations

from torch import Tensor

from comfy_api.latest import io


def mask_threshold_input() -> io.Float.Input:
    # Last and optional, so that workflows saved without it keep working.
    return io.Float.Input(
        "mask_threshold",
        default=0.0,
        min=0.0,
        max=0.99,
        step=0.01,
        optional=True,
        display_name="Mask Threshold",
        tooltip="Pixels brighter than this count as mask. Raise it (e.g. 0.5) to keep soft edges from growing.",
    )


def to_bool_video(mask: Tensor, mask_threshold: float) -> Tensor:
    """(H, W), (frames, H, W) or (batch, frames, H, W) -> boolean (batch, frames, H, W). Values above the threshold are active."""
    if mask.ndim not in (2, 3, 4):
        raise ValueError("mask_batch must have 2, 3, or 4 dimensions")
    return mask.reshape((1,) * (4 - mask.ndim) + tuple(mask.shape)) > mask_threshold
