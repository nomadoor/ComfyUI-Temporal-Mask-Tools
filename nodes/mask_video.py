"""Shape handling shared by the temporal mask nodes."""
from __future__ import annotations

from torch import Tensor


def to_bool_video(mask: Tensor) -> Tensor:
    """(H, W), (frames, H, W) or (batch, frames, H, W) -> boolean (batch, frames, H, W). Any value above 0 is active."""
    if mask.ndim not in (2, 3, 4):
        raise ValueError("mask_batch must have 2, 3, or 4 dimensions")
    return mask.reshape((1,) * (4 - mask.ndim) + tuple(mask.shape)) > 0
