"""Temporal Mask Union node implementation for ComfyUI."""
from __future__ import annotations

from typing import Final

import torch
from torch import Tensor

from comfy_api.latest import io

from .mask_video import mask_threshold_input, to_bool_video

CATEGORY: Final[str] = "TemporalMask/Operations"


class TemporalMaskUnion(io.ComfyNode):
    """Combine nearby temporal mask frames using logical OR or majority voting."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="TemporalMaskUnion",
            display_name="Temporal Mask Union",
            category=CATEGORY,
            description=(
                "Combine nearby temporal mask frames using logical OR or majority voting "
                "to stabilize transient detections."
            ),
            inputs=[
                io.Mask.Input("mask_batch", display_name="Mask Sequence"),
                io.Int.Input(
                    "radius",
                    default=2,
                    min=0,
                    max=32,
                    step=1,
                    display_name="Radius",
                    tooltip="Half width of the temporal window (frames).",
                ),
                io.Combo.Input(
                    "mode",
                    options=["or", "majority"],
                    default="or",
                    display_name="Mode",
                    tooltip="'or' unions any active frame; 'majority' requires the threshold count.",
                ),
                io.Int.Input(
                    "threshold",
                    default=3,
                    min=1,
                    max=64,
                    step=1,
                    display_name="Threshold",
                    tooltip="Frames within the window that must be active when using majority mode.",
                ),
                mask_threshold_input(),
            ],
            outputs=[
                io.Mask.Output("mask_batch_out", display_name="Mask Batch"),
            ],
        )

    @classmethod
    def execute(
        cls,
        mask_batch: Tensor,
        radius: int,
        mode: str,
        threshold: int,
        mask_threshold: float = 0.0,
    ) -> io.NodeOutput:
        mask_bool = to_bool_video(mask_batch, mask_threshold)
        batch, frames, height, width = mask_bool.shape

        mask_float = mask_bool.reshape(batch, frames, -1).transpose(1, 2).to(dtype=torch.float32)
        windows = torch.nn.functional.pad(mask_float, (radius, radius)).unfold(dimension=2, size=radius * 2 + 1, step=1)
        if mode == "or":
            merged = windows.amax(dim=3) > 0.0
        else:
            # Windows at the ends of the clip hold fewer frames; asking them for more than they hold would always erase the ends.
            index = torch.arange(frames, device=mask_float.device)
            in_clip = (index + radius).clamp(max=frames - 1) - (index - radius).clamp(min=0) + 1
            merged = windows.sum(dim=3) >= in_clip.clamp(max=max(1, threshold))

        return io.NodeOutput(merged.transpose(1, 2).reshape(mask_batch.shape).to(mask_batch.dtype))
