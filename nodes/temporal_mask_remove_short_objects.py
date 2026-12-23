"""Temporal Mask Remove Short Objects node for ComfyUI."""
from __future__ import annotations

from typing import Final

import numpy as np
import torch
from torch import Tensor
import cv2

from comfy_api.latest import io

from .mask_video import mask_threshold_input, to_bool_video

CATEGORY: Final[str] = "TemporalMask/Operations"


def _filter_small_components(frame_bool: np.ndarray, min_area_pixels: int) -> np.ndarray:
    _, labels, stats, _ = cv2.connectedComponentsWithStats(frame_bool.astype(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area_pixels
    keep[0] = False  # background
    return keep[labels]


def _prune_area(mask_bool: Tensor, min_area_pixels: int) -> Tensor:
    if min_area_pixels <= 0:
        return mask_bool
    batch, frames = mask_bool.shape[:2]
    mask_np = mask_bool.cpu().numpy()
    result = np.zeros_like(mask_np, dtype=bool)
    for b in range(batch):
        for t in range(frames):
            result[b, t] = _filter_small_components(mask_np[b, t], min_area_pixels)
    return torch.from_numpy(result).to(mask_bool.device)


def _prune_duration(mask_bool: Tensor, min_duration: int) -> Tensor:
    if min_duration <= 1:
        return mask_bool
    batch, frames, height, width = mask_bool.shape
    flat = mask_bool.reshape(batch, frames, -1)
    lengths = torch.zeros_like(flat, dtype=torch.int32)
    running = torch.zeros((batch, flat.shape[2]), dtype=torch.int32, device=mask_bool.device)
    for t in range(frames):
        active = flat[:, t, :]
        running = torch.where(active, running + 1, torch.zeros_like(running))
        lengths[:, t, :] = running
    running.zero_()
    for t in range(frames - 1, -1, -1):
        active = flat[:, t, :]
        running = torch.where(active, running + 1, torch.zeros_like(running))
        lengths[:, t, :] += running - 1
    keep = lengths >= min_duration
    return (flat & keep).reshape(batch, frames, height, width)


class TemporalMaskRemoveShortObjects(io.ComfyNode):
    """Remove temporal mask activations that are too short or too small."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="TemporalMaskRemoveShortObjects",
            display_name="Temporal Mask Remove Short Objects",
            category=CATEGORY,
            description="Remove transient or tiny activations from temporal masks based on duration/area thresholds.",
            inputs=[
                io.Mask.Input("mask_batch", display_name="Mask Sequence"),
                io.Int.Input(
                    "min_duration",
                    default=2,
                    min=1,
                    max=64,
                    step=1,
                    display_name="Min Duration",
                    tooltip="Minimum consecutive frames required to keep a pixel active.",
                ),
                io.Int.Input(
                    "min_area_pixels",
                    default=10,
                    min=0,
                    max=1_000_000,
                    step=1,
                    display_name="Min Area (pixels)",
                    tooltip="Connected components with fewer active pixels than this are removed.",
                ),
                mask_threshold_input(),
            ],
            outputs=[io.Mask.Output("mask_batch_out", display_name="Mask Batch")],
        )

    @classmethod
    def execute(
        cls,
        mask_batch: Tensor,
        min_duration: int,
        min_area_pixels: int,
        mask_threshold: float = 0.0,
    ) -> io.NodeOutput:
        kept = _prune_duration(_prune_area(to_bool_video(mask_batch, mask_threshold), min_area_pixels), min_duration)
        return io.NodeOutput(kept.reshape(mask_batch.shape).to(mask_batch.dtype))
