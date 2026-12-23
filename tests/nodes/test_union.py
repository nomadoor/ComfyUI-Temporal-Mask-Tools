import pytest
import torch

from temporal_mask_tools.nodes.temporal_mask_union import TemporalMaskUnion


def _union(values, radius, mode, threshold=3):
    mask = torch.tensor(values, dtype=torch.float32).reshape(-1, 1, 1)
    return TemporalMaskUnion.execute(mask_batch=mask, radius=radius, mode=mode, threshold=threshold).result[0].flatten().tolist()


def test_or_spreads_an_active_frame_over_the_radius():
    assert _union([0, 0, 0, 1, 0, 0, 0], 1, "or") == [0, 0, 1, 1, 1, 0, 0]


def test_majority_drops_a_flicker_and_fills_a_gap():
    assert _union([0, 0, 1, 0, 0], 1, "majority", 2) == [0, 0, 0, 0, 0]
    assert _union([1, 1, 0, 1, 1], 1, "majority", 2) == [1, 1, 1, 1, 1]


def test_majority_keeps_a_solid_mask_at_the_ends_of_the_clip():
    assert _union([1] * 6, 2, "majority", 4) == [1] * 6


@pytest.mark.parametrize("shape", [(4, 5), (3, 4, 5), (2, 3, 4, 5)])
def test_shape_is_preserved(shape):
    assert TemporalMaskUnion.execute(mask_batch=torch.ones(shape), radius=2, mode="or", threshold=3).result[0].shape == shape


def test_majority_with_a_linked_threshold_of_zero_keeps_an_empty_mask_empty():
    assert _union([0] * 5, 1, "majority", 0) == [0] * 5
