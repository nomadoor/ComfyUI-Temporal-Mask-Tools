import pytest
import torch

from temporal_mask_tools.nodes.temporal_mask_remove_short_objects import TemporalMaskRemoveShortObjects
from temporal_mask_tools.nodes.temporal_mask_union import TemporalMaskUnion

NODES = [
    (TemporalMaskUnion, {"radius": 0, "mode": "or", "threshold": 1}),
    (TemporalMaskRemoveShortObjects, {"min_duration": 1, "min_area_pixels": 0}),
]


@pytest.mark.parametrize("node, options", NODES)
def test_mask_threshold_decides_which_soft_pixels_are_mask(node, options):
    mask = torch.tensor([[[0.0, 0.1, 0.5, 0.6, 1.0]]])

    assert node.execute(mask_batch=mask, **options).result[0].tolist() == [[[0, 1, 1, 1, 1]]]
    assert node.execute(mask_batch=mask, mask_threshold=0.5, **options).result[0].tolist() == [[[0, 0, 0, 1, 1]]]


@pytest.mark.parametrize("node, options", NODES)
def test_mask_threshold_is_the_last_input_and_optional(node, options):
    last = node.define_schema().inputs[-1]

    assert (last.id, last.optional, last.default) == ("mask_threshold", True, 0.0)
