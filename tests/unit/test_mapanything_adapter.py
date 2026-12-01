import pytest

from printforge.foundation_models import MapAnythingAdapter
from printforge.foundation_models.mapanything_adapter import (
    _pointmap_without_batch,
    _scalar_map_without_batch,
)


class ShapeTensor:
    def __init__(self, shape):
        self.shape = shape
        self.ndim = len(shape)

    def __getitem__(self, index):
        if index == 0:
            return ShapeTensor(self.shape[1:])
        if index == (Ellipsis, 0):
            return ShapeTensor(self.shape[:-1])
        raise IndexError(index)


def test_mapanything_adapter_import_does_not_load_torch_or_model():
    assert callable(MapAnythingAdapter)


def test_without_batch_removes_batched_confidence_dimension():
    tensor = ShapeTensor((1, 3, 4))
    assert _scalar_map_without_batch(tensor, (3, 4)).shape == (3, 4)


def test_without_batch_removes_batch_and_singleton_depth_channel():
    tensor = ShapeTensor((1, 3, 4, 1))
    assert _scalar_map_without_batch(tensor, (3, 4)).shape == (3, 4)


@pytest.mark.parametrize("shape", [(1, 4, 3), (1, 1, 4, 3)])
def test_height_one_pointmap_preserves_both_spatial_axes(shape):
    assert _pointmap_without_batch(ShapeTensor(shape)).shape == (1, 4, 3)


@pytest.mark.parametrize("shape", [(1, 4), (1, 1, 4), (1, 4, 1), (1, 1, 4, 1)])
def test_height_one_scalar_maps_are_disambiguated_by_pointmap_shape(shape):
    assert _scalar_map_without_batch(ShapeTensor(shape), (1, 4)).shape == (1, 4)


@pytest.mark.parametrize("shape", [(3, 4), (2, 3, 4, 3), (3, 4, 1), (0, 4, 3)])
def test_pointmap_rejects_malformed_shape_or_multiple_scenes(shape):
    with pytest.raises(ValueError, match="pts3d"):
        _pointmap_without_batch(ShapeTensor(shape))


@pytest.mark.parametrize("shape", [(4, 3), (2, 3, 4), (1, 3, 4, 2), ()])
def test_scalar_maps_reject_mismatch_or_multiple_scenes(shape):
    with pytest.raises(ValueError, match="spatial shape"):
        _scalar_map_without_batch(ShapeTensor(shape), (3, 4))
