import pytest

from printforge.fusion.weighted_tsdf import TSDFObservation, WeightedTSDF


def test_weighted_tsdf_computes_weighted_mean():
    volume = WeightedTSDF(truncation=2.0)
    volume.integrate(
        [
            TSDFObservation((0, 0, 0), -1.0, 1.0),
            TSDFObservation((0, 0, 0), 1.0, 3.0),
        ]
    )
    value = volume.get((0, 0, 0))
    assert value is not None
    assert value.signed_distance == pytest.approx(0.5)
    assert value.weight == pytest.approx(4.0)


def test_weighted_tsdf_clips_and_caps_weight():
    volume = WeightedTSDF(truncation=1.0, max_weight=2.0)
    volume.integrate([TSDFObservation((1, 2, 3), 5.0, 5.0)])
    value = volume.get((1, 2, 3))
    assert value is not None
    assert value.signed_distance == 1.0
    assert value.weight == 2.0


def test_weighted_tsdf_rejects_invalid_observations():
    volume = WeightedTSDF()
    with pytest.raises(ValueError):
        volume.integrate([TSDFObservation((0, 0, 0), float("nan"), 1.0)])
    with pytest.raises(ValueError):
        volume.integrate([TSDFObservation((0, 0, 0), 0.0, -1.0)])


def test_zero_weight_is_ignored():
    volume = WeightedTSDF()
    volume.integrate([TSDFObservation((0, 0, 0), 0.0, 0.0)])
    assert len(volume) == 0


def test_voxel_coordinates_must_be_integers():
    volume = WeightedTSDF()
    with pytest.raises(ValueError, match="integers"):
        volume.integrate([TSDFObservation((0, 1.5, 2), 0.0, 1.0)])


def test_saturated_voxel_continues_accepting_evidence():
    volume = WeightedTSDF(truncation=1.0, max_weight=2.0)
    volume.integrate([TSDFObservation((0, 0, 0), 1.0, 2.0)])
    volume.integrate([TSDFObservation((0, 0, 0), -1.0, 2.0)])
    assert volume.get((0, 0, 0)).signed_distance == pytest.approx(0.0)
    assert volume.get((0, 0, 0)).weight == 2.0


def test_invalid_later_observation_does_not_partially_write():
    volume = WeightedTSDF()
    with pytest.raises(ValueError):
        volume.integrate([
            TSDFObservation((0, 0, 0), 0.5, 1.0),
            TSDFObservation((1, 0, 0), float("nan"), 1.0),
        ])
    assert len(volume) == 0


def test_voxel_grid_centers_include_origin_and_half_cell_offset():
    from printforge.fusion import VoxelGrid

    grid = VoxelGrid(0.1, (1.0, -1.0, 0.0))
    assert grid.center((0, 0, 0)) == pytest.approx((1.05, -0.95, 0.05))
    assert grid.index(grid.center((-3, 2, -1))) == (-3, 2, -1)


def test_large_finite_weights_do_not_overflow_weighted_mean():
    volume = WeightedTSDF(truncation=1.0, max_weight=1e308)
    volume.integrate([
        TSDFObservation((0, 0, 0), 1.0, 1e308),
        TSDFObservation((0, 0, 0), -1.0, 1e308),
    ])
    assert volume.get((0, 0, 0)).signed_distance == 0.0
    assert volume.get((0, 0, 0)).weight == 1e308


def test_grid_cannot_be_rebound_or_assumed_for_unbound_values():
    from printforge.fusion import VoxelGrid

    volume = WeightedTSDF(grid=VoxelGrid(0.1))
    with pytest.raises(ValueError, match="grid"):
        volume.bind_grid(VoxelGrid(0.2))
    unbound = WeightedTSDF()
    unbound.integrate([TSDFObservation((0, 0, 0), 0.1, 1.0)])
    with pytest.raises(ValueError, match="unbound"):
        unbound.bind_grid(VoxelGrid(0.1))


def test_unrepresentable_grid_spacing_is_rejected():
    from printforge.fusion import VoxelGrid

    grid = VoxelGrid(0.01, (1e16, 0, 0))
    with pytest.raises(ValueError, match="precision"):
        grid.center((1, 0, 0))


def test_transaction_commits_only_on_success_and_keeps_staging_independent():
    volume = WeightedTSDF(truncation=1.0, max_weight=2.0)
    volume.integrate([TSDFObservation((0, 0, 0), 1.0, 2.0)])
    before = volume.items()
    with volume.transaction() as staged:
        staged.integrate([TSDFObservation((0, 0, 0), -1.0, 2.0)])
        staged.integrate([TSDFObservation((0, 0, 0), 0.5, 2.0)])
        assert volume.items() == before
    assert volume.get((0, 0, 0)).signed_distance == pytest.approx(0.25)
    assert volume.get((0, 0, 0)).weight == 2.0
    assert (volume.truncation, volume.max_weight) == (1.0, 2.0)
    staged.integrate([TSDFObservation((1, 0, 0), 0.5, 1.0)])
    assert volume.get((1, 0, 0)) is None


def test_transaction_rolls_back_preexisting_values_after_multiple_valid_updates():
    volume = WeightedTSDF()
    volume.integrate([TSDFObservation((0, 0, 0), 0.2, 3.0)])
    before = volume.items()
    with pytest.raises(RuntimeError, match="later frame failed"):
        with volume.transaction() as staged:
            staged.integrate([TSDFObservation((0, 0, 0), 0.7, 1.0)])
            staged.integrate([TSDFObservation((1, 0, 0), 0.3, 1.0)])
            raise RuntimeError("later frame failed")
    assert volume.items() == before


def test_transaction_rolls_back_grid_binding_on_failure():
    from printforge.fusion import VoxelGrid

    volume = WeightedTSDF()
    grid = VoxelGrid(0.1)
    with pytest.raises(RuntimeError):
        with volume.transaction() as staged:
            staged.bind_grid(grid)
            staged.integrate([TSDFObservation((0, 0, 0), 0.1, 1.0)])
            raise RuntimeError("failure")
    assert volume.grid is None
    assert len(volume) == 0
    with volume.transaction() as staged:
        staged.bind_grid(grid)
    assert volume.grid is grid
