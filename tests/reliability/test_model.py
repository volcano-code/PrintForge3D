import pytest

torch = pytest.importorskip("torch")

from printforge.reliability.features import ReprojectionFeatures  # noqa: E402
from printforge.reliability.model import (  # noqa: E402
    ReliabilityMLP,
    masked_bce,
    predict_confidence,
)
from printforge.reliability.train import load_model, train_baseline  # noqa: E402


def test_masked_bce_excludes_invalid_nan_and_has_gradients():
    logits = torch.tensor([0.0, float("nan"), 0.0], requires_grad=True)
    labels = torch.tensor([1.0, float("nan"), 0.0])
    loss = masked_bce(logits, labels, torch.tensor([True, False, True]))
    assert float(loss.detach()) == pytest.approx(0.69314718)
    loss.backward()
    assert logits.grad.tolist() == pytest.approx([-0.25, 0.0, 0.25])


def test_empty_valid_mask_is_finite_differentiable_zero():
    logits = torch.tensor([float("nan"), 1.0], requires_grad=True)
    loss = masked_bce(logits, torch.tensor([float("nan"), 1.0]), torch.zeros(2, dtype=torch.bool))
    assert float(loss.detach()) == 0.0
    loss.backward()
    assert logits.grad.tolist() == [0.0, 0.0]


def test_masked_bce_rejects_broadcasting_and_invalid_valid_labels():
    with pytest.raises(ValueError, match="identical shapes"):
        masked_bce(torch.zeros(2), torch.ones(1), torch.ones(2, dtype=torch.bool))
    with pytest.raises(ValueError, match="boolean"):
        masked_bce(torch.zeros(2), torch.ones(2), torch.ones(2))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        masked_bce(torch.zeros(1), torch.tensor([2.0]), torch.ones(1, dtype=torch.bool))


def test_model_confidence_is_bounded_and_preserves_spatial_shape():
    model = ReliabilityMLP()
    features = torch.rand(2, 3, 4, 4)
    confidence = model.confidence(features)
    assert confidence.shape == (2, 3, 4)
    assert ((confidence >= 0) & (confidence <= 1)).all()
    with pytest.raises(ValueError, match="shape"):
        model(torch.zeros(2, 3))
    with pytest.raises(ValueError, match="finite"):
        model(torch.full((1, 4), float("nan")))


def test_inference_confidence_is_fusion_ready_and_masks_invalid_pixels():
    model = ReliabilityMLP().train()
    features = ReprojectionFeatures(
        (((0.0, 0.0, 1.0, 0.5), (1.0, 1.0, 0.0, 0.0)),),
        ((True, False),),
    )
    confidence = predict_confidence(model, features)
    assert 0 < confidence[0][0] < 1
    assert confidence[0][1] == 0
    assert model.training


def test_zero_predicted_confidence_cannot_insert_voxels():
    from printforge.foundation_models.contracts import CameraIntrinsics
    from printforge.fusion.depth_integration import integrate_depth_frame
    from printforge.fusion.weighted_tsdf import VoxelGrid, WeightedTSDF

    features = ReprojectionFeatures(
        tuple(tuple((1.0, 1.0, 0.0, 0.0) for _ in range(5)) for _ in range(5)),
        tuple((False,) * 5 for _ in range(5)),
    )
    confidence = predict_confidence(ReliabilityMLP(), features)
    volume = WeightedTSDF(truncation=0.1, grid=VoxelGrid(0.1))
    count = integrate_depth_frame(
        volume,
        tuple((1.0,) * 5 for _ in range(5)),
        CameraIntrinsics(10, 10, 2, 2, 5, 5),
        ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
        confidence=confidence,
        voxel_bounds=((-1, -1, 9), (1, 1, 11)),
    )
    assert count == 0
    assert len(volume) == 0


def test_training_is_seeded_scene_disjoint_and_checkpoint_reloads(tmp_path):
    report = train_baseline(tmp_path / "run-a", steps=40)
    repeated = train_baseline(tmp_path / "run-b", steps=40)
    assert report["final_train"]["bce"] < report["initial_train"]["bce"]
    assert report["validation"] == repeated["validation"]
    assert report["final_train"] == repeated["final_train"]
    assert report["reload_max_logit_error"] == 0
    assert not set(report["train_scene_ids"]).intersection(report["validation_scene_ids"])
    assert 0 < report["validation_positive_fraction"] < 1
    assert 0 <= report["validation"]["brier"] <= 1
    assert report["environment"]["device"] == "cpu"
    fusion = report["heldout_fusion"]
    assert fusion == repeated["heldout_fusion"]
    assert fusion["scenes_with_two_nonempty_meshes"] == 4
    assert fusion["scenes_with_missing_mesh"] == 0
    for scene in fusion["scenes"]:
        assert scene["uniform"]["observed_voxel_count"] == scene["learned"]["observed_voxel_count"]
        for mode in ("uniform", "learned"):
            assert scene[mode]["vertex_plane_rmse_m"] >= 0
            assert (tmp_path / "run-a" / "meshes" / scene[mode]["mesh"]).is_file()
    assert (tmp_path / "run-a" / "metrics.json").is_file()
    assert load_model(tmp_path / "run-a" / "checkpoint.pt").training is False
    with pytest.raises(FileExistsError):
        train_baseline(tmp_path / "run-a", steps=40)
