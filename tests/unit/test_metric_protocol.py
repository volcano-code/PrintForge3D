import subprocess
import sys

import pytest

from printforge.cli import build_parser
from printforge.evaluation.captured_protocol import captured_protocol_sha256
from printforge.evaluation.metric_protocol import (
    BASE_CASE_IDS,
    NATIVE_CASE_IDS,
    metric_protocol,
    metric_protocol_sha256,
    metric_scenarios,
    native_case,
)


def test_metric_vs_nonmetric_changes_only_declared_scale_flag_and_label():
    for count in (2, 4):
        control = native_case(f"pose_geometry_only_518_{count}v")
        treatment = native_case(f"pose_metric_518_{count}v")
        changed = {key for key in control if control[key] != treatment[key]}
        assert changed == {"case_id", "constraint_mode", "pose_scale_is_metric"}
        assert control["pose_scale_is_metric"] is False
        assert treatment["pose_scale_is_metric"] is True
        assert control["pose_frame_indices"] == treatment["pose_frame_indices"] == [0, 1]
        assert control["input_modalities"] == ["rgb", "intrinsics", "camera_poses"]


def test_scope_keeps_all_scenes_both_view_counts_and_raw_evidence():
    protocol = metric_protocol()
    assert len(protocol["scenes"]) == 3
    assert len(protocol["cases"]) == 4
    assert len(protocol["scenarios"]) == 8
    assert protocol["base_case_ids"] == list(BASE_CASE_IDS)
    for scenario in metric_scenarios():
        assert scenario["source_case_id"] in (*BASE_CASE_IDS, *NATIVE_CASE_IDS)
        assert scenario["view_count"] in (2, 4)
    assert protocol["input_constraint"]["depth_or_pointmap_inputs"] is False
    assert protocol["input_constraint"]["physical_deployment_validation"] is False
    assert protocol["comparison"]["quality_threshold"] is None
    assert protocol["comparison"]["secondary_frames"] == [2, 3]
    assert protocol["comparison"]["secondary_pose_origin"] == 0
    assert protocol["baseline_calibration"]["sensitivity_measurement_multipliers"] == [
        0.95, 1.0, 1.05,
    ]
    assert protocol["baseline_calibration"]["reference_depth_or_xyz_fit"] is False
    assert captured_protocol_sha256() == (
        "0cae2fe96d79049021bcb052868d035ec005cc6557d5c69b64ad729ad95754bc"
    )


def test_protocol_copies_are_isolated():
    digest = metric_protocol_sha256()
    protocol = metric_protocol()
    protocol["cases"][0]["frame_indices"].append(99)
    protocol["baseline_calibration"]["sensitivity_measurement_multipliers"].clear()
    metric_scenarios()[0]["source_case_id"] = "changed"
    assert metric_protocol_sha256() == digest


@pytest.mark.parametrize("case_id", ["known_k_518_2v", "pose_metric_224_2v", "", None])
def test_unregistered_native_condition_rejected(case_id):
    with pytest.raises(ValueError, match="unknown fixed metric"):
        native_case(case_id)


def test_metric_cli_is_fixed_and_dependency_light():
    parser = build_parser()
    arguments = ["mapanything-metric", "--scene", "cabinet",
                 "--case", "pose_metric_518_4v"]
    for key in ("output", "cache", "source-dir", "torch-home", "hf-home"):
        arguments += [f"--{key}", "path"]
    assert parser.parse_args(arguments).case == "pose_metric_518_4v"
    subprocess.run([
        sys.executable, "-c",
        "import sys; sys.modules['numpy']=None; sys.modules['torch']=None; "
        "sys.modules['PIL']=None; "
        "from printforge.cli import build_parser; "
        "import printforge.evaluation.model_metric; build_parser(); "
        "assert 'mapanything' not in sys.modules",
    ], check=True)
