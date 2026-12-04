import subprocess
import sys

import pytest

from printforge.datasets.tum_scenes import scene_manifest
from printforge.evaluation.ablation_protocol import ablation_case, protocol_sha256
from printforge.evaluation.captured_protocol import (
    CASE_IDS,
    SCENE_IDS,
    captured_case,
    captured_contrasts,
    captured_protocol,
    captured_protocol_sha256,
)


def test_fixed_three_scenes_and_four_conditions_preserve_phase23_settings():
    protocol = captured_protocol()
    assert protocol["scenes"] == list(SCENE_IDS)
    assert len(SCENE_IDS) * len(CASE_IDS) == 12
    assert protocol["cases"] == [ablation_case(case_id) for case_id in CASE_IDS]
    assert protocol["anchor_frame_indices"] == [0, 1]
    assert protocol["comparison"]["quality_threshold"] is None
    assert protocol["comparison"]["scale_or_offset_alignment"] == "none"
    assert protocol["observed_surface"]["thresholds_m"] == [0.01, 0.02, 0.05]
    assert protocol["observed_surface"]["raw_pixel_stride"] == 8
    # A new stage may not redefine the earlier eight-condition protocol.
    assert protocol_sha256() == "2fb3b910230e549b12353ab6b9640c3ba595d7be7f022a788974d5f7bf995688"


def test_protocol_selection_matches_all_manifest_records_before_model_execution():
    selected = captured_protocol()["selection"]["selected_rgb_metadata_indices_zero_based"]
    for scene_id in SCENE_IDS:
        manifest = scene_manifest(scene_id)
        assert [frame["rgb_index"] for frame in manifest["frames"]] == selected[scene_id]
        assert manifest["max_rgb_depth_delta_seconds"] == 0.02
        assert manifest["max_pose_bracket_seconds"] == 0.05
        assert all(frame["absolute_rgb_depth_delta_seconds"] <= 0.02
                   for frame in manifest["frames"])
    assert selected["structure_texture_far"] == [60, 120, 180, 241]


def test_nested_mutation_cannot_change_protocol_case_or_contrasts():
    expected = captured_protocol_sha256()
    protocol = captured_protocol()
    protocol["scenes"].clear()
    protocol["cases"][0]["frame_indices"].append(9)
    protocol["observed_surface"]["thresholds_m"][0] = 10
    captured_case(CASE_IDS[0])["input_modalities"].append("depth")
    captured_contrasts()[0]["control"] = "changed"
    assert captured_protocol_sha256() == expected
    assert len(expected) == 64
    assert captured_case(CASE_IDS[0])["input_modalities"] == ["rgb"]


def test_all_four_contrasts_change_exactly_one_retained_factor():
    contrasts = captured_contrasts()
    assert len(contrasts) == 4
    assert len({(c["control"], c["treatment"]) for c in contrasts}) == 4
    for edge in contrasts:
        control, treatment = (captured_case(edge[key]) for key in ("control", "treatment"))
        assert [key for key in ("known_intrinsics", "frame_indices", "resolution_label")
                if control[key] != treatment[key]] == [edge["factor"]]


@pytest.mark.parametrize("case_id", ["rgb_224_2v", "rgb_518_8v", "rgb_512_2v", ""])
def test_other_resolutions_and_view_counts_are_not_runtime_knobs(case_id):
    with pytest.raises(ValueError, match="unknown fixed captured-scene"):
        captured_case(case_id)


def test_new_cli_and_modules_import_without_optional_model_or_array_libraries():
    subprocess.run([
        sys.executable, "-c",
        "import sys; sys.modules['numpy']=None; sys.modules['torch']=None; "
        "sys.modules['PIL']=None; sys.modules['resource']=None; "
        "from printforge.cli import build_parser; "
        "import printforge.evaluation.model_captured; "
        "import printforge.evaluation.captured_geometry; "
        "import printforge.evaluation.captured_summary; "
        "build_parser(); assert 'mapanything' not in sys.modules",
    ], check=True)
