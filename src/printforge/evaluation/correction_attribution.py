"""Independent four-way diagnosis of already retained correction candidates.

Only NumPy and the standard library are used. This module does not import
production metric, correction, pose, or acceptance helpers. All variants use
one frozen source camera-zero frame and one frozen sensor camera-zero frame;
none is aligned, rescaled, accepted, or rejected using these diagnostics.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path, PurePosixPath

import numpy as np

VARIANTS = ("source", "pose_only", "depth_only", "joint")
_FIELDS = ("depth", "confidence", "pointmap", "world_from_camera", "valid_mask", "intrinsics")
_DEFAULT_SETTINGS = {
    "pose_rigidity_absolute_tolerance": 1e-6,
    "projective_absolute_tolerance_m": 1e-8,
    "projective_relative_tolerance": 1e-6,
    "reference_metric_absolute_tolerance_m": 1e-9,
    "reference_metric_relative_tolerance": 1e-6,
}


def _numeric(value, name):
    array = np.asarray(value)
    if array.dtype.kind not in "fiu":
        raise ValueError(f"{name} must contain real numeric values")
    return array.astype(np.float64, copy=False)


def _pose(value, settings):
    pose = _numeric(value, "pose")
    tolerance = settings["pose_rigidity_absolute_tolerance"]
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("pose must be a finite 4x4 camera-to-world matrix")
    rotation = pose[:3, :3]
    if (not np.allclose(pose[3], [0, 0, 0, 1], rtol=0, atol=tolerance)
            or not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=tolerance)
            or abs(np.linalg.det(rotation) - 1) > tolerance):
        raise ValueError("pose must be a rigid proper camera-to-world transform")
    return pose


def _to_camera(world_points, pose):
    return (world_points - pose[:3, 3]) @ pose[:3, :3]


def _to_anchor(camera_points, pose, origin):
    rotation = origin[:3, :3].T @ pose[:3, :3]
    translation = origin[:3, :3].T @ (pose[:3, 3] - origin[:3, 3])
    return camera_points @ rotation.T + translation


def _view(value, settings, *, require_all_mask_valid=True, projective=True):
    if not isinstance(value, dict) or any(key not in value for key in _FIELDS):
        raise ValueError("a retained view must contain all six geometry fields")
    depth = _numeric(value["depth"], "depth")
    mask = np.asarray(value["valid_mask"])
    confidence = _numeric(value["confidence"], "confidence")
    points = _numeric(value["pointmap"], "pointmap")
    k = _numeric(value["intrinsics"], "intrinsics")
    pose = _pose(value["world_from_camera"], settings)
    if depth.ndim != 2 or not depth.size:
        raise ValueError("retained depth must be a nonempty HxW array")
    if (mask.shape != depth.shape or mask.dtype != np.bool_
            or confidence.shape != depth.shape or points.shape != (*depth.shape, 3)):
        raise ValueError("retained arrays must share one pixel grid and a boolean mask")
    if (not np.isfinite(confidence).all() or np.any((confidence < 0) | (confidence > 1))):
        raise ValueError("retained confidence must be finite and in [0,1]")
    if (k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0
            or not np.array_equal(k[2], [0., 0., 1.]) or k[0, 1] != 0 or k[1, 0] != 0):
        raise ValueError("retained intrinsics must be finite undistorted pinhole K")
    with np.errstate(over="raise", invalid="ignore"):
        camera_points = _to_camera(points, pose)
    valid = (mask & np.isfinite(depth) & (depth > 0)
             & np.isfinite(camera_points).all(axis=-1) & (camera_points[..., 2] > 0))
    if require_all_mask_valid and not np.array_equal(valid, mask):
        raise ValueError("retained geometry lost a source-valid observation")
    consistency = None
    if projective:
        if not valid.any():
            raise ValueError("projective check requires at least one source-valid observation")
        v, u = np.indices(depth.shape, dtype=np.float64)
        rays = np.stack(((u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1],
                         np.ones_like(u)), axis=-1)
        expected = rays[valid] * depth[valid, None]
        errors = np.linalg.norm(camera_points[valid] - expected, axis=-1)
        limits = (settings["projective_absolute_tolerance_m"]
                  + settings["projective_relative_tolerance"] * np.linalg.norm(expected, axis=-1))
        if not np.isfinite(errors).all() or np.any(errors > limits):
            raise ValueError("stored camera pointmap is inconsistent with K/depth projection")
        consistency = {
            "checked_pixels": int(valid.sum()),
            "max_euclidean_difference_m": float(errors.max()),
            "max_absolute_z_difference_m": float(
                np.max(np.abs(camera_points[valid, 2] - depth[valid])),
            ),
            "max_fraction_of_fixed_tolerance": float(np.max(errors / limits)),
            "definition": "norm(stored own-camera XYZ - K ray * stored camera-Z depth)",
        }
    return {
        "depth": depth, "mask": mask, "confidence": confidence,
        "intrinsics": k, "pose": pose, "camera_points": camera_points,
        "valid": valid, "projective_consistency": consistency,
    }


def _metrics(predicted, reference):
    residual = predicted - reference
    squared = np.einsum("ij,ij->i", residual, residual)
    mse = float(np.mean(squared))
    result = {
        "mean_xyz_error_m": float(np.mean(np.sqrt(squared))),
        "mse_m2": mse, "rmse_m": math.sqrt(mse),
    }
    if not all(math.isfinite(value) for value in result.values()):
        raise ValueError("diagnostic metrics exceed finite numerical range")
    return result


def _id_hash(values):
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


def attribute_correction(
    source, candidate, reference_points, reference_pose, *,
    source_origin, reference_origin, paired_mask, raw_pixel_ids, settings=None,
):
    """Evaluate source/pose-only/depth-only/joint on one pre-frozen pixel domain.

    The term ``depth_only`` replaces the complete retained local camera shape,
    not just its Z coordinate. The retained candidate is checked against K and
    depth; it is never silently rebuilt or stripped of invalid observations.
    Camera metrics therefore agree for source/pose-only and depth-only/joint.
    """
    settings = {**_DEFAULT_SETTINGS, **(settings or {})}
    first = _view(source, settings)
    second = _view(candidate, settings)
    for key in ("mask", "confidence", "intrinsics"):
        if not np.array_equal(first[key], second[key]):
            raise ValueError(f"candidate changed frozen {key}")
    if first["depth"].shape != second["depth"].shape:
        raise ValueError("candidate changed the source pixel grid")
    ref = _numeric(reference_points, "reference points")
    mask, ids = np.asarray(paired_mask), np.asarray(raw_pixel_ids)
    if (ref.shape != (*first["depth"].shape, 3) or mask.shape != first["depth"].shape
            or mask.dtype != np.bool_ or ids.shape != mask.shape or ids.dtype.kind not in "iu"
            or np.any(ids < 0) or np.unique(ids).size != ids.size):
        raise ValueError("paired domain must have unique pixel IDs and matching XYZ/mask grids")
    if not mask.any() or np.any(mask & ~first["valid"]) or np.any(mask & ~second["valid"]):
        raise ValueError("every frozen paired observation must remain source/candidate valid")
    reference = ref[mask]
    if not np.isfinite(reference).all() or np.any(reference[:, 2] <= 0):
        raise ValueError("frozen reference points must be finite and positive-Z")
    origin = _pose(source_origin, settings)
    ref_origin = _pose(reference_origin, settings)
    ref_pose = _pose(reference_pose, settings)
    reference_anchor = _to_anchor(reference, ref_pose, ref_origin)
    shapes = {"source": first["camera_points"][mask], "candidate": second["camera_points"][mask]}
    definitions = {
        "source": ("source", first["pose"]), "pose_only": ("source", second["pose"]),
        "depth_only": ("candidate", first["pose"]), "joint": ("candidate", second["pose"]),
    }
    metrics = {}
    for label, (shape_name, pose) in definitions.items():
        camera = shapes[shape_name]
        metrics[label] = {
            "camera": _metrics(camera, reference),
            "anchor": _metrics(_to_anchor(camera, pose, origin), reference_anchor),
        }
    ratios = second["depth"][first["valid"]] / first["depth"][first["valid"]]
    if not np.isfinite(ratios).all() or np.any(ratios <= 0):
        raise ValueError("candidate depth factors must remain finite and positive")
    median = float(np.median(ratios))
    delta_rotation = np.linalg.solve(first["pose"][:3, :3], second["pose"][:3, :3])
    angle = 0.0 if np.array_equal(first["pose"][:3, :3], second["pose"][:3, :3]) else float(
        np.degrees(np.arccos(np.clip((np.trace(delta_rotation) - 1) / 2, -1, 1))),
    )
    payload_equal = {
        key: bool(np.array_equal(source[key], candidate[key], equal_nan=True)) for key in _FIELDS
    }
    changed_fields = [key for key in ("world_from_camera", "depth", "pointmap")
                      if not payload_equal[key]]
    return {
        "paired_count": int(mask.sum()), "paired_pixel_ids_sha256": _id_hash(np.sort(ids[mask])),
        "source_valid_count": int(first["valid"].sum()),
        "candidate_changed": bool(changed_fields),
        "candidate_changed_fields": changed_fields,
        "candidate_payload_equal_to_source": payload_equal,
        "pose_delta": {
            "camera_centre_distance_m": float(np.linalg.norm(
                second["pose"][:3, 3] - first["pose"][:3, 3],
            )),
            "relative_rotation_degrees": angle,
            "rotation_definition": "trace angle of solve(R_source, R_candidate), no projection",
        },
        "depth_factor": {
            "median": median, "minimum": float(ratios.min()), "maximum": float(ratios.max()),
            "max_absolute_deviation_from_median": float(np.max(np.abs(ratios - median))),
            "support": "all unchanged source-valid pixels, not sensor-selected pixels",
        },
        "projective_consistency": {
            "source": first["projective_consistency"],
            "candidate": second["projective_consistency"],
        },
        "origins": {"source": origin.tolist(), "reference": ref_origin.tolist(), "fixed": True},
        "variants": metrics,
        "interaction_m2": {frame: math.fsum([
            metrics["joint"][frame]["mse_m2"], -metrics["pose_only"][frame]["mse_m2"],
            -metrics["depth_only"][frame]["mse_m2"], metrics["source"][frame]["mse_m2"],
        ]) for frame in ("camera", "anchor")},
    }


def _digest(path):
    digest, size = hashlib.sha256(), 0
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return {"sha256": digest.hexdigest(), "bytes": size}


def _bound_file(path, expected, root, inventory):
    name = expected.get("file")
    if not isinstance(name, str) or not name or name != name.strip():
        raise ValueError("retained file name must be a canonical relative POSIX path")
    declared = PurePosixPath(name)
    if (declared.is_absolute() or declared.as_posix() != name or ".." in declared.parts
            or "\\" in name or ":" in name or "\x00" in name):
        raise ValueError("retained file name must be a canonical relative POSIX path")
    root, path = Path(root).resolve(strict=True), Path(path)
    if ".." in path.parts or not path.is_relative_to(root):
        raise ValueError("retained file path escapes the artifact root")
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError("retained file must resolve to a regular file inside the artifact root")
    actual = _digest(resolved)
    if actual != {key: expected[key] for key in ("sha256", "bytes")}:
        raise ValueError(f"retained source file fails its recorded digest: {path.name}")
    inventory.append({"file": str(path.relative_to(root)), **actual})
    return resolved


def _bundle(path, *, references=False):
    fields = (("reference_depth", "raw_pixel_ids", "reference_camera_points",
               "reference_world_from_camera") if references else _FIELDS)
    with np.load(path, allow_pickle=False) as archive:
        expected = {f"view_{i}_{key}" for i in range(4) for key in fields}
        if set(archive.files) != expected:
            raise ValueError("retained bundle must contain exactly the fixed four-view fields")
        return [{key: archive[f"view_{i}_{key}"].copy() for key in fields} for i in range(4)]


def _reference(reference, shape, camera):
    depth = _numeric(reference["reference_depth"], "reference depth")
    points = _numeric(reference["reference_camera_points"], "reference camera points")
    ids = np.asarray(reference["raw_pixel_ids"])
    width, height = camera["width"], camera["height"]
    if (depth.shape != shape or points.shape != (*shape, 3) or ids.shape != shape
            or ids.dtype.kind not in "iu" or np.unique(ids).size != ids.size
            or np.any(ids < 0) or np.any(ids >= width * height)
            or not np.isfinite(depth).all() or np.any(depth < 0)):
        raise ValueError("reference arrays or original sensor IDs are malformed")
    expected = np.stack((
        (ids % width - camera["cx"]) * depth / camera["fx"],
        (ids // width - camera["cy"]) * depth / camera["fy"], depth,
    ), axis=-1)
    expected[depth == 0] = np.nan
    # Reference unprojection is checked independently; minor expression-order
    # roundoff is bounded before any paired geometry is evaluated.
    if not np.allclose(points, expected, rtol=1e-12, atol=1e-12, equal_nan=True):
        raise ValueError("reference points do not match original sensor pixel rays")
    return depth, points, ids


def _same_run_context(root, protocol):
    path = root / "report.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    if (report.get("passed") is not True or report.get("status") != "completed"
            or list(report["protocol"]["scenes"]) != protocol["scenes"]
            or list(report["protocol"]["families"]) != protocol["families"]
            or set(report["scenes"]) != set(protocol["scenes"])):
        raise ValueError("input must be the complete fixed five-scene Phase 2.8 experiment")
    context = {key: report.get(key) for key in (
        "protocol_version", "protocol_sha256", "provenance",
    )}
    # Each standalone scene record must equal the one committed to the complete
    # run report; avoid keeping the 52 MB report's decoded graph in memory.
    scene_hashes = {name: hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()).hexdigest() for name, value in report["scenes"].items()}
    return context, scene_hashes, {"file": "report.json", **_digest(path)}


def _close(actual, expected, settings):
    return math.isclose(
        actual, expected, abs_tol=settings["reference_metric_absolute_tolerance_m"],
        rel_tol=settings["reference_metric_relative_tolerance"],
    )


def _pooled(rows):
    count = sum(row["paired_count"] for row in rows)
    variants = {}
    for variant in VARIANTS:
        variants[variant] = {}
        for frame in ("camera", "anchor"):
            means = {key: math.fsum(
                row["paired_count"] * row["variants"][variant][frame][key] for row in rows
            ) / count for key in ("mean_xyz_error_m", "mse_m2")}
            variants[variant][frame] = {**means, "rmse_m": math.sqrt(means["mse_m2"])}
    return {"paired_count": count, "variants": variants, "interaction_m2": {
        frame: math.fsum(row["paired_count"] * row["interaction_m2"][frame] for row in rows) / count
        for frame in ("camera", "anchor")
    }}


def _aggregate(rows, protocol):
    scene_summaries = []
    for scene in protocol["scenes"]:
        for family in protocol["families"]:
            for domain, indices in protocol["view_domains"].items():
                selected = [row for row in rows if row["scene"] == scene
                            and row["family"] == family and row["view_index"] in indices]
                if len(selected) != len(indices):
                    raise ValueError("aggregation cannot omit a fixed view")
                scene_summaries.append({"scene": scene, "family": family, "view_domain": domain,
                                        **_pooled(selected)})
    summaries = []
    for group, names in {"all": protocol["scenes"], **protocol["scene_groups"]}.items():
        for family in protocol["families"]:
            for domain in protocol["view_domains"]:
                selected = [row for row in scene_summaries if row["scene"] in names
                            and row["family"] == family and row["view_domain"] == domain]
                if len(selected) != len(names):
                    raise ValueError("aggregation cannot omit a fixed scene")
                variants = {variant: {frame: {key: math.fsum(
                    row["variants"][variant][frame][key] for row in selected
                ) / len(selected) for key in ("mean_xyz_error_m", "mse_m2", "rmse_m")}
                    for frame in ("camera", "anchor")} for variant in VARIANTS}
                summaries.append({
                    "group": group, "family": family, "view_domain": domain,
                    "scene_count": len(names),
                    "scene_weights": {name: 1 / len(names) for name in names},
                    "variants": variants, "interaction_m2": {frame: math.fsum(
                        row["interaction_m2"][frame] for row in selected
                    ) / len(selected) for frame in ("camera", "anchor")},
                })
    return scene_summaries, summaries


def attribute_spatial_artifact(root: Path, protocol_path: Path) -> dict:
    """Read every fixed case, bind files, diagnose 40 rows and check old scores."""
    root, protocol_path = Path(root).resolve(), Path(protocol_path).resolve()
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if (protocol["protocol_version"] != "printforge-correction-attribution-v1"
            or protocol["expected_rows"] != 40 or protocol["view_indices"] != [0, 1, 2, 3]
            or set(protocol["variants"]) != set(VARIANTS)):
        raise ValueError("unsupported correction-attribution protocol")
    settings = {**_DEFAULT_SETTINGS, **protocol["invariants"]}
    context, scene_hashes, report_file = _same_run_context(root, protocol)
    inventory, rows = [report_file], []
    maximum_difference = 0.0
    for scene in protocol["scenes"]:
        scene_root = root / "scenes" / scene
        scene_path = scene_root / "scene.json"
        result = json.loads(scene_path.read_text(encoding="utf-8"))
        canonical = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if hashlib.sha256(canonical.encode()).hexdigest() != scene_hashes[scene]:
            raise ValueError("standalone scene differs from complete source report")
        inventory.append({"file": str(scene_path.relative_to(root)), **_digest(scene_path)})
        data = {}
        for family in protocol["families"]:
            prior = result["source_cases"][family]
            bundles = {}
            for key, field in (("original", "retained_prediction_bundle"),
                               ("reference", "retained_evaluation_bundle")):
                binding = prior[field]
                path = _bound_file(scene_root / binding["file"], binding, root, inventory)
                bundles[key] = _bundle(path, references=key == "reference")
            binding = prior["source_report_bundle"]
            source_report = json.loads(_bound_file(
                scene_root / binding["file"], binding, root, inventory,
            ).read_text(encoding="utf-8"))
            if source_report["case"]["frame_indices"] != protocol["view_indices"]:
                raise ValueError("source view order differs from the fixed four-view protocol")
            bundles["source_report"] = source_report
            for key, stage in (("source", protocol["source_stage"]),
                               ("candidate", protocol["candidate_stage"])):
                name = f"{family}_{stage}_518_4v"
                case = result["cases"][name]
                path = _bound_file(scene_root / name / case["bundle"]["file"],
                                   case["bundle"], root, inventory)
                bundles[key] = _bundle(path)
                if [v["image_id"] for v in case["output_views"]] != [
                    v["image_id"] for v in source_report["output_views"]
                ]:
                    raise ValueError("retained candidate/source image identity changed")
            data[family] = bundles
        identities = [[view["image_id"] for view in values["source_report"]["output_views"]]
                      for values in data.values()]
        if any(value != identities[0] for value in identities[1:]):
            raise ValueError("source families disagree on ordered image identities")
        for i in protocol["view_indices"]:
            prepared = {}
            for family, bundles in data.items():
                original = _view(bundles["original"][i], settings,
                                 require_all_mask_valid=False, projective=False)
                source = _view(bundles["source"][i], settings)
                if (not np.array_equal(original["mask"], source["mask"])
                        or not np.array_equal(original["valid"], source["valid"])):
                    raise ValueError("hard-pair changed original learned source validity")
                depth, points, ids = _reference(
                    bundles["reference"][i], source["depth"].shape,
                    bundles["source_report"]["dataset_manifest"]["camera"],
                )
                prepared[family] = {"depth": depth, "points": points, "ids": ids,
                                    "valid": original["valid"]}
            common_ids = np.intersect1d(*[value["ids"] for value in prepared.values()])
            if not common_ids.size:
                raise ValueError("source families have no common original sensor IDs")
            positions, common_valid = {}, np.ones(len(common_ids), dtype=bool)
            for family, value in prepared.items():
                order = np.argsort(value["ids"], axis=None)
                positions[family] = order[np.searchsorted(value["ids"].ravel()[order], common_ids)]
                common_valid &= value["valid"].ravel()[positions[family]]
            primary = protocol["families"][0]
            selected = positions[primary]
            ref_depth = prepared[primary]["depth"].ravel()[selected]
            reference_valid = (np.isfinite(ref_depth) & (ref_depth > 0)
                               & (ref_depth <= protocol["domain"]["reference_max_depth_m"]))
            for family in protocol["families"][1:]:
                other = positions[family]
                if (not np.array_equal(ref_depth, prepared[family]["depth"].ravel()[other])
                        or not np.array_equal(prepared[primary]["points"].reshape(-1, 3)[selected],
                                              prepared[family]["points"].reshape(-1, 3)[other],
                                              equal_nan=True)
                        or not np.array_equal(
                            data[primary]["reference"][i]["reference_world_from_camera"],
                            data[family]["reference"][i]["reference_world_from_camera"],
                        )):
                    raise ValueError("families disagree on common sensor geometry")
            paired = common_valid & reference_valid
            domain = {
                "common_sample_pixels": int(len(common_ids)),
                "source_common_valid_pixels": int(common_valid.sum()),
                "paired_valid_pixels": int(paired.sum()),
                "sample_ids_sha256": _id_hash(common_ids),
                "source_common_prediction_mask_sha256": hashlib.sha256(
                    common_valid.astype("uint8").tobytes(),
                ).hexdigest(),
                "sensor_valid_mask_sha256": hashlib.sha256(
                    reference_valid.astype("uint8").tobytes(),
                ).hexdigest(),
            }
            original_domain = "anchors" if i < 2 else "unconditioned_views"
            published = next(row for row in result["comparison"][original_domain]["frame_domains"]
                             if row["frame_index"] == i)
            for key in ("common_sample_pixels", "sample_ids_sha256",
                        "source_common_prediction_mask_sha256", "sensor_valid_mask_sha256"):
                if domain[key] != published[key]:
                    raise ValueError(f"frozen domain differs from published {key}")
            if domain["paired_valid_pixels"] != published["all_case_valid_prediction_pixels"]:
                raise ValueError("frozen paired count differs from the published acceptance domain")
            for family, bundles in data.items():
                values = prepared[family]
                mask = np.zeros(values["ids"].shape, dtype=bool)
                mask.ravel()[positions[family][paired]] = True
                own_reference_valid = (
                    (values["depth"] > 0)
                    & (values["depth"] <= protocol["domain"]["reference_max_depth_m"])
                )
                own_count = int((values["valid"] & own_reference_valid).sum())
                diagnosed = attribute_correction(
                    bundles["source"][i], bundles["candidate"][i], values["points"],
                    bundles["reference"][i]["reference_world_from_camera"],
                    source_origin=bundles["source"][0]["world_from_camera"],
                    reference_origin=bundles["reference"][0]["reference_world_from_camera"],
                    paired_mask=mask, raw_pixel_ids=values["ids"], settings=settings,
                )
                outcomes = [row for row in result["acceptance_evaluation"]
                            if row["family"] == family and row["view_index"] == i]
                if len(outcomes) != 1:
                    raise ValueError("source report must contain every unique family/view outcome")
                outcome = outcomes[0]
                differences = {}
                for variant, label in (("source", "source"), ("joint", "candidate")):
                    for frame in ("camera", "anchor"):
                        actual = diagnosed["variants"][variant][frame]["rmse_m"]
                        expected = outcome[f"{label}_{frame}_rmse_m"]
                        differences[f"{label}_{frame}_rmse_m"] = abs(actual - expected)
                        maximum_difference = max(maximum_difference, abs(actual - expected))
                        if not _close(actual, expected, settings):
                            raise ValueError(
                                "independent source/joint RMSE disagrees with published outcome"
                            )
                rows.append({
                    "scene": scene, "scene_group": result["scene_group"], "family": family,
                    "view_index": i, "view_domain": "anchors" if i < 2 else "later",
                    "input_image_id": bundles["source_report"]["output_views"][i]["image_id"],
                    **diagnosed,
                    "domain": {
                        **domain, "family_source_paired_pixels": own_count,
                        "excluded_by_cross_family_common_domain": own_count - int(paired.sum()),
                        "matches_phase28_published_domain": True,
                    },
                    "existing_acceptance": {key: outcome[key] for key in (
                        "legacy_accepted", "accepted", "decision_status",
                    )},
                    "published_rmse_absolute_differences_m": differences,
                })
    if len(rows) != protocol["expected_rows"]:
        raise ValueError("diagnostics must retain all forty fixed observations")
    scene_summaries, summaries = _aggregate(rows, protocol)
    return {
        "protocol_version": protocol["protocol_version"],
        "protocol_sha256": _digest(protocol_path)["sha256"],
        "status": "completed", "passed": True,
        "source_context": context, "input_files": inventory,
        "implementation_sha256": _digest(Path(__file__))["sha256"],
        "numpy_version": np.__version__, "row_count": len(rows), "rows": rows,
        "scene_summaries": scene_summaries, "macro_summaries": summaries,
        "max_published_rmse_difference_m": maximum_difference,
        "protocol": protocol,
        "production_candidate_or_acceptance_changed": False,
        "model_inference_executed": False,
        "metric_scale_verified": False, "physical_scale_verified": False,
        "new_blind_generalization_claim": False,
        "interpretation": (
            "Fixed post-hoc counterfactual diagnostics; signed MSE interactions "
            "are not causal percentages."
        ),
    }


def attribution_markdown(report):
    """Human-readable fixed inventory; all forty rows remain in the JSON."""
    lines = [
        "# Phase 2.9 — pose/depth correction diagnostics", "",
        "This is a post-hoc diagnosis of all 40 retained Phase 2.8 family/view candidates.",
        "It changes no candidate, threshold, acceptance decision, model default or training.",
        "The historical outcomes were known; this is not new blind generalization evidence.", "",
        f"Protocol SHA-256: `{report['protocol_sha256']}`.",
        f"Independent source/joint RMSE maximum difference from the retained report: "
        f"**{report['max_published_rmse_difference_m']:.6g} m**.", "",
        "## Definition and fixed domain", "",
        "Source = original hard-pair shape/pose; pose-only substitutes candidate pose; "
        "depth-only substitutes the candidate's complete local camera shape; joint uses both.",
        "All variants use the same source camera-0 origin and the same sensor camera-0 origin. "
        "No variant is independently aligned or rescaled.",
        "The common sensor IDs, original two-family source masks and sensor depth (0, 5] m "
        "are frozen. Candidates cannot discard points. Counts and SHA-256 domain bindings "
        "match the existing Phase 2.8 comparison exactly; per-family exclusions are recorded.",
        "Camera metrics are unchanged by pose-only replacement by construction. "
        "Anchor metrics expose how the local shape and pose interact in a common frame.", "",
        "Interaction = joint MSE - pose-only MSE - depth-only MSE + source MSE, in m². "
        "Its sign is algebraic; it is neither a causal share nor an additive RMSE term.", "",
        "## Equal-scene macro results", "",
        "Within a scene, selected views pool the fixed pixel observations. Across scenes "
        "each scene has equal weight; macro RMSE is mean scene RMSE.", "",
        "Anchor RMSE in **cm**, interaction in **m²**:", "",
        "| Group | Family | Views | Source | Pose only | Depth only | Joint | Interaction |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in report["macro_summaries"]:
        scores = " | ".join(f"{row['variants'][name]['anchor']['rmse_m'] * 100:.5f}"
                            for name in VARIANTS)
        lines.append(f"| {row['group']} | {row['family']} | {row['view_domain']} | "
                     f"{scores} | {row['interaction_m2']['anchor']:.8g} |")
    lines.extend([
        "", "## Complete per-view inventory", "",
        "Anchor RMSE in cm; the JSON also contains camera/anchor mean XYZ, MSE, exact "
        "paired counts/hashes, projective checks, pose changes and candidate depth factors.", "",
        "| Scene | Family | View | Pairs | Source | Pose only | Depth only | Joint | "
        "Interaction m² |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in report["rows"]:
        scores = " | ".join(f"{row['variants'][name]['anchor']['rmse_m'] * 100:.5f}"
                            for name in VARIANTS)
        lines.append(f"| {row['scene']} | {row['family']} | {row['view_index']} | "
                     f"{row['paired_count']} | {scores} | {row['interaction_m2']['anchor']:.8g} |")
    lines.extend([
        "", "## Limits", "",
        "The historical external scenes remain an existing fixed group, not a new blind set. "
        "First-pair geometry is reference-assisted. These room-scene observations do not "
        "establish independent physical scale, complete-object accuracy or printability.",
        "The local-shape replacement is a diagnostic counterfactual, not a candidate selected "
        "using sensor truth. The analysis does not identify a unique causal error source.",
        "", "Full machine-readable results: [correction_attribution.json]"
        "(phase29/correction_attribution.json).", "",
    ])
    return "\n".join(lines)
