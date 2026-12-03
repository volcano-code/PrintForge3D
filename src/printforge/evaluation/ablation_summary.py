"""Compare all eight conditions on exactly the same captured sensor pixels."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from numbers import Integral
from pathlib import Path

from printforge.evaluation.ablation_protocol import (
    ablation_protocol,
    factorial_contrasts,
    protocol_sha256,
)
from printforge.evaluation.model_diagnostics import depth_bias_diagnostics
from printforge.evaluation.visibility_benchmark import _provenance


def _index_view(view):
    """Index one native prediction without interpolating depths or identities."""
    keys = ("raw_pixel_ids", "reference", "prediction", "mask")
    arrays = [view[key] for key in keys]
    if not len(arrays[0]) or any(len(a) != len(arrays[0]) for a in arrays):
        raise ValueError("evaluation arrays must have equal nonempty heights")
    width = len(arrays[0][0])
    indexed = {}
    for rows in zip(*arrays, strict=True):
        if not width or any(len(row) != width for row in rows):
            raise ValueError("evaluation arrays must have equal rectangular shapes")
        for raw_id, reference, prediction, mask in zip(*rows, strict=True):
            if isinstance(raw_id, bool) or not isinstance(raw_id, Integral) or raw_id < 0:
                raise ValueError("raw pixel IDs must be nonnegative integers")
            if raw_id in indexed:
                raise ValueError("raw pixel IDs must be injective within a downsampled view")
            if mask not in (False, True):
                raise ValueError("prediction mask entries must be boolean or zero/one")
            reference, prediction = float(reference), float(prediction)
            if not math.isfinite(reference) or reference < 0:
                raise ValueError("captured sensor reference must be finite and nonnegative")
            indexed[int(raw_id)] = (reference, prediction, bool(mask))
    return indexed


def exact_pixel_comparison(case_views: dict) -> dict:
    """Require all cases and use only anchor frames 0/1 throughout the factorial.

    Sampling-domain intersection depends only on source pixel identities, never
    prediction values. Its valid-reference denominator is retained even when
    prediction masks discard samples. A second result uses the common valid
    prediction mask and reports how much of the domain it removes.
    """
    expected = [case["case_id"] for case in ablation_protocol()["cases"]]
    if set(case_views) != set(expected):
        raise ValueError("complete eight-case protocol is required for common-pixel comparison")
    if any(len(views) != 2 for views in case_views.values()):
        raise ValueError("comparison requires exactly the two declared anchor frames")
    index = {case_id: [_index_view(v) for v in case_views[case_id]] for case_id in expected}
    references = []
    predictions = {case_id: [] for case_id in expected}
    individual_masks = {case_id: [] for case_id in expected}
    common_mask, frame_domains = [], []
    max_depth = ablation_protocol()["reference_max_depth_m"]
    for frame in (0, 1):
        sample_ids = set.intersection(*(set(index[c][frame]) for c in expected))
        if not sample_ids:
            raise ValueError("fixed conditions have no common original sensor samples")
        refs, preds = [], {c: [] for c in expected}
        masks, shared = {c: [] for c in expected}, []
        valid_reference_count = 0
        for raw_id in sorted(sample_ids):
            values = {c: index[c][frame][raw_id] for c in expected}
            reference = values[expected[0]][0]
            if any(value[0] != reference for value in values.values()):
                raise ValueError("same raw pixel ID has inconsistent sensor reference depth")
            refs.append(reference)
            valid_reference = 0 < reference <= max_depth
            valid_reference_count += int(valid_reference)
            for case_id, (_, prediction, mask) in values.items():
                preds[case_id].append(prediction)
                masks[case_id].append(mask and math.isfinite(prediction) and prediction > 0)
            shared.append(all(masks[c][-1] for c in expected))
        references.append(refs)
        common_mask.append(shared)
        for case_id in expected:
            predictions[case_id].append(preds[case_id])
            individual_masks[case_id].append(masks[case_id])
        common_pairs = sum(
            valid and 0 < ref <= max_depth for ref, valid in zip(refs, shared, strict=True)
        )
        frame_domains.append({
            "frame_index": frame, "common_sample_pixels": len(sample_ids),
            "native_sample_pixels_by_case": {c: len(index[c][frame]) for c in expected},
            "common_fraction_of_smallest_native_grid": (
                len(sample_ids) / min(len(index[c][frame]) for c in expected)
            ),
            "sensor_valid_common_sample_pixels": valid_reference_count,
            "all_case_valid_prediction_pixels": common_pairs,
            "all_case_prediction_coverage": (
                common_pairs / valid_reference_count if valid_reference_count else 0.0
            ),
            "sample_ids_sha256": hashlib.sha256(
                json.dumps(sorted(sample_ids), separators=(",", ":")).encode()
            ).hexdigest(),
        })
    # Flatten explicitly: a generic input may have unequal common domains per
    # frame, and the raw depth metric requires rectangular rows.
    ref_flat = ([x for row in references for x in row],)
    shared_flat = ([x for row in common_mask for x in row],)
    results = {}
    for case_id in expected:
        pred_flat = ([x for row in predictions[case_id] for x in row],)
        individual_flat = ([x for row in individual_masks[case_id] for x in row],)
        results[case_id] = {
            "individual_mask": depth_bias_diagnostics(ref_flat, pred_flat, individual_flat),
            "all_case_common_mask": depth_bias_diagnostics(ref_flat, pred_flat, shared_flat),
        }
    contrasts = []
    for contrast in factorial_contrasts():
        control, treatment = (results[contrast[key]] for key in ("control", "treatment"))
        differences = {}
        for metric in ("mae_m", "rmse_m", "abs_rel", "mean_signed_error_m"):
            before, after = (r["all_case_common_mask"][metric] for r in (control, treatment))
            differences[metric] = (
                after - before if before is not None and after is not None else None
            )
        differences["individual_prediction_coverage"] = (
            treatment["individual_mask"]["prediction_coverage"]
            - control["individual_mask"]["prediction_coverage"]
        )
        contrasts.append({**contrast, "treatment_minus_control": differences})
    return {
        "anchor_frame_indices": [0, 1], "frame_domains": frame_domains,
        "sampling_alignment": "identical original sensor pixel IDs; no interpolation",
        "prediction_alignment": "none", "cases": results, "contrasts": contrasts,
        "interpretation": "paired one-scene diagnostics; no fitted scale and no quality gate",
    }


def _load_case(report_path, report):
    import numpy as np

    root = report_path.parent
    expected_files = {"predictions.npz", "evaluation.npz"}
    bundles = report.get("bundles", [])
    if len(bundles) != 2 or {item["file"] for item in bundles} != expected_files:
        raise ValueError("each case must bind both prediction and evaluation bundles")
    for item in bundles:
        path = root / item["file"]
        if (path.stat().st_size != item["bytes"]
                or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]):
            raise ValueError("case bundle checksum mismatch")
    with np.load(root / "predictions.npz", allow_pickle=False) as predictions, np.load(
        root / "evaluation.npz", allow_pickle=False,
    ) as evaluation:
        views = []
        width, height = report["case"]["expected_output_wh"]
        camera = report["dataset_manifest"]["camera"]
        source_pixels = camera["width"] * camera["height"]
        for i in (0, 1):
            arrays = {
                "raw_pixel_ids": evaluation[f"view_{i}_raw_pixel_ids"],
                "reference": evaluation[f"view_{i}_reference_depth"],
                "prediction": predictions[f"view_{i}_depth"],
                "mask": predictions[f"view_{i}_valid_mask"],
            }
            if any(array.shape != (height, width) for array in arrays.values()):
                raise ValueError("case bundle shape differs from the fixed resolution")
            ids = arrays["raw_pixel_ids"]
            if (not np.issubdtype(ids.dtype, np.integer) or ids.min() < 0
                    or ids.max() >= source_pixels or arrays["mask"].dtype != np.bool_):
                raise ValueError("case source pixel IDs or prediction mask are invalid")
            audit = report["evaluation"]["views"][i]["preprocessing_audit"]
            if (audit["source_pixel_count"] != source_pixels
                    or audit["sampled_pixel_count"] != width * height
                    or audit["rgb_only_and_known_k_pixels_identical"] is not True
                    or hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()
                    != audit["raw_pixel_ids_sha256"]):
                raise ValueError("case source pixel trace differs from its preprocessing audit")
            views.append({key: array.tolist() for key, array in arrays.items()})
        return views


def _validate_report_provenance(reports, current_provenance=None):
    """Do not compare stale artifacts, changed images, or a different package."""
    from printforge.datasets import tum_manifest

    expected_cases = {case["case_id"]: case for case in ablation_protocol()["cases"]}
    provenance_keys = (
        "source_commit", "checkout_commit", "python_package_sha256", "github_run_url",
        "working_tree_dirty",
    )
    signatures, image_signatures = [], []
    for case_id, report in reports.items():
        if (report.get("protocol_sha256") != protocol_sha256()
                or report.get("protocol") != ablation_protocol()
                or report.get("case") != expected_cases[case_id]):
            raise ValueError("case report does not match the fixed protocol")
        provenance = report["provenance"]
        if provenance.get("working_tree_dirty") is not False:
            raise ValueError("case source checkout must be clean")
        if any(not provenance.get(key) for key in provenance_keys[:-1]):
            raise ValueError("case source/package/run provenance must be present")
        signatures.append(json.dumps({key: provenance[key] for key in provenance_keys}))
        modalities = report["model_metadata"]["input_modalities"]
        if (report.get("status") != "completed"
                or report.get("model_inference_executed") is not True
                or modalities != report["case"]["input_modalities"]
                or report["model_metadata"]["metric_scale_verified"] is not False):
            raise ValueError("case inference/modality/metric-scale contract differs")
        seconds, rss = report.get("inference_seconds"), report.get("process_peak_rss_bytes")
        if (isinstance(seconds, bool) or not isinstance(seconds, (int, float))
                or not math.isfinite(seconds) or seconds <= 0
                or isinstance(rss, bool) or not isinstance(rss, Integral) or rss <= 0):
            raise ValueError("completed case must retain finite timing and positive peak RSS")
        hashes = report["model_metadata"]["input_sha256"]
        if len(hashes) != len(report["case"]["frame_indices"]):
            raise ValueError("input identity count differs from fixed case")
        image_signatures.append(hashes[:2])
        manifest = report["dataset_manifest"]
        if manifest != tum_manifest():
            raise ValueError("case dataset manifest differs from the pinned public fixture")
        for frame_index, digest in zip(report["case"]["frame_indices"], hashes, strict=True):
            frame = manifest["frames"][frame_index]
            if manifest["members"][frame["rgb_path"]]["sha256"] != digest:
                raise ValueError("model input hash differs from the pinned dataset manifest")
    if any(signature != signatures[0] for signature in signatures):
        raise ValueError("case source/package/run provenance differs")
    if any(signature != image_signatures[0] for signature in image_signatures):
        raise ValueError("anchor RGB identities differ between conditions")
    if current_provenance is not None:
        current_signature = json.dumps({key: current_provenance[key] for key in provenance_keys})
        if current_signature != signatures[0]:
            raise ValueError("case source/package/run does not match the current summary")
    return {"all_case_provenance_identical": True, "compared_fields": list(provenance_keys)}


def _write_tables(output, report):
    fields = [
        "case", "mae_m", "rmse_m", "mean_signed_error_m", "median_depth_ratio",
        "individual_coverage", "shared_coverage", "inference_seconds", "peak_rss_gib",
    ]
    rows = []
    if report.get("comparison"):
        for case_id, metrics in report["comparison"]["cases"].items():
            shared = metrics["all_case_common_mask"]
            case = report["cases"][case_id]
            rows.append({
                "case": case_id, "mae_m": shared["mae_m"], "rmse_m": shared["rmse_m"],
                "mean_signed_error_m": shared["mean_signed_error_m"],
                "median_depth_ratio": shared["median_predicted_over_sensor_depth"],
                "individual_coverage": metrics["individual_mask"]["prediction_coverage"],
                "shared_coverage": shared["prediction_coverage"],
                "inference_seconds": case["inference_seconds"],
                "peak_rss_gib": case["process_peak_rss_bytes"] / 1024 ** 3,
            })
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Phase 2.3 fixed model ablation", "",
        f"Status: **{report['status']}**. Protocol SHA-256: `{protocol_sha256()}`.", "",
        "Raw camera-Z errors on the same original sensor samples in frames 0/1.",
        "No scale or offset correction. Shared-mask errors and individual coverage are separate.",
        "One public scene, unknown training overlap; no generalization or printability claim.", "",
    ]
    if rows:
        lines += [
            "| Condition | MAE m | RMSE m | Bias m | Median depth ratio | Individual coverage | "
            "Inference s | Peak RSS GiB |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in rows:
            metrics = [row[k] for k in (
                "mae_m", "rmse_m", "mean_signed_error_m", "median_depth_ratio",
                "individual_coverage", "inference_seconds", "peak_rss_gib",
            )]
            cells = [f"{value:.6f}" if value is not None else "unavailable" for value in metrics]
            lines.append(f"| {row['case']} | " + " | ".join(cells) + " |")
        domains = report["comparison"]["frame_domains"]
        lines += ["", "Sampling and shared prediction domain:", ""]
        for domain in domains:
            lines.append(
                f"- Frame {domain['frame_index']}: {domain['common_sample_pixels']} common source "
                f"pixels, {domain['sensor_valid_common_sample_pixels']} valid sensor samples, "
                f"{domain['all_case_valid_prediction_pixels']} valid in all eight predictions."
            )
        lines += ["", "All twelve one-factor contrasts are retained in report.json."]
    else:
        lines += ["No complete comparison was computed.", "", json.dumps(report.get("failure", {}))]
    (output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def summarize_ablation(inputs: Path, output: Path) -> dict:
    """Retain an incomplete report when a case fails; never shrink the protocol."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    result = {
        "protocol_version": ablation_protocol()["protocol_version"],
        "protocol_sha256": protocol_sha256(), "provenance": _provenance(),
        "status": "incomplete", "passed": False, "cases": {},
    }
    expected = {case["case_id"] for case in ablation_protocol()["cases"]}
    reports, paths = {}, {}
    try:
        for path in sorted(Path(inputs).rglob("report.json")):
            report = json.loads(path.read_text(encoding="utf-8"))
            case_id = report.get("case", {}).get("case_id")
            if case_id not in expected:
                continue
            if case_id in reports:
                raise ValueError(f"duplicate report for fixed condition {case_id}")
            reports[case_id], paths[case_id] = report, path
            result["cases"][case_id] = {
                "status": report.get("status"), "passed": report.get("passed", False),
                "stage": report.get("stage"), "failure": report.get("failure"),
                "inference_seconds": report.get("inference_seconds"),
                "process_peak_rss_bytes": report.get("process_peak_rss_bytes"),
                "native_anchor_depth": report.get("evaluation", {}).get("native_anchor_depth"),
                "native_all_view_depth": report.get("evaluation", {}).get("native_all_view_depth"),
                "relative_pose": report.get("evaluation", {}).get("relative_pose"),
                "output_views": report.get("output_views"),
                "evaluation_views": report.get("evaluation", {}).get("views"),
                "raw_topology": report.get("reconstruction", {}).get("raw_topology"),
                "bundles": report.get("bundles"),
            }
        missing = sorted(expected - set(reports))
        failed = sorted(c for c, r in reports.items() if not r.get("passed"))
        if missing or failed:
            result["failure"] = {"missing_conditions": missing, "failed_conditions": failed}
        else:
            result["provenance_checks"] = _validate_report_provenance(reports, result["provenance"])
            comparison = exact_pixel_comparison({
                c: _load_case(paths[c], reports[c]) for c in sorted(expected)
            })
            result["comparison"] = comparison
            usable = all(d["all_case_valid_prediction_pixels"] > 0
                         for d in comparison["frame_domains"])
            result["passed"] = usable
            result["status"] = "completed" if usable else "no_shared_valid_predictions"
    except Exception as exc:
        result["status"] = "failed_summary_validation"
        result["failure"] = {"type": type(exc).__name__, "message": str(exc)}
    (output / "report.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    _write_tables(output, result)
    return result
