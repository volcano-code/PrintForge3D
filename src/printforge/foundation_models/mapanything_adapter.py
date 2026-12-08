"""Optional MapAnything adapter using its documented Apache checkpoint path.

Install MapAnything in an isolated environment. The base PrintForge3D package
does not import MapAnything or PyTorch until this adapter is instantiated.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from hashlib import sha256
from math import dist, isfinite
from numbers import Integral
from pathlib import Path
from re import fullmatch
from typing import Any

from printforge.foundation_models.contracts import (
    CameraIntrinsics,
    CoordinateFrame,
    DepthConvention,
    LengthUnit,
    ReconstructionBatch,
    ViewPrediction,
    validate_world_from_camera,
)

MAPANYTHING_SOURCE_REVISION = "3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9"
MAPANYTHING_CHECKPOINT = "facebook/map-anything-apache"
MAPANYTHING_CHECKPOINT_REVISION = "00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a"


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _cpu_array(value: Any) -> Any:
    """Detach each dense output once, before any Python scalar access.

    Torch's CPU NumPy view avoids expanding dense maps into Python objects.
    NumPy cannot represent bfloat16; only that dtype needs a float32 copy.
    NumPy itself remains an optional dependency of the model environment.
    """
    if hasattr(value, "detach"):
        value = value.detach().cpu()
        if str(getattr(value, "dtype", "")) == "torch.bfloat16":
            value = value.float()
        value = value.numpy()
    return value


def _pointmap_without_batch(value: Any) -> Any:
    """Accept XYZ maps shaped HxWx3 or 1xHxWx3 without guessing spatial axes."""
    shape = tuple(getattr(value, "shape", ()))
    if len(shape) == 4 and shape[0] == 1:
        value = value[0]
        shape = shape[1:]
    if len(shape) != 3 or shape[-1] != 3 or any(dim <= 0 for dim in shape[:2]):
        raise ValueError("pts3d must have shape HxWx3 or 1xHxWx3")
    return value


def _scalar_map_without_batch(value: Any, spatial_shape: tuple[int, int]) -> Any:
    """Normalize a scalar map using the already known point-map dimensions.

    Scalar maps may be HxW, 1xHxW, HxWx1, or 1xHxWx1. Checking the complete
    expected shape preserves height-one images and rejects multi-scene batches.
    """
    shape = tuple(getattr(value, "shape", ()))
    if shape == spatial_shape:
        return value
    if shape == (1, *spatial_shape):
        return value[0]
    if shape == (*spatial_shape, 1):
        return value[..., 0]
    if shape == (1, *spatial_shape, 1):
        return value[0][..., 0]
    raise ValueError(f"scalar model output must match spatial shape {spatial_shape}")


def _scalar(value: Any) -> float:
    if hasattr(value, "item"):
        return float(value.item())
    return float(value)


def _matrix_without_batch(value: Any, size: int, name: str) -> tuple[tuple[float, ...], ...]:
    value = _cpu_array(value)
    shape = tuple(getattr(value, "shape", ()))
    if shape == (1, size, size):
        value = value[0]
        shape = shape[1:]
    if shape != (size, size):
        raise ValueError(f"{name} must have shape {size}x{size} or 1x{size}x{size}")
    matrix = tuple(tuple(_scalar(value[i][j]) for j in range(size)) for i in range(size))
    if any(not isfinite(entry) for row in matrix for entry in row):
        raise ValueError(f"{name} entries must be finite")
    return matrix


def _bounded_confidence(value: Any) -> tuple[tuple[float, ...], ...]:
    """Map the pinned model's c = 1 + exp(logit) to 1 - 1/c.

    This monotone relative fusion weight lies in [0, 1]; it is not a calibrated
    probability. Invalid confidence is rejected, including on masked pixels.
    """
    rows = []
    for row in value:
        output = []
        for item in row:
            confidence = _scalar(item)
            if not isfinite(confidence) or confidence < 1.0:
                raise ValueError("MapAnything learned confidence must be finite and >= 1")
            output.append(1.0 - 1.0 / confidence)
        rows.append(tuple(output))
    return tuple(rows)


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _intrinsics_matrix(camera: CameraIntrinsics) -> tuple[tuple[float, ...], ...]:
    return (
        (camera.fx, 0.0, camera.cx),
        (0.0, camera.fy, camera.cy),
        (0.0, 0.0, 1.0),
    )


def _calibrated_inputs(paths, cameras):
    """Decode already-oriented RGB and attach original-image calibration only.

    The RGB-only upstream loader applies EXIF transforms, but rotating pixels
    without rotating their calibration would invalidate a camera prior. Require
    callers of the calibrated path to supply that transformation explicitly in
    their input files/calibration instead of guessing one here.
    """
    import numpy as np
    from PIL import Image

    inputs = []
    try:
        camera_values = cameras if cameras is not None else (None,) * len(paths)
        for index, (path, camera) in enumerate(zip(paths, camera_values, strict=True)):
            with Image.open(path) as original:
                if original.getexif().get(274, 1) != 1:
                    raise ValueError(
                        "calibrated images must have identity EXIF orientation; "
                        "orient pixels and calibration together before prediction"
                    )
                if camera is not None and original.size != (camera.width, camera.height):
                    raise ValueError("input calibration dimensions must match the original image")
                view = {
                    "img": original.convert("RGB"),
                    "idx": index,
                    "instance": str(index),
                }
                inputs.append(view)
                if camera is not None:
                    view["intrinsics"] = np.asarray(_intrinsics_matrix(camera), dtype=np.float32)
    except BaseException:
        for view in inputs:
            view["img"].close()
        raise
    return inputs


def _validated_pose_priors(camera_poses, pose_scale_is_metric, view_count):
    """Require an explicit scale interpretation and a nondegenerate pose pair."""
    if camera_poses is None:
        if pose_scale_is_metric is not None:
            raise ValueError("pose_scale_is_metric requires camera_poses")
        return None
    if not isinstance(pose_scale_is_metric, bool):
        raise ValueError("camera_poses require an explicit boolean pose_scale_is_metric")
    try:
        poses = tuple(camera_poses)
    except TypeError as exc:
        raise ValueError("camera_poses must be a sequence of poses or None") from exc
    if len(poses) != view_count:
        raise ValueError("camera_poses count must match image paths")
    if not poses or poses[0] is None:
        raise ValueError("camera_poses must include view 0 as the reference")
    poses = tuple(None if pose is None else validate_world_from_camera(pose) for pose in poses)
    origin = tuple(poses[0][axis][3] for axis in range(3))
    baselines = [
        dist(origin, tuple(pose[axis][3] for axis in range(3)))
        for pose in poses[1:] if pose is not None
    ]
    if not baselines or not all(isfinite(value) for value in baselines) or max(baselines) <= 1e-8:
        raise ValueError("camera_poses require two views with a nonzero finite baseline")
    return poses


def _attach_pose_inputs(inputs, poses, pose_scale_is_metric):
    """Attach fresh float32 pose arrays; absent priors remain absent upstream."""
    import numpy as np
    import torch

    for view, pose in zip(inputs, poses, strict=True):
        if pose is not None:
            view["camera_poses"] = np.asarray(pose, dtype=np.float32)
            view["is_metric_scale"] = torch.tensor([pose_scale_is_metric], dtype=torch.bool)


def _processed_pose_prior(view, expected_pose, expected_metric):
    """Check actual upstream pose values and flags before model execution."""
    if expected_pose is None:
        if "camera_poses" in view or "is_metric_scale" in view:
            raise ValueError("preprocessing introduced an absent pose prior")
        return None, None
    import numpy as np

    if "camera_poses" not in view or "is_metric_scale" not in view:
        raise ValueError("preprocessing omitted a supplied pose prior or metric flag")
    if tuple(getattr(view["camera_poses"], "shape", ())) != (1, 4, 4):
        raise ValueError("preprocessed camera_poses must have shape 1x4x4")
    actual = validate_world_from_camera(_matrix_without_batch(view["camera_poses"], 4,
                                                              "camera_poses"))
    expected = np.asarray(expected_pose, dtype=np.float32)
    if any(actual[i][j] != float(expected[i][j]) for i in range(4) for j in range(4)):
        raise ValueError("preprocessing changed a supplied camera pose")
    flag = view["is_metric_scale"]
    if tuple(getattr(flag, "shape", ())) != (1,) or str(getattr(flag, "dtype", "")) not in {
        "torch.bool", "bool",
    }:
        raise ValueError("preprocessed is_metric_scale must be a boolean tensor of shape (1,)")
    flag = _cpu_array(flag)
    actual_metric = bool(flag[0])
    if actual_metric is not expected_metric:
        raise ValueError("preprocessing changed pose_scale_is_metric")
    return actual, actual_metric


class MapAnythingAdapter:
    """Run the Apache-licensed MapAnything checkpoint and normalize its outputs."""

    def __init__(
        self,
        checkpoint: str = MAPANYTHING_CHECKPOINT,
        device: str = "cuda",
        resolution: int = 518,
        patch_size: int = 14,
        memory_efficient: bool = True,
        minibatch_size: int = 1,
        *,
        revision: str | None = None,
        local_files_only: bool = False,
        cache_dir: Path | None = None,
    ) -> None:
        if revision is None and checkpoint == MAPANYTHING_CHECKPOINT:
            revision = MAPANYTHING_CHECKPOINT_REVISION
        if not isinstance(revision, str) or not fullmatch(r"[0-9a-fA-F]{40}", revision):
            raise ValueError("checkpoint revision must be an immutable 40-character commit SHA")
        self.resolution = _positive_integer(resolution, "resolution")
        self.patch_size = _positive_integer(patch_size, "patch_size")
        self.minibatch_size = _positive_integer(minibatch_size, "minibatch_size")
        if not isinstance(memory_efficient, bool) or not isinstance(local_files_only, bool):
            raise ValueError("memory_efficient and local_files_only must be boolean")
        if not isinstance(device, str) or not device.strip():
            raise ValueError("device must be specified")
        try:
            import torch
            from mapanything.models import MapAnything
        except ImportError as exc:
            raise RuntimeError(
                "MapAnything is not installed in this environment. "
                "Install it in a dedicated environment using its official instructions."
            ) from exc

        self._torch = torch
        self.checkpoint = checkpoint
        self.revision = revision.lower()
        self.local_files_only = local_files_only
        self.cache_dir = str(Path(cache_dir).resolve()) if cache_dir is not None else None
        self.device = device
        self.memory_efficient = memory_efficient
        cache_options = {"cache_dir": self.cache_dir} if self.cache_dir is not None else {}
        self.model = MapAnything.from_pretrained(
            checkpoint, revision=self.revision, local_files_only=local_files_only,
            strict=True, **cache_options,
        ).to(device).eval()
        confidence_config = self.model.pred_head_config.get("dpt_adaptor", {})
        if (confidence_config.get("confidence_type") != "exp"
                or confidence_config.get("confidence_vmin") != 1
                or confidence_config.get("confidence_vmax") != float("inf")):
            raise ValueError("adapter requires learned confidence parameterization 1 + exp(logit)")

    @staticmethod
    def _intrinsics(
        prediction: Mapping[str, Any], width: int, height: int
    ) -> CameraIntrinsics:
        matrix = prediction.get("intrinsics")
        if matrix is None:
            raise RuntimeError("MapAnything output is missing intrinsics")
        matrix = _matrix_without_batch(matrix, 3, "intrinsics")
        if any(abs(matrix[i][j] - expected) > 1e-6 for i, j, expected in (
            (0, 1, 0.0), (1, 0, 0.0), (2, 0, 0.0), (2, 1, 0.0), (2, 2, 1.0),
        )):
            raise ValueError("intrinsics must be a zero-skew pinhole calibration matrix")
        return CameraIntrinsics(
            fx=matrix[0][0],
            fy=matrix[1][1],
            cx=matrix[0][2],
            cy=matrix[1][2],
            width=width,
            height=height,
        )

    def predict(
        self,
        image_paths: Sequence[Path],
        *,
        config: Mapping[str, Any] | None = None,
        camera_intrinsics: Sequence[CameraIntrinsics] | None = None,
        camera_poses: Sequence[Sequence[Sequence[float]] | None] | None = None,
        pose_scale_is_metric: bool | None = None,
    ) -> ReconstructionBatch:
        if not image_paths:
            raise ValueError("at least one image path is required")
        paths = tuple(Path(path).resolve(strict=True) for path in image_paths)
        if len(set(paths)) != len(paths):
            raise ValueError("image paths must be unique")
        if any(not path.is_file() for path in paths):
            raise ValueError("image paths must name regular files")
        poses = _validated_pose_priors(camera_poses, pose_scale_is_metric, len(paths))
        cameras = None
        if camera_intrinsics is not None:
            try:
                cameras = tuple(camera_intrinsics)
            except TypeError as exc:
                raise ValueError(
                    "camera_intrinsics must be a sequence of CameraIntrinsics"
                ) from exc
            if len(cameras) != len(paths):
                raise ValueError("camera_intrinsics count must match image paths")
            if any(not isinstance(camera, CameraIntrinsics) for camera in cameras):
                raise ValueError("camera_intrinsics must contain CameraIntrinsics objects")
            if any(camera.model != "PINHOLE" or any(camera.distortion) for camera in cameras):
                raise ValueError("input calibration must describe undistorted PINHOLE images")
        try:
            from mapanything.utils.image import load_images
        except ImportError as exc:
            raise RuntimeError(
                "MapAnything image utilities are unavailable; check the isolated install."
            ) from exc

        options = dict(config or {})
        unknown = set(options) - {
            "resolution", "norm_type", "resize_mode", "size", "mask_edges", "record_pixel_mapping",
        }
        if unknown:
            raise ValueError(f"unknown MapAnything configuration keys: {sorted(unknown)}")
        record_pixel_mapping = options.get("record_pixel_mapping", False)
        if not isinstance(record_pixel_mapping, bool):
            raise ValueError("record_pixel_mapping must be boolean")
        resolution = _positive_integer(options.get("resolution", self.resolution), "resolution")
        norm_type = str(options.get("norm_type", "dinov2"))
        if norm_type != self.model.encoder.data_norm_type:
            raise ValueError("norm_type must match the model encoder normalization")
        resize_mode = options.get("resize_mode", "fixed_mapping")
        if not isinstance(resize_mode, str):
            raise ValueError("resize_mode must be a string")
        size = options.get("size")
        if resize_mode == "fixed_mapping":
            if resolution != 518 or self.patch_size != 14:
                raise ValueError(
                    "the pinned model fixed_mapping requires resolution=518, patch_size=14"
                )
            if size is not None:
                raise ValueError("size is only used for an explicit resize_mode")
        elif resize_mode in {"square", "longest_side"}:
            size = _positive_integer(size, "size")
            if size % self.patch_size:
                raise ValueError("size must be a multiple of patch_size")
        elif resize_mode == "fixed_size":
            if not isinstance(size, (tuple, list)) or len(size) != 2:
                raise ValueError("fixed_size requires size=(width, height)")
            size = tuple(_positive_integer(dim, "size dimension") for dim in size)
            if any(dim % self.patch_size for dim in size):
                raise ValueError("size dimensions must be multiples of patch_size")
        else:
            raise ValueError("unsupported resize_mode")
        mask_edges = options.get("mask_edges", True)
        if not isinstance(mask_edges, bool):
            raise ValueError("mask_edges must be boolean")
        input_hashes = tuple(_file_sha256(path) for path in paths)
        preprocessing = {
            "resolution_set": resolution, "norm_type": norm_type,
            "patch_size": self.patch_size, "resize_mode": resize_mode, "size": size,
        }
        if cameras is None and poses is None:
            views = load_images(folder_or_list=[str(path) for path in paths], **preprocessing)
        else:
            from mapanything.utils.image import preprocess_inputs

            inputs = _calibrated_inputs(paths, cameras)
            try:
                if poses is not None:
                    _attach_pose_inputs(inputs, poses, pose_scale_is_metric)
                views = preprocess_inputs(inputs, **preprocessing)
            finally:
                for view in inputs:
                    view["img"].close()
        # The pinned loader preserves list order but silently skips unreadable
        # images. Reject that before inference so no prediction gets a wrong ID.
        if len(views) != len(paths):
            raise RuntimeError("MapAnything image preprocessing skipped an input view")
        input_shapes = []
        processed_intrinsics = []
        processed_poses = []
        processed_metric_flags = []
        for index, view in enumerate(views):
            if view.get("idx") != index or view.get("instance") != str(index):
                raise RuntimeError("MapAnything image preprocessing changed input ordering")
            shape = tuple(getattr(view.get("img"), "shape", ()))
            if len(shape) != 4 or shape[:2] != (1, 3) or min(shape[2:]) <= 0:
                raise ValueError("preprocessed image must have shape 1x3xHxW")
            input_shapes.append(shape[2:])
            if cameras is not None:
                camera = self._intrinsics(view, width=shape[3], height=shape[2])
                processed_intrinsics.append(_intrinsics_matrix(camera))
            if poses is not None:
                pose, metric = _processed_pose_prior(view, poses[index], pose_scale_is_metric)
                processed_poses.append(pose)
                processed_metric_flags.append(metric)
        mapping_metadata = {}
        if record_pixel_mapping:
            from printforge.foundation_models.pixel_mapping import (
                record_mapanything_pixel_mappings,
            )

            mappings = record_mapanything_pixel_mappings(
                paths, views, input_sha256=input_hashes, preprocessing=preprocessing,
                preprocessing_function=(
                    "load_images" if cameras is None and poses is None else "preprocess_inputs"
                ),
                camera_intrinsics=cameras,
            )
            if tuple(_file_sha256(path) for path in paths) != input_hashes:
                raise ValueError("image bytes changed during pixel mapping preprocessing")
            mapping_metadata = {
                "pixel_grid": "mapanything-preprocessed", "pixel_mappings": mappings,
            }
        use_amp = self.device.split(":", 1)[0] == "cuda"

        pose_metadata = {} if poses is None else {"pose_conditioning": {
            "input_camera_poses": poses,
            "processed_camera_poses": tuple(processed_poses),
            "pose_scale_is_metric": pose_scale_is_metric,
            "processed_is_metric_scale": tuple(processed_metric_flags),
            "supplied_view_indices": tuple(i for i, pose in enumerate(poses) if pose is not None),
            "camera_convention": "OpenCV cam2world",
            "output_poses_are_predictions": True,
        }}
        modalities = ("rgb",) if cameras is None else ("rgb", "intrinsics")
        if poses is not None:
            modalities += ("camera_poses",)

        with self._torch.no_grad():
            predictions = self.model.infer(
                views,
                memory_efficient_inference=self.memory_efficient,
                minibatch_size=self.minibatch_size,
                use_amp=use_amp,
                amp_dtype="bf16" if use_amp else "fp32",
                apply_mask=True,
                mask_edges=mask_edges,
                apply_confidence_mask=False,
                use_multiview_confidence=False,
            )

        if len(predictions) != len(paths):
            raise RuntimeError(
                "MapAnything returned a different number of predictions than input views"
            )

        normalized: list[ViewPrediction] = []
        for image_path, prediction, input_shape in zip(
            paths, predictions, input_shapes, strict=True
        ):
            pointmap = prediction.get("pts3d")
            if pointmap is None:
                raise RuntimeError(
                    "MapAnything output is missing pts3d in the world coordinate frame"
                )
            pointmap = _pointmap_without_batch(_cpu_array(pointmap))
            height, width = int(pointmap.shape[0]), int(pointmap.shape[1])
            if (height, width) != input_shape:
                raise ValueError("prediction dimensions do not match the preprocessed image")

            depth = prediction.get("depth_z")
            if depth is None:
                raise RuntimeError("MapAnything output is missing camera-Z depth_z")
            depth = _scalar_map_without_batch(_cpu_array(depth), (height, width))

            confidence = prediction.get("conf")
            if confidence is None:
                raise RuntimeError("MapAnything output is missing learned confidence conf")
            confidence = _bounded_confidence(
                _scalar_map_without_batch(_cpu_array(confidence), (height, width))
            )

            mask = prediction.get("mask")
            if mask is None:
                raise RuntimeError("MapAnything output is missing validity mask")
            mask = _scalar_map_without_batch(_cpu_array(mask), (height, width))
            pose = prediction.get("camera_poses")
            if pose is None:
                raise RuntimeError("MapAnything output is missing camera_poses")
            pose = _matrix_without_batch(pose, 4, "camera_poses")

            normalized.append(
                ViewPrediction(
                    image_id=str(image_path),
                    width=width,
                    height=height,
                    depth=depth,
                    confidence=confidence,
                    pointmap=pointmap,
                    valid_mask=mask,
                    intrinsics=self._intrinsics(prediction, width, height),
                    world_from_camera=pose,
                    depth_frame=CoordinateFrame.CAMERA,
                    pointmap_frame=CoordinateFrame.WORLD,
                    depth_convention=DepthConvention.CAMERA_Z,
                )
            )

        if record_pixel_mapping and tuple(_file_sha256(path) for path in paths) != input_hashes:
            raise ValueError("image bytes changed during mapped model inference")
        return ReconstructionBatch(
            backend="mapanything",
            coordinate_frame=CoordinateFrame.WORLD,
            length_unit=LengthUnit.METER,
            views=tuple(normalized),
            metadata={
                "checkpoint": self.checkpoint,
                "checkpoint_revision": self.revision,
                "adapter_source_contract_revision": MAPANYTHING_SOURCE_REVISION,
                "local_files_only": self.local_files_only,
                "checkpoint_cache_dir": self.cache_dir,
                "checkpoint_loading_strict": True,
                "metric_scale_source": "MapAnything predicted metric geometry",
                "metric_scale_verified": False,
                "camera_convention": "OpenCV cam2world",
                "resolution": resolution,
                "resize_mode": resize_mode,
                "size": size,
                "norm_type": norm_type,
                "processed_shapes_hw": tuple(input_shapes),
                "input_sha256": input_hashes,
                "input_order": tuple(str(path) for path in paths),
                "input_modalities": modalities,
                "preprocessing_function": (
                    "load_images" if cameras is None and poses is None else "preprocess_inputs"
                ),
                "input_intrinsics": (
                    () if cameras is None else tuple(_intrinsics_matrix(k) for k in cameras)
                ),
                "input_calibration_shapes_hw": (
                    () if cameras is None else tuple((k.height, k.width) for k in cameras)
                ),
                "processed_input_intrinsics": tuple(processed_intrinsics),
                "predicted_vs_input_intrinsics": tuple({
                    "fx_ratio": view.intrinsics.fx / given[0][0],
                    "fy_ratio": view.intrinsics.fy / given[1][1],
                    "cx_delta_px": view.intrinsics.cx - given[0][2],
                    "cy_delta_px": view.intrinsics.cy - given[1][2],
                } for view, given in zip(normalized, processed_intrinsics)),
                "input_intrinsics_are_conditioning_priors": cameras is not None,
                "confidence_mapping": "1 - 1 / raw_confidence; raw = 1 + exp(logit)",
                "confidence_is_calibrated_probability": False,
                "inference_use_amp": use_amp,
                "mask_edges": mask_edges,
                "memory_efficient_inference": self.memory_efficient,
                "minibatch_size": self.minibatch_size,
                **pose_metadata,
                **mapping_metadata,
            },
        )
