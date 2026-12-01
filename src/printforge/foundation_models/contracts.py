"""Shared, dependency-light contract for multi-view reconstruction backends."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from math import isfinite
from numbers import Integral
from pathlib import Path
from typing import Any, Protocol


class CoordinateFrame(str, Enum):
    """Coordinate frame used by predicted geometry."""

    WORLD = "world"
    CAMERA = "camera"


class DepthConvention(str, Enum):
    """Meaning of a depth map's scalar values."""

    CAMERA_Z = "camera_z"
    ALONG_RAY = "along_ray"


class LengthUnit(str, Enum):
    """Explicit length unit; UNKNOWN must not be silently treated as meters."""

    METER = "meter"
    MILLIMETER = "millimeter"
    UNKNOWN = "unknown"


def _positive_dimension(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _finite_number(value: Any, name: str) -> float:
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if isinstance(value, bool) or not isfinite(normalized):
        raise ValueError(f"{name} must be finite")
    return normalized


def validate_world_from_camera(
    matrix: Sequence[Sequence[float]],
) -> tuple[tuple[float, ...], ...]:
    """Return an immutable, finite, rigid camera-to-world transform.

    A valid homogeneous pose has last row ``[0, 0, 0, 1]`` and a proper
    rotation: ``R.T @ R = I`` and ``det(R) = +1``. The absolute tolerance is
    1e-6, allowing ordinary float32 camera predictions. Scale, reflection,
    and shear are rejected because transposing them is not a rigid inverse.
    The caller remains responsible for supplying camera-to-world rather
    than world-to-camera values; matrix algebra alone cannot identify that.
    """
    try:
        shape_is_valid = len(matrix) == 4 and all(len(row) == 4 for row in matrix)
    except TypeError as exc:
        raise ValueError("world_from_camera must be a 4x4 homogeneous matrix") from exc
    if not shape_is_valid:
        raise ValueError("world_from_camera must be a 4x4 homogeneous matrix")
    normalized = tuple(
        tuple(_finite_number(value, "world_from_camera entries") for value in row)
        for row in matrix
    )
    tolerance = 1e-6
    if any(abs(normalized[3][i] - expected) > tolerance
           for i, expected in enumerate((0.0, 0.0, 0.0, 1.0))):
        raise ValueError("world_from_camera must have homogeneous last row [0,0,0,1]")
    if any(
        abs(sum(normalized[k][i] * normalized[k][j] for k in range(3)) - (i == j))
        > tolerance
        for i in range(3)
        for j in range(3)
    ):
        raise ValueError("world_from_camera rotation must be orthonormal (no scale or shear)")
    a, b, c = normalized[:3]
    determinant = (
        a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
    )
    if abs(determinant - 1.0) > tolerance:
        raise ValueError("world_from_camera rotation must have determinant +1 (no reflection)")
    return normalized


def _shape(value: Any) -> tuple[int, ...]:
    """Read a tensor/array shape or infer it from nested Python sequences."""
    if hasattr(value, "shape"):
        return tuple(int(dim) for dim in value.shape)
    if not isinstance(value, (list, tuple)):
        return ()
    if not value:
        return (0,)
    child_shape = _shape(value[0])
    if any(_shape(child) != child_shape for child in value):
        raise ValueError("ragged arrays are not valid geometry tensors")
    return (len(value), *child_shape)


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera intrinsics and optional distortion coefficients."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    model: str = "PINHOLE"
    distortion: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        for name in ("fx", "fy", "cx", "cy"):
            value = _finite_number(getattr(self, name), f"camera {name}")
            if name in ("fx", "fy") and value <= 0:
                raise ValueError("camera focal lengths must be positive")
            object.__setattr__(self, name, value)
        for name in ("width", "height"):
            object.__setattr__(self, name, _positive_dimension(getattr(self, name), name))
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("camera model must be specified")
        object.__setattr__(self, "distortion", tuple(
            _finite_number(value, "distortion coefficients") for value in self.distortion
        ))


@dataclass(frozen=True)
class ViewPrediction:
    """Per-view dense predictions with explicit depth and point-map frames."""

    image_id: str
    width: int
    height: int
    depth: Any
    confidence: Any | None = None
    pointmap: Any | None = None
    valid_mask: Any | None = None
    intrinsics: CameraIntrinsics | None = None
    world_from_camera: tuple[tuple[float, ...], ...] | None = None
    depth_frame: CoordinateFrame = CoordinateFrame.CAMERA
    pointmap_frame: CoordinateFrame = CoordinateFrame.WORLD
    depth_convention: DepthConvention = DepthConvention.CAMERA_Z

    def __post_init__(self) -> None:
        if not isinstance(self.image_id, str) or not self.image_id.strip():
            raise ValueError("image_id must be non-empty")
        for name in ("width", "height"):
            object.__setattr__(self, name, _positive_dimension(getattr(self, name), name))
        object.__setattr__(self, "depth_frame", CoordinateFrame(self.depth_frame))
        object.__setattr__(self, "pointmap_frame", CoordinateFrame(self.pointmap_frame))
        object.__setattr__(self, "depth_convention", DepthConvention(self.depth_convention))
        expected_2d = (self.height, self.width)
        if _shape(self.depth) != expected_2d:
            raise ValueError(f"depth must have shape {expected_2d}")
        if self.confidence is not None and _shape(self.confidence) != expected_2d:
            raise ValueError(f"confidence must have shape {expected_2d}")
        if self.valid_mask is not None and _shape(self.valid_mask) != expected_2d:
            raise ValueError(f"valid_mask must have shape {expected_2d}")
        if self.pointmap is not None and _shape(self.pointmap) != (*expected_2d, 3):
            raise ValueError(f"pointmap must have shape {(*expected_2d, 3)}")
        if self.intrinsics is not None:
            if (self.intrinsics.width, self.intrinsics.height) != (self.width, self.height):
                raise ValueError("intrinsics dimensions must match the prediction dimensions")
        if self.world_from_camera is not None:
            object.__setattr__(
                self, "world_from_camera", validate_world_from_camera(self.world_from_camera)
            )


@dataclass(frozen=True)
class ReconstructionBatch:
    """Model output normalized for fusion, evaluation, and downstream adapters."""

    backend: str
    coordinate_frame: CoordinateFrame
    length_unit: LengthUnit
    views: tuple[ViewPrediction, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.backend, str) or not self.backend.strip():
            raise ValueError("backend name must be non-empty")
        object.__setattr__(self, "coordinate_frame", CoordinateFrame(self.coordinate_frame))
        object.__setattr__(self, "length_unit", LengthUnit(self.length_unit))
        if not self.views:
            raise ValueError("at least one view prediction is required")
        if any(not isinstance(view, ViewPrediction) for view in self.views):
            raise ValueError("views must contain ViewPrediction objects")
        object.__setattr__(self, "views", tuple(self.views))
        image_ids = [view.image_id for view in self.views]
        if len(image_ids) != len(set(image_ids)):
            raise ValueError("image_id values must be unique within a batch")
        if not isinstance(self.metadata, Mapping):
            raise ValueError("metadata must be a mapping")
        scale_verified = self.metadata.get("metric_scale_verified", False)
        if not isinstance(scale_verified, bool):
            raise ValueError("metric_scale_verified must be a boolean")
        if self.length_unit is LengthUnit.UNKNOWN and scale_verified:
            raise ValueError("unknown units cannot be marked as metric-scale verified")


class ReconstructionAdapter(Protocol):
    """Protocol implemented by every interchangeable feed-forward model adapter."""

    def predict(
        self,
        image_paths: Sequence[Path],
        *,
        config: Mapping[str, Any],
    ) -> ReconstructionBatch:
        """Predict per-view geometry and return the common reconstruction contract."""
        ...
