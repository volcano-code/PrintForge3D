"""Auditable nearest sampling from original images to a model's pixel grid.

The persisted record contains two integer axes, not a dense H x W JSON array.
Validation and mask sampling do not import Torch or MapAnything. Only recording
a new MapAnything trace needs its optional runtime. A record checksum establishes
integrity and input binding; it is not a signature or independent attestation of
the producer's preprocessing claims.
"""
from __future__ import annotations

import inspect
import json
from collections.abc import Mapping, Sequence
from hashlib import sha256
from io import BytesIO
from math import isfinite
from numbers import Integral, Real
from pathlib import Path
from re import fullmatch
from struct import Struct
from typing import Any

PIXEL_MAPPING_SCHEMA = "printforge-pixel-mapping-v1"
MAPANYTHING_PREPROCESSING_REVISION = "3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9"
# SHA-256 of the unmodified source files at the revision above. In particular,
# the RGB and known-K paths round odd crop margins differently in this source.
MAPANYTHING_PREPROCESSING_SOURCE_SHA256 = {
    "mapanything/utils/image.py":
        "594f60e7fb868b85736a3c71b16e2b2cdc0503285ccd109a35ab5ac4ad898724",
    "mapanything/utils/cropping.py":
        "7a605054a478d7d7ddf56fa0f03344ada835309e6cb618a0abdb958e80ce12a2",
    "mapanything/utils/geometry.py":
        "11550bd2ee6e78b6e4b05508ff188cd0af8c8f49efc825c2c119ac3a9fd826a1",
}
_RECORD_FIELDS = {
    "schema_version", "source_index", "source_sha256", "source_size_wh", "source_mode",
    "source_exif_orientation", "decoded_mode", "output_size_wh", "sampling",
    "source_x", "source_y", "raw_pixel_ids_sha256", "preprocessing", "verification",
    "mapping_sha256",
}


def _integer(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"pixel mapping {name} must be an integer >= {minimum}")
    return int(value)


def _size(value: Any, name: str) -> tuple[int, int]:
    if (not isinstance(value, (tuple, list)) or len(value) != 2):
        raise ValueError(f"pixel mapping {name} must be (width, height)")
    return tuple(_integer(v, name, minimum=1) for v in value)


def _digest(value: Any, name: str) -> str:
    if not isinstance(value, str) or fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"pixel mapping {name} must be a lowercase SHA-256")
    return value


def _json_bytes(value: Any) -> bytes:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=True, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("pixel mapping must contain finite JSON data") from exc


def _raw_ids_digest(xs: Sequence[int], ys: Sequence[int], source_width: int) -> str:
    """Hash dense row-major little-endian int64 IDs with only one row in memory."""
    digest = sha256()
    row = Struct("<" + "q" * len(xs))
    for y in ys:
        digest.update(row.pack(*(y * source_width + x for x in xs)))
    return digest.hexdigest()


def _intrinsics(value: Any, name: str) -> None:
    if (not isinstance(value, list) or len(value) != 3
            or any(not isinstance(row, list) or len(row) != 3 for row in value)):
        raise ValueError(f"pixel mapping {name} must be a 3x3 pinhole matrix")
    try:
        finite = all(not isinstance(v, bool) and isinstance(v, Real) and isfinite(v)
                     for row in value for v in row)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"pixel mapping {name} must be finite")
    if (value[0][0] <= 0 or value[1][1] <= 0 or value[2] != [0, 0, 1]
            or value[0][1] != 0 or value[1][0] != 0):
        raise ValueError(f"pixel mapping {name} must be a zero-skew pinhole matrix")


def _audit(record: dict) -> None:
    preprocessing, verification = record["preprocessing"], record["verification"]
    fields = {"source_revision", "source_files_sha256", "function", "options",
              "input_intrinsics", "processed_intrinsics"}
    if not isinstance(preprocessing, dict) or set(preprocessing) != fields:
        raise ValueError("pixel mapping preprocessing audit has missing or unknown fields")
    if (preprocessing["source_revision"] != MAPANYTHING_PREPROCESSING_REVISION
            or preprocessing["source_files_sha256"] != MAPANYTHING_PREPROCESSING_SOURCE_SHA256):
        raise ValueError("pixel mapping preprocessing source is not the pinned implementation")
    if preprocessing["function"] not in ("load_images", "preprocess_inputs"):
        raise ValueError("pixel mapping preprocessing function is unsupported")
    options = preprocessing["options"]
    if not isinstance(options, dict) or set(options) != {
        "resolution_set", "norm_type", "patch_size", "resize_mode", "size",
    }:
        raise ValueError("pixel mapping preprocessing options are incomplete")
    resolution = _integer(options["resolution_set"], "resolution_set", minimum=1)
    patch = _integer(options["patch_size"], "patch_size", minimum=1)
    if not isinstance(options["norm_type"], str) or not options["norm_type"]:
        raise ValueError("pixel mapping norm_type must be specified")
    mode, size = options["resize_mode"], options["size"]
    width, height = record["output_size_wh"]
    if width % patch or height % patch:
        raise ValueError("pixel mapping output dimensions must be multiples of patch_size")
    if mode == "fixed_mapping":
        if resolution != 518 or patch != 14 or size is not None:
            raise ValueError("pixel mapping fixed_mapping requires resolution=518, patch_size=14")
    elif mode in ("square", "longest_side"):
        size = _integer(size, "size", minimum=1)
        if size % patch or max(width, height) != size:
            raise ValueError("pixel mapping output dimensions do not match resize size")
        if mode == "square" and width != height:
            raise ValueError("pixel mapping square output must be square")
    elif mode == "fixed_size":
        if _size(size, "size") != (width, height):
            raise ValueError("pixel mapping fixed_size differs from output dimensions")
    else:
        raise ValueError("pixel mapping resize_mode is unsupported")
    given, processed = preprocessing["input_intrinsics"], preprocessing["processed_intrinsics"]
    if (given is None) != (processed is None):
        raise ValueError("pixel mapping must retain both input and processed intrinsics")
    if given is not None:
        if preprocessing["function"] != "preprocess_inputs":
            raise ValueError("pixel mapping calibrated path must use preprocess_inputs")
        _intrinsics(given, "input_intrinsics")
        _intrinsics(processed, "processed_intrinsics")
    if not isinstance(verification, dict) or set(verification) != {
        "method", "normalized_rgb_sha256", "normalized_rgb_dtype",
        "processed_intrinsics_verified", "runtime_versions",
    }:
        raise ValueError("pixel mapping verification audit has missing or unknown fields")
    if verification["method"] != "upstream-nearest-id-trace+exact-normalized-rgb":
        raise ValueError("pixel mapping requires an actual upstream trace and RGB comparison")
    _digest(verification["normalized_rgb_sha256"], "normalized_rgb_sha256")
    if verification["normalized_rgb_dtype"] != "float32-le-nchw":
        raise ValueError("pixel mapping normalized RGB dtype is unsupported")
    if verification["processed_intrinsics_verified"] is not (given is not None):
        raise ValueError("pixel mapping intrinsics verification disagrees with the supplied prior")
    versions = verification["runtime_versions"]
    if not isinstance(versions, dict) or set(versions) != {"numpy", "Pillow", "opencv", "torch"}:
        raise ValueError("pixel mapping runtime_versions are incomplete")
    if any(not isinstance(v, str) or not v for v in versions.values()):
        raise ValueError("pixel mapping runtime versions must be nonempty strings")


def validate_pixel_mapping(
    mapping: Mapping[str, Any], *, source_index: int, source_sha256: str,
    source_size_wh: tuple[int, int], output_size_wh: tuple[int, int],
) -> dict:
    """Validate record integrity and bind it to one ordered, byte-identified input.

    This consumer check does not rerun the producer's model preprocessing. It
    verifies dimensions, axes, both checksums and the complete audit structure.
    In particular, equal image dimensions alone never imply an identity map.
    """
    if not isinstance(mapping, Mapping) or set(mapping) != _RECORD_FIELDS:
        raise ValueError("pixel mapping record has missing or unknown fields")
    record = json.loads(_json_bytes(dict(mapping)))
    if record["schema_version"] != PIXEL_MAPPING_SCHEMA:
        raise ValueError("pixel mapping schema_version is unsupported")
    if (_integer(record["source_index"], "source_index")
            != _integer(source_index, "expected source_index")):
        raise ValueError("pixel mapping source_index differs from input order")
    if (_digest(record["source_sha256"], "source_sha256")
            != _digest(source_sha256, "expected source_sha256")):
        raise ValueError("pixel mapping source_sha256 differs from the original image")
    source = _size(record["source_size_wh"], "source_size_wh")
    output = _size(record["output_size_wh"], "output_size_wh")
    if source != _size(source_size_wh, "expected source_size_wh"):
        raise ValueError("pixel mapping source dimensions differ from the original image")
    if output != _size(output_size_wh, "expected output_size_wh"):
        raise ValueError("pixel mapping output dimensions differ from the prediction")
    if source[0] * source[1] > 2**53:
        raise ValueError("pixel mapping source IDs exceed exact float64 integer precision")
    if (type(record["source_exif_orientation"]) is not int
            or record["source_exif_orientation"] != 1):
        raise ValueError("pixel mapping requires identity source EXIF orientation")
    if not isinstance(record["source_mode"], str) or not record["source_mode"]:
        raise ValueError("pixel mapping original source mode must be recorded")
    if record["decoded_mode"] != "RGB" or record["sampling"] != "opencv-inter-nearest":
        raise ValueError("pixel mapping decode or sampling convention is unsupported")
    axes = []
    for name, length, bound in (("source_x", output[0], source[0]),
                                ("source_y", output[1], source[1])):
        values = record[name]
        if not isinstance(values, list) or len(values) != length:
            raise ValueError(f"pixel mapping {name} must match the output dimension")
        values = [_integer(v, name) for v in values]
        if any(v >= bound for v in values):
            raise ValueError(f"pixel mapping {name} index is outside the original image")
        if any(a > b for a, b in zip(values, values[1:])):
            raise ValueError(f"pixel mapping {name} must be nondecreasing without EXIF transforms")
        axes.append(values)
    if (_digest(record["raw_pixel_ids_sha256"], "raw_pixel_ids_sha256")
            != _raw_ids_digest(*axes, source[0])):
        raise ValueError("pixel mapping raw pixel ID checksum mismatch")
    _audit(record)
    checksum = _digest(record["mapping_sha256"], "mapping_sha256")
    payload = {key: value for key, value in record.items() if key != "mapping_sha256"}
    if checksum != sha256(_json_bytes(payload)).hexdigest():
        raise ValueError("pixel mapping record checksum mismatch")
    return record


def pixel_mapping_from_trace(
    sampled_ids: Any, *, source_index: int, source_sha256: str,
    source_size_wh: tuple[int, int], source_mode: str,
    preprocessing: Mapping[str, Any], verification: Mapping[str, Any],
) -> dict:
    """Compress an exact nearest-ID trace and seal its explicit producer audit.

    The caller supplies the preprocessing/verification evidence. This builder
    does not itself execute or attest to those operations; the adapter uses
    :func:`record_mapanything_pixel_mappings` to gather them from real inputs.
    Upsampling repeats IDs legitimately, so injectivity is not required.
    """
    import numpy as np

    width, height = _size(source_size_wh, "source_size_wh")
    if width * height > 2**53:
        raise ValueError("pixel mapping source IDs exceed exact float64 integer precision")
    values = np.asarray(sampled_ids)
    if (values.ndim != 2 or min(values.shape) <= 0 or values.dtype.kind not in "iuf"
            or (values.dtype.kind == "f" and values.dtype.itemsize < 8)
            or not np.isfinite(values).all() or np.any(values < 0)
            or np.any(values >= width * height) or not np.equal(values, np.floor(values)).all()):
        raise ValueError("pixel mapping trace must contain exact, finite, in-bounds integer IDs")
    ids = values.astype(np.int64)
    xs, ys = ids[0] % width, ids[:, 0] // width
    if not np.array_equal(ids, ys[:, None] * width + xs[None, :]):
        raise ValueError("pixel mapping trace is not separable into x/y sampling axes")
    source_index = _integer(source_index, "source_index")
    record = {
        "schema_version": PIXEL_MAPPING_SCHEMA,
        "source_index": source_index,
        "source_sha256": source_sha256,
        "source_size_wh": [width, height],
        "source_mode": source_mode,
        "source_exif_orientation": 1,
        "decoded_mode": "RGB",
        "output_size_wh": [int(ids.shape[1]), int(ids.shape[0])],
        "sampling": "opencv-inter-nearest",
        "source_x": xs.tolist(),
        "source_y": ys.tolist(),
        "raw_pixel_ids_sha256": sha256(ids.astype("<i8").tobytes()).hexdigest(),
        "preprocessing": dict(preprocessing),
        "verification": dict(verification),
    }
    record["mapping_sha256"] = sha256(_json_bytes(record)).hexdigest()
    return validate_pixel_mapping(
        record, source_index=source_index, source_sha256=source_sha256,
        source_size_wh=(width, height), output_size_wh=tuple(record["output_size_wh"]),
    )


def apply_pixel_mapping(
    mask: Any, mapping: Mapping[str, Any], *, source_index: int, source_sha256: str,
    source_size_wh: tuple[int, int], output_size_wh: tuple[int, int],
) -> Any:
    """Return a boolean mask sampled on the verified model grid, without resizing.

    Accept a 2D bool/0-1/0-255 integer source mask. Nearest sampling preserves
    binary values, may repeat them on upscaling, and may crop away all foreground.
    """
    import numpy as np

    record = validate_pixel_mapping(
        mapping, source_index=source_index, source_sha256=source_sha256,
        source_size_wh=source_size_wh, output_size_wh=output_size_wh,
    )
    array = np.asarray(mask)
    if array.shape != tuple(reversed(record["source_size_wh"])):
        raise ValueError("pixel mapping mask dimensions must match the original image")
    if array.dtype.kind not in "bui":
        raise ValueError("pixel mapping mask must be boolean or binary integer data")
    if not (np.isin(array, (0, 1)).all() or np.isin(array, (0, 255)).all()):
        raise ValueError("pixel mapping mask must contain only 0/1 or 0/255")
    return (array != 0)[np.ix_(record["source_y"], record["source_x"])]


def _numpy(value: Any) -> Any:
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return value


def _verify_upstream_source(*modules: Any) -> None:
    for name, module in zip(MAPANYTHING_PREPROCESSING_SOURCE_SHA256, modules, strict=True):
        path = inspect.getsourcefile(module)
        if path is None or sha256(Path(path).read_bytes()).hexdigest() != (
            MAPANYTHING_PREPROCESSING_SOURCE_SHA256[name]
        ):
            raise ValueError(f"pixel mapping requires the pinned upstream source: {name}")


def record_mapanything_pixel_mappings(
    image_paths: Sequence[Path], processed_views: Sequence[Mapping[str, Any]], *,
    input_sha256: Sequence[str], preprocessing: Mapping[str, Any],
    preprocessing_function: str, camera_intrinsics: Sequence[Any] | None = None,
) -> tuple[dict, ...]:
    """Trace actual pinned crops and match their RGB/K to each model input.

    This explicitly requested second preprocessing pass is performed before
    inference. The target size is the actual processed tensor's size, which
    already reflects the whole input batch's average aspect ratio. No target
    grid is inferred from calibration or source dimensions alone.
    """
    import numpy as np
    from mapanything.utils import cropping, geometry
    from mapanything.utils import image as images
    from PIL import Image
    from PIL import __version__ as pillow_version

    _verify_upstream_source(images, cropping, geometry)
    if not (len(image_paths) == len(processed_views) == len(input_sha256)) or not image_paths:
        raise ValueError("pixel mapping requires every ordered source and processed view")
    cameras = tuple(camera_intrinsics) if camera_intrinsics is not None else (None,) * len(
        image_paths
    )
    if len(cameras) != len(image_paths):
        raise ValueError("pixel mapping camera count must match image paths")
    norm_type = preprocessing.get("norm_type")
    if norm_type not in images.IMAGE_NORMALIZATION_DICT:
        raise ValueError("pixel mapping normalization is unsupported by the upstream runtime")
    norm = images.IMAGE_NORMALIZATION_DICT[norm_type]
    normalize = images.tvf.Compose([
        images.tvf.ToTensor(), images.tvf.Normalize(mean=norm.mean, std=norm.std),
    ])
    records = []
    for index, (path, view, expected_hash, camera) in enumerate(zip(
        image_paths, processed_views, input_sha256, cameras, strict=True,
    )):
        if view.get("idx") != index or view.get("instance") != str(index):
            raise ValueError("pixel mapping preprocessing changed input ordering")
        if view.get("data_norm_type") != [norm_type]:
            raise ValueError("pixel mapping normalization metadata differs from model input")
        actual_image = np.asarray(_numpy(view.get("img")))
        if (actual_image.ndim != 4 or actual_image.shape[:2] != (1, 3)
                or min(actual_image.shape[2:]) <= 0 or actual_image.dtype != np.float32
                or not np.isfinite(actual_image).all()):
            raise ValueError("pixel mapping needs a finite float32 1x3xHxW model input")
        data = Path(path).read_bytes()
        if sha256(data).hexdigest() != expected_hash:
            raise ValueError("pixel mapping source SHA-256 changed during preprocessing")
        with Image.open(BytesIO(data)) as opened:
            if getattr(opened, "n_frames", 1) != 1:
                raise ValueError("pixel mapping requires a single-frame source image")
            if opened.getexif().get(274, 1) != 1:
                raise ValueError("pixel mapping requires identity EXIF orientation; "
                                 "normalize image and mask together first")
            source_size, source_mode = opened.size, opened.mode
            if camera is not None and source_size != (camera.width, camera.height):
                raise ValueError("pixel mapping calibration dimensions must match the source")
            if source_size[0] * source_size[1] > 2**53:
                raise ValueError("pixel mapping source IDs exceed exact float64 integer precision")
            with opened.convert("RGB") as rgb:
                ids = np.arange(source_size[0] * source_size[1], dtype=np.float64).reshape(
                    source_size[1], source_size[0]
                )
                matrix = None if camera is None else np.array([
                    [camera.fx, 0, camera.cx], [0, camera.fy, camera.cy], [0, 0, 1],
                ], dtype=np.float32)
                traced = cropping.crop_resize_if_necessary(
                    rgb, resolution=(actual_image.shape[3], actual_image.shape[2]),
                    intrinsics=matrix, additional_quantities=[ids],
                )
                with traced[0] as traced_rgb:
                    expected_image = np.asarray(_numpy(normalize(traced_rgb)[None]))
                if not np.array_equal(actual_image, expected_image):
                    raise ValueError("pixel mapping traced RGB differs from actual model input")
                processed_matrix = None
                if camera is not None:
                    actual_matrix = np.asarray(_numpy(view.get("intrinsics")))
                    if (actual_matrix.shape != (1, 3, 3) or actual_matrix.dtype != np.float32
                            or not np.array_equal(actual_matrix[0], traced[1])):
                        raise ValueError("pixel mapping traced intrinsics differ from model input")
                    processed_matrix = actual_matrix[0].tolist()
                elif "intrinsics" in view:
                    raise ValueError("pixel mapping preprocessing introduced absent intrinsics")
                records.append(pixel_mapping_from_trace(
                    traced[-1][0], source_index=index, source_sha256=expected_hash,
                    source_size_wh=source_size, source_mode=source_mode,
                    preprocessing={
                        "source_revision": MAPANYTHING_PREPROCESSING_REVISION,
                        "source_files_sha256": MAPANYTHING_PREPROCESSING_SOURCE_SHA256,
                        "function": preprocessing_function,
                        "options": dict(preprocessing),
                        "input_intrinsics": None if matrix is None else matrix.tolist(),
                        "processed_intrinsics": processed_matrix,
                    },
                    verification={
                        "method": "upstream-nearest-id-trace+exact-normalized-rgb",
                        "normalized_rgb_sha256": sha256(
                            actual_image.astype("<f4", copy=False).tobytes()
                        ).hexdigest(),
                        "normalized_rgb_dtype": "float32-le-nchw",
                        "processed_intrinsics_verified": camera is not None,
                        "runtime_versions": {
                            "numpy": np.__version__, "Pillow": pillow_version,
                            "opencv": cropping.cv2.__version__,
                            "torch": str(images.torch.__version__),
                        },
                    },
                ))
    return tuple(records)
