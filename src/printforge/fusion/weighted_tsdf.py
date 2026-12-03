"""Dependency-free, voxel-centred weighted TSDF reference.

Distances, grid spacing and origin must use the same physical unit. The scalar
accumulator also supports grid-free arithmetic tests; spatial operations require
an explicit grid. This is a CPU numerical reference, not a production kernel.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from math import floor, isfinite, ulp
from numbers import Integral

VoxelIndex = tuple[int, int, int]
Point3 = tuple[float, float, float]


def voxel_index(value: Sequence[int]) -> VoxelIndex:
    """Validate indices without silently truncating floats or accepting booleans."""
    if len(value) != 3 or any(
        not isinstance(index, Integral) or isinstance(index, bool) for index in value
    ):
        raise ValueError("voxel coordinate must contain exactly three integers")
    return tuple(int(index) for index in value)


@dataclass(frozen=True)
class VoxelGrid:
    """World-space lattice; index i is sampled at origin + (i + 0.5) * size."""

    voxel_size: float
    origin: Point3 = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        size = float(self.voxel_size)
        if not isfinite(size) or size <= 0:
            raise ValueError("voxel_size must be finite and positive")
        if len(self.origin) != 3:
            raise ValueError("grid origin must contain three coordinates")
        origin = tuple(float(value) for value in self.origin)
        if any(not isfinite(value) for value in origin):
            raise ValueError("grid origin must be finite")
        object.__setattr__(self, "voxel_size", size)
        object.__setattr__(self, "origin", origin)

    def center(self, index: VoxelIndex) -> Point3:
        index = voxel_index(index)
        point = tuple(self.origin[i] + (index[i] + 0.5) * self.voxel_size for i in range(3))
        if any(not isfinite(value) for value in point):
            raise ValueError("voxel center is outside finite coordinate range")
        if any(ulp(value) > self.voxel_size / 2 for value in point):
            raise ValueError("voxel_size is below coordinate floating-point precision")
        return point

    def index(self, point: Sequence[float]) -> VoxelIndex:
        if len(point) != 3 or any(not isfinite(float(value)) for value in point):
            raise ValueError("world point must contain three finite coordinates")
        scaled = tuple((float(point[i]) - self.origin[i]) / self.voxel_size for i in range(3))
        if any(not isfinite(value) for value in scaled):
            raise ValueError("world point is outside finite grid range")
        return tuple(floor(value) for value in scaled)


@dataclass(frozen=True)
class TSDFObservation:
    """One physical signed-distance observation at a voxel centre."""

    voxel: VoxelIndex
    signed_distance: float
    weight: float


@dataclass(frozen=True)
class TSDFValue:
    """Accumulated physical signed distance and bounded confidence weight."""

    signed_distance: float
    weight: float


class WeightedTSDF:
    """Sparse TSDF with atomic batches and a bounded running confidence.

    Each observation weight is capped at max_weight. The weighted mean uses the
    previous stored weight and the new weight; the stored total is then capped.
    Saturated voxels therefore continue adapting. After saturation, frame order
    matters (a bounded running average), which is intentional and documented.
    """

    def __init__(
        self,
        truncation: float = 1.0,
        max_weight: float = 100.0,
        *,
        grid: VoxelGrid | None = None,
    ) -> None:
        if not isfinite(truncation) or truncation <= 0:
            raise ValueError("truncation must be finite and positive")
        if not isfinite(max_weight) or max_weight <= 0:
            raise ValueError("max_weight must be finite and positive")
        if grid is not None and not isinstance(grid, VoxelGrid):
            raise ValueError("grid must be a VoxelGrid")
        self._truncation = float(truncation)
        self._max_weight = float(max_weight)
        self._grid = grid
        self._values: dict[VoxelIndex, TSDFValue] = {}

    @property
    def truncation(self) -> float:
        return self._truncation

    @property
    def max_weight(self) -> float:
        return self._max_weight

    @property
    def grid(self) -> VoxelGrid | None:
        return self._grid

    def bind_grid(self, grid: VoxelGrid) -> None:
        """Bind a spatial lattice once; mixing resolutions/origins is an error."""
        if not isinstance(grid, VoxelGrid):
            raise ValueError("grid must be a VoxelGrid")
        if self._grid is not None and self._grid != grid:
            raise ValueError("grid must match the volume's voxel_size and origin")
        if self._grid is None and self._values:
            raise ValueError("cannot assign a spatial grid to pre-existing unbound observations")
        self._grid = grid

    def integrate(self, observations: Iterable[TSDFObservation]) -> None:
        """Validate a whole batch before applying any updates to the volume."""
        pending: dict[VoxelIndex, TSDFValue] = {}
        for observation in observations:
            index = voxel_index(observation.voxel)
            distance = float(observation.signed_distance)
            weight = float(observation.weight)
            if not isfinite(distance):
                raise ValueError("signed distance must be finite")
            if not isfinite(weight) or weight < 0:
                raise ValueError("observation weight must be finite and non-negative")
            if weight == 0:
                continue
            clipped = max(-self.truncation, min(self.truncation, distance))
            weight = min(weight, self.max_weight)
            old = pending.get(index, self._values.get(index, TSDFValue(0.0, 0.0)))
            # This ratio avoids overflow of old.weight + weight at large finite weights.
            alpha = 1.0 / (1.0 + old.weight / weight)
            fused = (1.0 - alpha) * old.signed_distance + alpha * clipped
            pending[index] = TSDFValue(fused, min(self.max_weight, old.weight + weight))
        self._values.update(pending)

    @contextmanager
    def transaction(self) -> Iterator[WeightedTSDF]:
        """Stage several operations and commit them only after successful exit.

        The staged volume has an independent sparse dictionary; immutable grid
        and TSDF values can be shared safely. The dictionary is copied on entry
        and commit so a retained staging handle cannot mutate the original.
        Staging requires O(number of observed voxels) additional memory.
        Integrating into the staged volume preserves ordinary sequential weight
        saturation exactly. An exception discards every staged change.

        Use the yielded volume for all operations in the context. This is a
        single-writer API: concurrent writes to the original volume during a
        transaction are unsupported. The original volume object and its
        truncation/max_weight configuration retain their identities and values.
        """
        staged = WeightedTSDF(self.truncation, self.max_weight, grid=self.grid)
        staged._values = self._values.copy()
        yield staged
        self._values = staged._values.copy()
        self._grid = staged._grid

    def get(self, voxel: VoxelIndex) -> TSDFValue | None:
        """Return an observed value; unknown voxels remain unknown, not zero."""
        return self._values.get(voxel_index(voxel))

    def items(self) -> tuple[tuple[VoxelIndex, TSDFValue], ...]:
        """Return deterministic voxel/value pairs sorted lexicographically."""
        return tuple(sorted(self._values.items()))

    def __len__(self) -> int:
        return len(self._values)
