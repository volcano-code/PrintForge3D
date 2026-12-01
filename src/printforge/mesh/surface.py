"""Deterministic zero-level extraction from a sparse, voxel-center TSDF."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations, product
from math import isfinite
from pathlib import Path

from printforge.fusion.weighted_tsdf import WeightedTSDF
from printforge.mesh.topology import _small_triangle, analyze_triangle_mesh

Point3 = tuple[float, float, float]
Index3 = tuple[int, int, int]

# Freudenthal triangulation: all six paths from (0,0,0) to (1,1,1).
# Shared cube faces receive the same diagonal, so adjacent cells meet exactly.
_CORNERS = tuple(product((0, 1), repeat=3))
_TETRAHEDRA = tuple(
    (
        (0, 0, 0),
        tuple(int(axis == order[0]) for axis in range(3)),
        tuple(int(axis != order[2]) for axis in range(3)),
        (1, 1, 1),
    )
    for order in permutations(range(3))
)


@dataclass(frozen=True)
class TriangleMesh:
    """Indexed triangles in the TSDF grid's world coordinates and length unit."""

    vertices: tuple[Point3, ...]
    faces: tuple[Index3, ...]


def extract_surface(volume: WeightedTSDF, *, min_weight: float = 0.0) -> TriangleMesh:
    """Extract the zero level using six tetrahedra per fully observed grid cell.

    A sample is observed only when its weight is positive and at least
    ``min_weight``. Missing samples remain unknown; incomplete cells are skipped.
    Zero is classified on the nonnegative side, and a wholly zero tetrahedron
    contributes no surface. Exact endpoint crossings share one grid vertex.
    Face normals point toward increasing signed distance. The function does not
    close unseen regions, repair geometry, or assert that the output is solid.
    """
    if not isfinite(min_weight) or min_weight < 0:
        raise ValueError("min_weight must be finite and non-negative")
    if volume.grid is None:
        raise ValueError("surface extraction requires an explicit voxel grid")
    grid = volume.grid
    values = {
        index: value.signed_distance
        for index, value in volume.items()
        if value.weight > 0 and value.weight >= min_weight
    }
    vertices: list[Point3] = []
    faces: list[Index3] = []
    crossings: dict[tuple[Index3, Index3], int] = {}
    seen_faces: set[Index3] = set()

    def crossing(a: Index3, b: Index3) -> int:
        if values[a] == 0:
            a, b = a, a
        elif values[b] == 0:
            a, b = b, b
        elif b < a:
            a, b = b, a
        key = (a, b)
        if key in crossings:
            return crossings[key]
        pa = grid.center(a)
        if a == b:
            point = pa
        else:
            pb = grid.center(b)
            # Rescale first so extreme finite signed distances do not overflow.
            scale = max(abs(values[a]), abs(values[b]))
            magnitude_a, magnitude_b = abs(values[a]) / scale, abs(values[b]) / scale
            fraction = magnitude_a / (magnitude_a + magnitude_b)
            point = tuple((1 - fraction) * pa[i] + fraction * pb[i] for i in range(3))
        if any(not isfinite(coordinate) for coordinate in point):
            raise ValueError("surface coordinates exceed the finite numerical range")
        index = len(vertices)
        vertices.append(point)
        crossings[key] = index
        return index

    def add_face(face: Index3, outward: Point3) -> None:
        if len(set(face)) != 3:
            return
        a, b, c = (vertices[index] for index in face)
        if _small_triangle(a, b, c, 0.0):
            return
        ab = tuple(b[i] - a[i] for i in range(3))
        ac = tuple(c[i] - a[i] for i in range(3))
        scale = max(abs(value) for value in (*ab, *ac))
        ab = tuple(value / scale for value in ab)
        ac = tuple(value / scale for value in ac)
        normal = (
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        )
        if sum(normal[i] * outward[i] for i in range(3)) < 0:
            face = (face[0], face[2], face[1])
        key = tuple(sorted(face))
        if key not in seen_faces:
            faces.append(face)
            seen_faces.add(key)

    for origin in sorted(values):
        corners = {
            offset: tuple(origin[i] + offset[i] for i in range(3)) for offset in _CORNERS
        }
        if any(index not in values for index in corners.values()):
            continue
        for offsets in _TETRAHEDRA:
            tetrahedron = tuple(corners[offset] for offset in offsets)
            negative = tuple(index for index in tetrahedron if values[index] < 0)
            positive = tuple(index for index in tetrahedron if values[index] >= 0)
            if not negative or not positive:
                continue
            # Direction has positive dot product with the affine TSDF gradient.
            # Grid indices avoid subtracting large world-coordinate translations.
            outward = tuple(
                sum(index[i] - origin[i] for index in positive) / len(positive)
                - sum(index[i] - origin[i] for index in negative) / len(negative)
                for i in range(3)
            )
            if len(negative) == 1:
                face = tuple(crossing(negative[0], index) for index in positive)
                add_face(face, outward)
            elif len(positive) == 1:
                face = tuple(crossing(index, positive[0]) for index in negative)
                add_face(face, outward)
            else:
                a, b = negative
                c, d = positive
                ac, ad, bc, bd = (crossing(a, c), crossing(a, d), crossing(b, c), crossing(b, d))
                add_face((ac, ad, bd), outward)
                add_face((ac, bd, bc), outward)

    # Exact-zero degeneracies may create unused crossings; omit them from output.
    used = sorted({index for face in faces for index in face})
    remap = {old: new for new, old in enumerate(used)}
    return TriangleMesh(
        tuple(vertices[index] for index in used),
        tuple(tuple(remap[index] for index in face) for face in faces),
    )


def write_obj(mesh: TriangleMesh, path: str | Path) -> Path:
    """Write a validated triangle mesh as deterministic UTF-8 Wavefront OBJ.

    Open surfaces are allowed. Invalid indices, zero-area faces, duplicate faces,
    inconsistent winding, and non-manifold topology are rejected before writing.
    Existing files are replaced; parent directories must already exist.
    """
    report = analyze_triangle_mesh(mesh.vertices, mesh.faces, area_epsilon=0.0)
    if (
        report.degenerate_face_count
        or report.duplicate_face_count
        or report.inconsistent_winding_edge_count
        or report.non_manifold_edge_count
        or report.non_manifold_vertex_count
    ):
        raise ValueError("OBJ export requires a nondegenerate, consistently oriented manifold mesh")
    output = Path(path)
    lines = ["# PrintForge3D world-coordinate triangle mesh; units follow the source grid\n"]
    lines.extend("v " + " ".join(format(value, ".17g") for value in point) + "\n"
                 for point in mesh.vertices)
    lines.extend("f " + " ".join(str(index + 1) for index in face) + "\n"
                 for face in mesh.faces)
    output.write_text("".join(lines), encoding="utf-8")
    return output
