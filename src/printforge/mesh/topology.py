"""Dependency-free triangle-mesh topology checks for CPU validation.

A positive report describes a consistently oriented, closed two-manifold in the
mesh's index topology. It does not prove absence of geometric self-intersections,
coincident shells, or sufficient wall thickness for printing.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from math import frexp, hypot, isfinite
from numbers import Integral


@dataclass(frozen=True)
class MeshTopologyReport:
    vertex_count: int
    face_count: int
    degenerate_face_count: int
    boundary_edge_count: int
    non_manifold_edge_count: int
    watertight: bool
    duplicate_face_count: int = 0
    inconsistent_winding_edge_count: int = 0
    non_manifold_vertex_count: int = 0


def _small_triangle(a, b, c, area_epsilon: float) -> bool:
    """Compare the actual triangle area without squaring large coordinates."""
    ab = tuple(b[i] - a[i] for i in range(3))
    ac = tuple(c[i] - a[i] for i in range(3))
    if any(not isfinite(value) for value in (*ab, *ac)):
        raise ValueError("triangle edge coordinates exceed the finite numerical range")
    scale_ab = max(abs(value) for value in ab)
    scale_ac = max(abs(value) for value in ac)
    if scale_ab == 0 or scale_ac == 0:
        return True
    ab = tuple(value / scale_ab for value in ab)
    ac = tuple(value / scale_ac for value in ac)
    cross = (
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    )
    scaled_area = 0.5 * hypot(*cross)
    if scaled_area == 0:
        return True
    if area_epsilon == 0:
        return False
    # Compare products via mantissas/exponents so both tiny and huge areas work.
    mantissa_ab, exponent_ab = frexp(scale_ab)
    mantissa_ac, exponent_ac = frexp(scale_ac)
    mantissa_area, exponent_area = frexp(scaled_area * mantissa_ab * mantissa_ac)
    mantissa_limit, exponent_limit = frexp(area_epsilon)
    exponent_area += exponent_ab + exponent_ac
    return exponent_area < exponent_limit or (
        exponent_area == exponent_limit and mantissa_area <= mantissa_limit
    )


def _manifold_link(link: dict[int, set[int]]) -> bool:
    """A vertex link must be a single cycle (interior) or path (boundary)."""
    if any(len(neighbors) not in (1, 2) for neighbors in link.values()):
        return False
    if sum(len(neighbors) == 1 for neighbors in link.values()) not in (0, 2):
        return False
    pending = [next(iter(link))]
    visited = set()
    while pending:
        vertex = pending.pop()
        if vertex not in visited:
            visited.add(vertex)
            pending.extend(link[vertex] - visited)
    return len(visited) == len(link)


def analyze_triangle_mesh(
    vertices: Sequence[Sequence[float]],
    faces: Sequence[Sequence[int]],
    *,
    area_epsilon: float = 1e-12,
) -> MeshTopologyReport:
    """Check triangle areas, duplicate faces, edge incidence, winding and links.

    ``area_epsilon`` is a triangle-area threshold in squared coordinate units.
    Indices must be integers; fractional values and booleans are rejected.
    Duplicate counts include every occurrence after the first, regardless of
    face ordering. Unused vertices do not change the surface topology result.
    """
    if not isfinite(area_epsilon) or area_epsilon < 0:
        raise ValueError("area_epsilon must be finite and non-negative")

    normalized_vertices: list[tuple[float, float, float]] = []
    for vertex in vertices:
        if len(vertex) != 3:
            raise ValueError("all vertices must have exactly three coordinates")
        point = tuple(float(value) for value in vertex)
        if any(not isfinite(value) for value in point):
            raise ValueError("vertex coordinates must be finite")
        normalized_vertices.append(point)

    vertex_count = len(normalized_vertices)
    edge_incidence: Counter[tuple[int, int]] = Counter()
    directed_incidence: Counter[tuple[int, int]] = Counter()
    links: dict[int, dict[int, set[int]]] = defaultdict(lambda: defaultdict(set))
    seen_faces: set[tuple[int, int, int]] = set()
    degenerate = duplicate = 0

    for face in faces:
        if len(face) != 3:
            raise ValueError("all faces must be triangles")
        if any(not isinstance(index, Integral) or isinstance(index, bool) for index in face):
            raise ValueError("face indices must be integers, excluding booleans")
        indices = tuple(int(index) for index in face)
        if any(index < 0 or index >= vertex_count for index in indices):
            raise ValueError("face index is outside the vertex array")
        if len(set(indices)) != 3:
            degenerate += 1
            continue
        a, b, c = (normalized_vertices[index] for index in indices)
        if _small_triangle(a, b, c, area_epsilon):
            degenerate += 1
            continue
        face_key = tuple(sorted(indices))
        if face_key in seen_faces:
            duplicate += 1
        seen_faces.add(face_key)

        for offset in range(3):
            vertex, start, end = (indices[(offset + j) % 3] for j in range(3))
            edge_incidence[tuple(sorted((start, end)))] += 1
            directed_incidence[(start, end)] += 1
            links[vertex][start].add(end)
            links[vertex][end].add(start)

    boundary = sum(count == 1 for count in edge_incidence.values())
    non_manifold = sum(count > 2 for count in edge_incidence.values())
    winding = sum(
        count == 2 and directed_incidence[edge] != 1
        for edge, count in edge_incidence.items()
    )
    non_manifold_vertices = sum(not _manifold_link(link) for link in links.values())
    return MeshTopologyReport(
        vertex_count=vertex_count,
        face_count=len(faces),
        degenerate_face_count=degenerate,
        boundary_edge_count=boundary,
        non_manifold_edge_count=non_manifold,
        watertight=(
            bool(faces)
            and degenerate == 0
            and duplicate == 0
            and boundary == 0
            and non_manifold == 0
            and winding == 0
            and non_manifold_vertices == 0
        ),
        duplicate_face_count=duplicate,
        inconsistent_winding_edge_count=winding,
        non_manifold_vertex_count=non_manifold_vertices,
    )
