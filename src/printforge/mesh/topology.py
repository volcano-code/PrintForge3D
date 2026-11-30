"""Dependency-free triangle-mesh topology checks for CPU validation.

This module reports combinatorial and zero-area face properties. It does not
claim to detect geometric self-intersections or to repair a mesh.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class MeshTopologyReport:
    vertex_count: int
    face_count: int
    degenerate_face_count: int
    boundary_edge_count: int
    non_manifold_edge_count: int
    watertight: bool


def analyze_triangle_mesh(
    vertices: Sequence[Sequence[float]],
    faces: Sequence[Sequence[int]],
    *,
    area_epsilon: float = 1e-12,
) -> MeshTopologyReport:
    """Analyze triangle indices, zero-area faces and undirected edge incidence."""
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
    degenerate = 0

    for face in faces:
        if len(face) != 3:
            raise ValueError("all faces must be triangles")
        indices = tuple(int(index) for index in face)
        if any(index < 0 or index >= vertex_count for index in indices):
            raise ValueError("face index is outside the vertex array")
        if len(set(indices)) != 3:
            degenerate += 1
            continue

        a, b, c = (normalized_vertices[index] for index in indices)
        ab = tuple(b[i] - a[i] for i in range(3))
        ac = tuple(c[i] - a[i] for i in range(3))
        cross = (
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        )
        area_squared = sum(component * component for component in cross)
        if area_squared <= area_epsilon * area_epsilon:
            degenerate += 1
            continue

        for start, end in (
            (indices[0], indices[1]),
            (indices[1], indices[2]),
            (indices[2], indices[0]),
        ):
            edge_incidence[tuple(sorted((start, end)))] += 1

    boundary = sum(count == 1 for count in edge_incidence.values())
    non_manifold = sum(count > 2 for count in edge_incidence.values())
    return MeshTopologyReport(
        vertex_count=vertex_count,
        face_count=len(faces),
        degenerate_face_count=degenerate,
        boundary_edge_count=boundary,
        non_manifold_edge_count=non_manifold,
        watertight=(
            bool(faces)
            and degenerate == 0
            and boundary == 0
            and non_manifold == 0
        ),
    )
