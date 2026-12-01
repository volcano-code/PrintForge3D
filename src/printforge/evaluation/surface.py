"""Dependency-free point-to-triangle distances for small reference benchmarks."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import fsum, hypot, isfinite

from printforge.mesh.surface import TriangleMesh
from printforge.mesh.topology import analyze_triangle_mesh

Point3 = tuple[float, float, float]


def _difference(a: Point3, b: Point3) -> Point3:
    delta = tuple(a[i] - b[i] for i in range(3))
    if any(not isfinite(value) for value in delta):
        raise ValueError("surface-distance arithmetic exceeds the finite numerical range")
    return delta


def _dot(a: Point3, b: Point3) -> float:
    try:
        result = fsum(a[i] * b[i] for i in range(3))
    except OverflowError as exc:
        raise ValueError("surface-distance arithmetic exceeds the finite numerical range") from exc
    if not isfinite(result):
        raise ValueError("surface-distance arithmetic exceeds the finite numerical range")
    return result


def _cross(a: Point3, b: Point3) -> Point3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


@dataclass(frozen=True)
class _Edge:
    start: Point3
    direction: Point3
    length: float
    inward: Point3


@dataclass(frozen=True)
class _Triangle:
    origin: Point3
    normal: Point3
    edges: tuple[_Edge, ...]
    lower: Point3
    upper: Point3

    def distance(self, point: Point3) -> float:
        offsets = tuple(_difference(point, edge.start) for edge in self.edges)
        if all(_dot(offset, edge.inward) >= 0 for offset, edge in zip(offsets, self.edges)):
            return abs(_dot(offsets[0], self.normal))
        distances = []
        for offset, edge in zip(offsets, self.edges):
            along = max(0.0, min(edge.length, _dot(offset, edge.direction)))
            distances.append(hypot(*(offset[i] - along * edge.direction[i] for i in range(3))))
        return min(distances)


def _triangle(vertices: tuple[Point3, Point3, Point3]) -> _Triangle:
    a, b, c = vertices
    ab, ac = _difference(b, a), _difference(c, a)
    scale_ab = max(abs(value) for value in ab)
    scale_ac = max(abs(value) for value in ac)
    normal = _cross(
        tuple(value / scale_ab for value in ab), tuple(value / scale_ac for value in ac)
    )
    normal_length = hypot(*normal)
    normal = tuple(value / normal_length for value in normal)
    edges = []
    for index in range(3):
        start, end = vertices[index], vertices[(index + 1) % 3]
        vector = _difference(end, start)
        length = hypot(*vector)
        if not isfinite(length):
            raise ValueError("surface-distance arithmetic exceeds the finite numerical range")
        direction = tuple(value / length for value in vector)
        edges.append(_Edge(start, direction, length, _cross(normal, direction)))
    return _Triangle(
        a, normal, tuple(edges),
        tuple(min(vertex[i] for vertex in vertices) for i in range(3)),
        tuple(max(vertex[i] for vertex in vertices) for i in range(3)),
    )


def point_mesh_distances(
    points: Sequence[Sequence[float]], mesh: TriangleMesh,
) -> tuple[float, ...]:
    """Return Euclidean distances to the closest actual mesh triangles.

    Triangle interiors, edges, and vertices all contribute. Distances are in the
    same length unit as both inputs; no registration, scale alignment or sampling
    is performed. Open/non-manifold meshes are geometrically evaluable, but
    invalid indices, non-finite values and zero-area triangles are rejected.
    Empty queries return ``()``; nonempty queries require at least one triangle.

    Triangle bounding boxes prune the exhaustive search. This CPU reference is
    intended for small deterministic evaluation sets, not large point clouds.
    Arithmetic outside the finite floating-point range raises ``ValueError``.
    """
    normalized_points = []
    for point in points:
        if len(point) != 3:
            raise ValueError("query points must contain exactly three coordinates")
        point = tuple(float(value) for value in point)
        if any(not isfinite(value) for value in point):
            raise ValueError("query point coordinates must be finite")
        normalized_points.append(point)
    if not normalized_points:
        return ()
    if not mesh.faces:
        raise ValueError("point-to-mesh distances require a mesh with at least one triangle")
    report = analyze_triangle_mesh(mesh.vertices, mesh.faces, area_epsilon=0.0)
    if report.degenerate_face_count:
        raise ValueError("point-to-mesh distances reject degenerate triangles")
    vertices = tuple(tuple(float(value) for value in point) for point in mesh.vertices)
    triangles = tuple(_triangle(tuple(vertices[index] for index in face)) for face in mesh.faces)
    result = []
    for point in normalized_points:
        best = hypot(*_difference(point, triangles[0].origin))
        for triangle in triangles:
            lower_bound = hypot(*(
                max(triangle.lower[i] - point[i], 0.0, point[i] - triangle.upper[i])
                for i in range(3)
            ))
            if lower_bound >= best:
                continue
            best = min(best, triangle.distance(point))
        if not isfinite(best):
            raise ValueError("surface distance exceeds the finite numerical range")
        result.append(best)
    return tuple(result)
