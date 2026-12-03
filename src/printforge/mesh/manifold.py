"""Explicit index-topology normalization for disconnected triangle fans.

Duplicating a pinched vertex separates its index neighbourhoods without moving
any surface point. Coincident shells/contact remain coincident in space; this
operation is neither geometric separation nor a printability certificate.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from printforge.mesh.surface import TriangleMesh
from printforge.mesh.topology import MeshTopologyReport, analyze_triangle_mesh


@dataclass(frozen=True)
class VertexFanSplitReport:
    """Audit data for an explicit, geometry-preserving derived mesh.

    ``vertex_sources[new_index]`` is the corresponding input vertex index.
    Input vertices keep their indices, including unused vertices. Additional
    copies are appended in source-index and incident-face order.
    """

    status: str
    before: MeshTopologyReport
    after: MeshTopologyReport
    split_vertex_count: int
    added_vertex_count: int
    vertex_sources: tuple[int, ...]
    face_coordinates_preserved: bool
    boundary_edges_preserved: bool


@dataclass(frozen=True)
class VertexFanSplitResult:
    mesh: TriangleMesh
    report: VertexFanSplitReport


def _unsupported(report: MeshTopologyReport) -> bool:
    return bool(
        report.degenerate_face_count
        or report.duplicate_face_count
        or report.inconsistent_winding_edge_count
        or report.non_manifold_edge_count
    )


def split_vertex_fans(mesh: TriangleMesh) -> VertexFanSplitResult:
    """Separate disconnected incident triangle fans using coincident copies.

    Each fan keeps its original ordered triangles. No face is removed, added,
    reoriented or reordered. Coordinates are copied exactly; existing holes and
    boundary edges remain. The first fan (lowest incident face index) uses the
    original vertex; later fans receive deterministic appended vertex copies.
    A mesh that needs no splits is returned unchanged, including object identity.

    Input must have finite coordinates, valid triangle indices, nonzero triangle
    areas, no duplicate faces, consistent winding, and at most two faces per
    edge. Unsupported defects raise ValueError before any derived mesh is
    returned. This function is deliberately opt-in: surface extraction and OBJ
    export do not invoke it implicitly.

    The result is an index-topology two-manifold, possibly with boundary. It may
    still have coincident points/shells, geometric self-contact/intersections,
    holes, or unsuitable thickness. Splitting does not certify a printable solid.
    """
    if not isinstance(mesh, TriangleMesh):
        raise ValueError("vertex fan splitting requires a TriangleMesh")
    before = analyze_triangle_mesh(mesh.vertices, mesh.faces, area_epsilon=0.0)
    if _unsupported(before):
        raise ValueError(
            "vertex fan splitting requires nondegenerate, unique, consistently oriented "
            "triangles with at most two faces per edge"
        )

    sources = list(range(len(mesh.vertices)))
    if before.non_manifold_vertex_count == 0:
        return VertexFanSplitResult(mesh, VertexFanSplitReport(
            "unchanged", before, before, 0, 0, tuple(sources), True, True,
        ))

    incident: dict[int, list[int]] = defaultdict(list)
    edges: dict[tuple[int, int], list[int]] = defaultdict(list)
    for face_index, face in enumerate(mesh.faces):
        for position, vertex in enumerate(face):
            incident[vertex].append(face_index)
            other = face[(position + 1) % 3]
            edges[tuple(sorted((vertex, other)))].append(face_index)

    vertices = [tuple(point) for point in mesh.vertices]
    faces = [list(face) for face in mesh.faces]
    split_count = 0
    for vertex in sorted(incident):
        # Faces are connected only through an edge containing this vertex.
        # Mere coordinate equality or contact at another vertex is irrelevant.
        adjacency = {index: set() for index in incident[vertex]}
        for face_index in incident[vertex]:
            for other in mesh.faces[face_index]:
                if other != vertex:
                    neighbors = edges[tuple(sorted((vertex, other)))]
                    adjacency[face_index].update(index for index in neighbors
                                                 if index != face_index)
        remaining = set(adjacency)
        fan_count = 0
        for first in incident[vertex]:
            if first not in remaining:
                continue
            pending = [first]
            fan = []
            while pending:
                face_index = pending.pop()
                if face_index in remaining:
                    remaining.remove(face_index)
                    fan.append(face_index)
                    pending.extend(sorted(adjacency[face_index], reverse=True))
            if fan_count:
                new_index = len(vertices)
                vertices.append(tuple(mesh.vertices[vertex]))
                sources.append(vertex)
                for face_index in fan:
                    corner = mesh.faces[face_index].index(vertex)
                    faces[face_index][corner] = new_index
            fan_count += 1
        split_count += fan_count > 1

    derived = TriangleMesh(tuple(vertices), tuple(tuple(face) for face in faces))
    after = analyze_triangle_mesh(derived.vertices, derived.faces, area_epsilon=0.0)
    coordinates_preserved = all(
        tuple(derived.vertices[index] for index in new_face)
        == tuple(tuple(mesh.vertices[index]) for index in old_face)
        for old_face, new_face in zip(mesh.faces, derived.faces, strict=True)
    )
    boundaries_preserved = before.boundary_edge_count == after.boundary_edge_count
    if (
        _unsupported(after) or after.non_manifold_vertex_count
        or not coordinates_preserved or not boundaries_preserved
        or after.face_count != before.face_count
    ):
        raise RuntimeError("vertex fan splitting failed its topology/geometry invariants")
    return VertexFanSplitResult(derived, VertexFanSplitReport(
        "split", before, after, split_count, len(vertices) - len(mesh.vertices),
        tuple(sources), coordinates_preserved, boundaries_preserved,
    ))
