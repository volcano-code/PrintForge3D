# Explicit vertex fan splitting — Phase 2.1

Partial voxel support can yield a mesh where two otherwise valid triangle
sheets share just one vertex index. The vertex link has disconnected fans,
so the raw mesh fails the strict OBJ exporter's manifold-vertex check.

`split_vertex_fans(mesh)` creates an explicitly derived mesh in which each
disconnected fan uses its own copy of that vertex. It is separate from raw
surface extraction and from OBJ export; neither calls it automatically.

## What changes

Only vertex indexing changes. The first fan, ordered by its lowest incident
face index, retains the original index. Further fans receive appended copies
of exactly the original coordinates. Original vertices remain in their original
order, including unused vertices. Original vertices are processed in ascending
index order, making repeated calls deterministic.

No triangle is removed, added, reordered or reoriented. Every triangle's ordered
coordinates remain exactly the same. Consequently, geometric distances to the
triangle surfaces and surface areas are unchanged. Boundary edge counts remain
unchanged; holes are not filled. Already valid meshes are returned unchanged,
including object identity, and the operation is idempotent.

## Supported input and audit

The operation accepts finite, indexed triangle meshes with nonzero triangle
areas, no duplicate faces, consistent winding and at most two faces per edge.
Invalid indices, nonfinite coordinates, degeneracies, duplicate faces,
inconsistent winding and non-manifold edges are rejected. This operation does
not attempt a general mesh repair.

The return value is a `VertexFanSplitResult` containing `mesh` and `report`.
The report records:

- before/after topology reports;
- status `unchanged` or `split`;
- the number of original vertices split and the number of appended copies;
- `vertex_sources`, mapping every output vertex index to its input vertex index;
- checks that ordered triangle coordinates and boundary counts were preserved.

The final topology is rechecked. Any unexpected remaining index-manifold defect
or failed geometry-preservation invariant raises an error. The input is never
modified. Reports and derived meshes should be retained beside the raw mesh,
with separate artifact names and hashes.

```python
from printforge.mesh import split_vertex_fans, write_obj

result = split_vertex_fans(raw_mesh)
write_obj(result.mesh, "derived_vertex_fans.obj")
# Retain raw_mesh and result.report as independent evidence.
```

## Evidence limits

Duplicated vertices remain coincident in space. For example, two closed shells
touching at a point can become separate closed index-topology shells while
still touching geometrically. A resulting `watertight=True` topology report
does not certify geometric separation, absence of intersections, solid volume,
wall thickness or printability. The operation must not be described as
improving reconstruction accuracy or removing physical contact.

Tests cover open bow-tie fans, closed touching tetrahedra, multiple pinches,
unchanged triangle coordinates and actual point-to-triangle distances, stable
provenance, idempotence, preserved empty/unused data, rejected unsupported
defects and explicit derived-only OBJ export.
