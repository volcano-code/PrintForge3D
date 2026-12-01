# Reference TSDF surface extraction

`printforge.mesh.extract_surface(volume, min_weight=0.0)` turns a sparse
`WeightedTSDF` into an indexed `TriangleMesh`. The volume must carry a `VoxelGrid`;
its origin denotes the corner of voxel `(0, 0, 0)`, and values are sampled at
`origin + (index + 0.5) * voxel_size`. Exported coordinates use the same world
frame and length unit as the source grid.

## Method and support rules

Each cube of eight neighboring voxel centers is split into six tetrahedra with a
fixed Freudenthal decomposition. Neighboring cubes therefore use compatible face
diagonals. Zero crossings are linearly interpolated along tetrahedron edges.
Crossings share global edge keys, including crossings exactly at a grid sample.
This is a transparent CPU reference implementation, not a fast marching-cubes
backend or an adaptive mesher.

A cube is eligible only when all eight samples have positive weight and satisfy
`min_weight`. Missing values are unknown, never zero or inferred free space.
Incomplete support can produce open boundaries. Extraction does not fill holes
or manufacture a closed solid. Samples exactly equal to zero belong to the
nonnegative side; an entirely zero tetrahedron contributes no surface.

Faces point toward increasing TSDF. When the field is negative inside and
positive outside, this produces outward-facing triangles. Output order is
deterministic for identical voxel values, independently of insertion order.
Repeated triangle indices, exact zero-area triangles, duplicate faces, and unused
crossing vertices are removed during construction.

## Validation and export

`analyze_triangle_mesh` reports degenerate and duplicate faces, open edges,
non-manifold edges, winding conflicts, and vertices with disconnected or branching
incident face fans. `area_epsilon` refers to actual triangle area in squared
coordinate units. Indices must be integers, excluding booleans; float indices
are never silently rounded.

A positive `watertight` result means consistently oriented, closed two-manifold
index topology. It does **not** prove freedom from geometric self-intersections,
coincident shells, or insufficient wall thickness. It is not a printability
certificate.

`write_obj(mesh, path)` writes deterministic UTF-8 OBJ with full-precision world
coordinates and one-based face indices. It accepts open boundaries but rejects
invalid, degenerate, duplicate, inconsistently oriented, or non-manifold input
before writing. The parent directory must exist. Existing files are replaced;
no repair or coordinate rescaling is performed.

## Tests and evidence boundaries

The extraction tests sample a known signed-distance sphere and verify outward
winding, closed manifold topology, Euler characteristic two, and a radius error
below 0.02 world units with 0.125-unit voxels. Additional tests use an offset plane,
a plane exactly through grid centers, missing corners, weight thresholds,
insertion-order permutations, and OBJ round-tripping of text values.

These are synthetic numerical checks of the extractor. A separately rendered
multi-view depth benchmark is needed to evaluate the whole fusion pipeline.
Neither fixture demonstrates learned reconstruction accuracy, CUDA performance,
real-scene watertightness, or a successful physical print.

## Geometric coverage metric

`printforge.evaluation.surface.point_mesh_distances(points, mesh)` measures the
Euclidean distance from each reference point to the closest actual triangle,
including its interior and edges. It does not substitute nearest-vertex distance,
which would conflate surface error with tessellation density. Triangle bounding
boxes prune the exhaustive reference search.

Inputs must already share coordinates and physical units. The function rejects
non-finite inputs, invalid indices, zero-area triangles, and unrepresentable
floating-point arithmetic. Empty queries return an empty tuple; a nonempty query
set requires at least one triangle. Open or non-manifold meshes can still be
measured geometrically; their topology report remains a separate result.

Coverage at a chosen physical threshold is the fraction of reference samples
whose point-to-mesh distance is at most that threshold. Reference sampling and
threshold must accompany the number. A two-direction F-score additionally needs
an explicitly specified prediction sampling protocol; using every mesh vertex
weights densely tessellated regions more strongly. These distances perform no
registration or scale fitting.
