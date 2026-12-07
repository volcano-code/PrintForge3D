"""Independently parse retained meshes, topology and exact fan-split triangles.

Uses NumPy and standard-library parsing, with no PrintForge helper imports.
Does not evaluate geometric accuracy against a surface or certify printability.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter
import numpy as np
SCENES = ('cabinet', 'structure_texture_far', 'nostructure_texture_far', 'long_office_household', 'nostructure_notexture_far')
FAMILIES = ('baseline', 'native_metric')
STAGES = ('hard_pair', 'track_spatial_guarded')

def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_mesh(path):
    if path.name.endswith('.mesh.json'):
        value = json.loads(path.read_text())
        vertices, faces = (value['vertices'], value['faces'])
    else:
        vertices, faces = ([], [])
        for line in path.read_text().splitlines():
            row = line.split()
            if not row or row[0].startswith('#'):
                continue
            if row[0] == 'v' and len(row) == 4:
                vertices.append([float(x) for x in row[1:]])
            elif row[0] == 'f' and len(row) == 4:
                faces.append([int(x) - 1 for x in row[1:]])
            else:
                raise ValueError('unexpected OBJ record')
    v, f = (np.asarray(vertices, dtype=np.float64).reshape(-1, 3), np.asarray(faces))
    if f.size == 0:
        f = np.empty((0, 3), dtype=np.int64)
    if f.ndim != 2 or f.shape[1] != 3 or f.dtype.kind not in 'iu':
        raise ValueError('invalid triangle index matrix')
    if not np.isfinite(v).all() or np.any((f < 0) | (f >= len(v))):
        raise ValueError('nonfinite vertices or invalid face index')
    return (v, f.astype(np.int64))

def topology(v, f):
    triangles = v[f]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    degenerate = np.all(cross == 0, axis=1)
    valid = f[~degenerate]
    _, duplicates = np.unique(np.sort(valid, axis=1), axis=0, return_counts=True)
    directed = np.concatenate((valid[:, [0, 1]], valid[:, [1, 2]], valid[:, [2, 0]]))
    edges, inverse, counts = np.unique(np.sort(directed, axis=1), axis=0, return_inverse=True, return_counts=True)
    direction = np.where(directed[:, 0] < directed[:, 1], 1, -1)
    signs = np.bincount(inverse, weights=direction, minlength=len(edges))
    incident = defaultdict(list)
    for a, b, c in valid.tolist():
        incident[a].append((b, c))
        incident[b].append((c, a))
        incident[c].append((a, b))
    bad_links = 0
    for opposites in incident.values():
        adjacency = defaultdict(set)
        for a, b in opposites:
            adjacency[a].add(b)
            adjacency[b].add(a)
        degrees = [len(x) for x in adjacency.values()]
        component, pending = (set(), [next(iter(adjacency))])
        while pending:
            node = pending.pop()
            if node in component:
                continue
            component.add(node)
            pending.extend(adjacency[node] - component)
        valid_link = len(component) == len(adjacency) and max(degrees) <= 2 and (sum((d == 1 for d in degrees)) in (0, 2))
        bad_links += not valid_link
    out = {'vertex_count': len(v), 'face_count': len(f), 'degenerate_face_count': int(degenerate.sum()), 'duplicate_face_count': int(np.sum(duplicates - 1)), 'boundary_edge_count': int(np.sum(counts == 1)), 'non_manifold_edge_count': int(np.sum(counts > 2)), 'inconsistent_winding_edge_count': int(np.sum((counts == 2) & (signs != 0))), 'non_manifold_vertex_count': int(bad_links)}
    out['watertight'] = bool(len(f) and (not any((value for key, value in out.items() if key not in ('vertex_count', 'face_count')))))
    return out

def verify(root, expected_source, expected_run):
    started = perf_counter()
    report = json.loads((root / 'report.json').read_text())
    require(report['passed'] and report['status'] == 'completed', "mesh audit failed: report['passed'] and report['status'] == 'completed'")
    require(report['provenance']['source_commit'] == expected_source, "mesh audit failed: report['provenance']['source_commit'] == expected_source")
    require(report['provenance']['github_run_url'] == f'https://github.com/volcano-code/PrintForge3D/actions/runs/{expected_run}', "mesh audit failed: report['provenance']['github_run_url'] == f'https://github.com/volcano-code/PrintForge3D/actions/runs/{expected_run}'")
    require(set(report['scenes']) == set(SCENES), "mesh audit failed: set(report['scenes']) == set(SCENES)")
    results = []
    for scene in SCENES:
        meshes = report['scenes'][scene]['meshes']
        names = {f'{family}_{stage}_518_4v' for family in FAMILIES for stage in STAGES}
        require(set(meshes) == names, 'mesh audit failed: set(meshes) == names')
        for name in sorted(names):
            record = meshes[name]
            directory = root / 'scenes' / scene / name
            raw_path = directory / record['raw_mesh']['file']
            require(raw_path.resolve().is_relative_to(directory.resolve()), 'mesh audit failed: raw_path.resolve().is_relative_to(directory.resolve())')
            raw_sha = hashlib.sha256(raw_path.read_bytes()).hexdigest()
            require(raw_sha == record['raw_mesh']['sha256'], "mesh audit failed: raw_sha == record['raw_mesh']['sha256']")
            vertices, faces = read_mesh(raw_path)
            raw_topology = topology(vertices, faces)
            require(raw_topology == record['raw_topology'], (scene, name, raw_topology))
            result = {'scene': scene, 'scenario': name, 'raw_sha256': raw_sha, 'raw_file': raw_path.name, 'raw_topology': raw_topology}
            fan = record['vertex_fan_split']
            if 'file' in fan:
                fan_path = directory / fan['file']
                require(fan_path.resolve().is_relative_to(directory.resolve()), 'mesh audit failed: fan_path.resolve().is_relative_to(directory.resolve())')
                new_v, new_f = read_mesh(fan_path)
                require(np.array_equal(vertices[faces], new_v[new_f]), 'mesh audit failed: np.array_equal(vertices[faces], new_v[new_f])')
                fan_topology = topology(new_v, new_f)
                require(fan['report']['before'] == raw_topology, "mesh audit failed: fan['report']['before'] == raw_topology")
                require(fan['report']['after'] == fan_topology, "mesh audit failed: fan['report']['after'] == fan_topology")
                sources = np.asarray(fan['report']['vertex_sources'])
                require(sources.dtype.kind in 'iu' and sources.shape == (len(new_v),), "mesh audit failed: sources.dtype.kind in 'iu' and sources.shape == (len(new_v),)")
                require(np.all((sources >= 0) & (sources < len(vertices))), 'mesh audit failed: np.all((sources >= 0) & (sources < len(vertices)))')
                require(np.array_equal(new_v, vertices[sources]), 'mesh audit failed: np.array_equal(new_v, vertices[sources])')
                require(fan['report']['added_vertex_count'] == len(new_v) - len(vertices), "mesh audit failed: fan['report']['added_vertex_count'] == len(new_v) - len(vertices)")
                require(fan['report']['face_coordinates_preserved'] is True, "mesh audit failed: fan['report']['face_coordinates_preserved'] is True")
                require(fan['report']['boundary_edges_preserved'] is True, "mesh audit failed: fan['report']['boundary_edges_preserved'] is True")
                require(fan_topology['face_count'] == raw_topology['face_count'], "mesh audit failed: fan_topology['face_count'] == raw_topology['face_count']")
                require(fan_topology['boundary_edge_count'] == raw_topology['boundary_edge_count'], "mesh audit failed: fan_topology['boundary_edge_count'] == raw_topology['boundary_edge_count']")
                require(not fan['geometry_or_holes_repaired'], "mesh audit failed: not fan['geometry_or_holes_repaired']")
                result.update(fan_file=fan_path.name, fan_sha256=hashlib.sha256(fan_path.read_bytes()).hexdigest(), fan_topology=fan_topology, ordered_triangle_coordinates_exact=True)
            else:
                require(fan['status'] == 'unsupported', "mesh audit failed: fan['status'] == 'unsupported'")
                result['fan_status'] = 'unsupported'
                result['fan_reason'] = fan['reason']
            results.append(result)
    return {'passed': True, 'source_commit': expected_source, 'run_id': expected_run, 'mesh_case_count': len(results), 'fan_obj_count': sum(('fan_file' in r for r in results)), 'ordered_triangles_checked': sum((r['raw_topology']['face_count'] for r in results if 'fan_file' in r)), 'raw_open_mesh_count': sum((not r['raw_topology']['watertight'] for r in results)), 'fan_open_mesh_count': sum((not r['fan_topology']['watertight'] for r in results if 'fan_topology' in r)), 'geometric_accuracy_or_printability_certified': False, 'production_helper_imports': False, 'results': results, 'elapsed_seconds': perf_counter() - started}

def self_test():
    v = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    f = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
    require(topology(v, f)['watertight'], "mesh audit failed: topology(v, f)['watertight']")
    two = np.vstack((v, [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]))
    disconnected_fans = np.array([[0, 1, 2], [0, 4, 5]])
    topo = topology(two, disconnected_fans)
    require(topo['non_manifold_vertex_count'] == 1, "mesh audit failed: topo['non_manifold_vertex_count'] == 1")
    require(topo['boundary_edge_count'] == 6, "mesh audit failed: topo['boundary_edge_count'] == 6")
    require(not topo['watertight'], "mesh audit failed: not topo['watertight']")
    return {'passed': True, 'scope': 'closed tetrahedron and disconnected open vertex fans'}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--expected-source-commit')
    p.add_argument('--expected-run-id', type=int)
    p.add_argument('--self-test', action='store_true')
    a = p.parse_args()
    if a.self_test:
        print(json.dumps(self_test()))
        return
    required = (a.root, a.output, a.expected_source_commit, a.expected_run_id)
    if any((value is None for value in required)):
        p.error('real audit requires root, output, expected source and run')
    result = verify(a.root, a.expected_source_commit, a.expected_run_id)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: value for key, value in result.items() if key != 'results'}, indent=2))
if __name__ == '__main__':
    main()
