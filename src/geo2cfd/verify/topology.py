"""Independent closed-shell topology, circular vertex-link, and per-shell signed volume verifier.

Reconstructs vertex and edge identities strictly from serialized float32 STL coordinates.
Zero runtime imports from geo2cfd production geometry/terrain/fusion/regional modules.
"""
from __future__ import annotations

from dataclasses import dataclass
import pathlib

import numpy as np

from geo2cfd.contracts.audit import (
    AssessmentCategory,
    CheckResult,
    CoverageInfo,
    VerificationStatus,
)
from geo2cfd.verify.stl import BinarySTLData


@dataclass(frozen=True)
class MeshTopology:
    """Reconstructed vertex/face topology from serialized STL float32 bytes."""

    unique_vertices_f64: np.ndarray  # (N_v, 3) float64
    faces: np.ndarray                # (N_t, 3) int64


def reconstruct_mesh_topology(stl: BinarySTLData) -> MeshTopology:
    """Deduplicate vertices by exact canonicalized float32 bit pattern (-0.0 -> +0.0)."""
    n_tris = stl.n_triangles
    if n_tris == 0:
        return MeshTopology(
            unique_vertices_f64=np.empty((0, 3), dtype=np.float64),
            faces=np.empty((0, 3), dtype=np.int64),
        )
    v_all = np.ascontiguousarray(stl.records["vertices"], dtype=np.float32).reshape(-1, 3)
    v_all = np.where(v_all == 0.0, np.float32(0.0), v_all)
    uniq_void, v_inv = np.unique(
        v_all.view(np.dtype((np.void, 12))).ravel(),
        return_inverse=True,
    )
    uniq_f32 = uniq_void.view(np.float32).reshape(-1, 3)
    return MeshTopology(
        unique_vertices_f64=uniq_f32.astype(np.float64),
        faces=v_inv.reshape(n_tris, 3).astype(np.int64),
    )


def count_vertex_link_pinches(faces: np.ndarray, n_verts: int) -> int:
    """Independent circular vertex-link check on EVERY vertex (including degree 3).

    For a closed orientable 2-manifold without pinch vertices, the directed opposite
    edges around every vertex v must form a single simple directed cycle of length deg(v) >= 3.
    """
    if len(faces) == 0 or n_verts == 0:
        return 0
    owner = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    src = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    dst = np.concatenate([faces[:, 2], faces[:, 0], faces[:, 1]])
    order = np.argsort(owner, kind="mergesort")
    owner_s = owner[order]
    src_s = src[order]
    dst_s = dst[order]

    counts = np.bincount(owner_s, minlength=n_verts)
    offsets = np.empty(n_verts + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])

    n_pinch = 0
    for vid in range(n_verts):
        st = int(offsets[vid])
        ed = int(offsets[vid + 1])
        deg = ed - st
        if deg == 0:
            continue
        if deg < 3:
            n_pinch += 1
            continue
        link_map: dict[int, int] = {}
        ok = True
        for k in range(st, ed):
            sk = int(src_s[k])
            dk = int(dst_s[k])
            if sk == dk or sk in link_map:
                ok = False
                break
            link_map[sk] = dk
        if not ok:
            n_pinch += 1
            continue
        start = int(src_s[st])
        curr = start
        steps = 0
        while True:
            nxt = link_map.get(curr)
            if nxt is None:
                steps = -1
                break
            steps += 1
            curr = nxt
            if curr == start or steps > deg:
                break
        if steps != deg:
            n_pinch += 1
    return n_pinch


def compute_connected_shell_volumes(topo: MeshTopology) -> tuple[int, np.ndarray]:
    """Partition triangles into edge-connected shells and compute exact shifted signed volume per shell."""
    faces = topo.faces
    verts = topo.unique_vertices_f64
    n_tris = len(faces)
    if n_tris == 0:
        return 0, np.empty((0,), dtype=np.float64)

    # Disjoint-set union over triangles sharing an undirected edge
    parent = np.arange(n_tris, dtype=np.int64)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    tri_ids = np.repeat(np.arange(n_tris, dtype=np.int64), 3)
    u = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    v = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    # Note: reshape order above puts all e0, then all e1, then all e2; match tri_ids!
    tri_ids = np.tile(np.arange(n_tris, dtype=np.int64), 3)
    emin = np.minimum(u, v).astype(np.uint64)
    emax = np.maximum(u, v).astype(np.uint64)
    ekey = (emin << np.uint64(32)) | emax
    order = np.argsort(ekey, kind="mergesort")
    ekey_s = ekey[order]
    tids_s = tri_ids[order]

    same = ekey_s[1:] == ekey_s[:-1]
    idx_same = np.nonzero(same)[0]
    for idx in idx_same:
        _union(int(tids_s[idx]), int(tids_s[idx + 1]))

    # Flatten roots
    roots = np.array([_find(i) for i in range(n_tris)], dtype=np.int64)
    uniq_roots, comp_ids = np.unique(roots, return_inverse=True)
    n_shells = len(uniq_roots)

    # Compute exact shifted signed volume for each connected shell in float64
    shell_vols = np.zeros(n_shells, dtype=np.float64)
    for cid in range(n_shells):
        mask = comp_ids == cid
        f_sub = faces[mask]
        tri_v = verts[f_sub]  # (K, 3, 3)
        ref = tri_v[0, 0, :]
        rel = tri_v - ref
        v6 = np.einsum("ij,ij->i", rel[:, 0, :], np.cross(rel[:, 1, :], rel[:, 2, :]))
        shell_vols[cid] = float(np.sum(v6) / 6.0)

    return n_shells, shell_vols


def verify_closed_shell_topology(
    stl: BinarySTLData,
    *,
    topo: MeshTopology | None = None,
    check_name: str = "buildings_closed_shell_topology",
) -> tuple[CheckResult, MeshTopology]:
    """Independently verify watertightness, manifoldness, winding, vertex-link pinches, and per-shell volume."""
    if topo is None:
        topo = reconstruct_mesh_topology(stl)

    faces = topo.faces
    n_tris = len(faces)
    n_verts = len(topo.unique_vertices_f64)
    if n_tris == 0:
        return (
            CheckResult(
                check=check_name,
                category=AssessmentCategory.GEOMETRY_VALIDITY,
                status=VerificationStatus.FAIL,
                coverage=CoverageInfo(tested=0, total=0, sampling=False),
                metrics={"triangles": 0},
                findings=("Cannot verify topology on an empty mesh.",),
            ),
            topo,
        )

    f_sorted = np.sort(faces, axis=1)
    n_dup_faces = int(
        n_tris
        - len(np.unique(np.ascontiguousarray(f_sorted).view(np.dtype((np.void, 24))).ravel()))
    )

    u = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    v = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    n_self_edges = int(np.sum(u == v))

    emin = np.minimum(u, v).astype(np.uint64)
    emax = np.maximum(u, v).astype(np.uint64)
    orient = np.where(u < v, np.int8(1), np.int8(-1))
    ekey = (emin << np.uint64(32)) | emax
    order = np.argsort(ekey, kind="mergesort")
    ekey_s = ekey[order]
    orient_s = orient[order]

    is_new = np.empty(len(ekey_s), dtype=bool)
    is_new[0] = True
    is_new[1:] = ekey_s[1:] != ekey_s[:-1]
    starts = np.nonzero(is_new)[0]
    counts = np.diff(np.append(starts, len(ekey_s)))

    n_unique_edges = int(len(starts))
    n_boundary_edges = int(np.sum(counts == 1))
    n_nonmanifold_edges = int(np.sum(counts > 2))
    pair_starts = starts[counts == 2]
    n_winding_mismatch = int(
        np.sum(orient_s[pair_starts].astype(np.int16) + orient_s[pair_starts + 1].astype(np.int16) != 0)
    )

    n_pinch_verts = count_vertex_link_pinches(faces, n_verts)
    n_shells, shell_vols = compute_connected_shell_volumes(topo)
    n_neg_shells = int(np.sum(shell_vols < 0.0))
    n_zero_shells = int(np.sum(np.abs(shell_vols) <= 1e-9))
    total_vol = float(np.sum(shell_vols))
    min_shell_vol = float(shell_vols.min()) if n_shells > 0 else 0.0

    is_watertight = (n_self_edges == 0) and (n_boundary_edges == 0) and (n_nonmanifold_edges == 0)
    is_winding_consistent = is_watertight and (n_winding_mismatch == 0)

    findings: list[str] = []
    if n_dup_faces > 0:
        findings.append(f"Found {n_dup_faces} duplicate faces.")
    if n_self_edges > 0:
        findings.append(f"Found {n_self_edges} self-edges (collapsed vertices).")
    if n_boundary_edges > 0:
        findings.append(f"Mesh is NOT watertight: {n_boundary_edges} open boundary edges (includes T-junctions/cracks).")
    if n_nonmanifold_edges > 0:
        findings.append(f"Found {n_nonmanifold_edges} non-manifold edges (shared by >2 triangles).")
    if n_winding_mismatch > 0:
        findings.append(f"Found {n_winding_mismatch} edges with inconsistent triangle winding.")
    if n_pinch_verts > 0:
        findings.append(f"Found {n_pinch_verts} non-manifold vertex-link pinch vertices.")
    if n_neg_shells > 0:
        findings.append(f"Found {n_neg_shells}/{n_shells} connected shells with negative signed volume (inverted orientation).")
    if n_zero_shells > 0:
        findings.append(f"Found {n_zero_shells}/{n_shells} connected shells with near-zero volume.")

    passed = (
        n_dup_faces == 0
        and is_watertight
        and is_winding_consistent
        and n_pinch_verts == 0
        and n_neg_shells == 0
        and n_zero_shells == 0
        and total_vol > 0.0
    )

    return (
        CheckResult(
            check=check_name,
            category=AssessmentCategory.GEOMETRY_VALIDITY,
            status=VerificationStatus.PASS if passed else VerificationStatus.FAIL,
            coverage=CoverageInfo(tested=n_tris, total=n_tris, sampling=False),
            metrics={
                "triangles": n_tris,
                "unique_vertices": n_verts,
                "unique_undirected_edges": n_unique_edges,
                "duplicate_faces": n_dup_faces,
                "self_edges": n_self_edges,
                "boundary_edges": n_boundary_edges,
                "nonmanifold_edges": n_nonmanifold_edges,
                "winding_mismatch_edges": n_winding_mismatch,
                "vertex_link_pinch_vertices": n_pinch_verts,
                "connected_shells": n_shells,
                "negative_volume_shells": n_neg_shells,
                "zero_volume_shells": n_zero_shells,
                "min_shell_volume_m3": round(min_shell_vol, 6),
                "total_signed_volume_m3": round(total_vol, 6),
                "is_watertight": is_watertight,
                "is_winding_consistent": is_winding_consistent,
            },
            findings=tuple(findings),
        ),
        topo,
    )


def verify_with_trimesh_optional(
    stl_path: pathlib.Path,
    *,
    check_name: str = "buildings_trimesh_crosscheck",
) -> CheckResult:
    """Optional external trimesh cross-check (returns SKIPPED if trimesh is not installed)."""
    try:
        import trimesh
    except ImportError:
        return CheckResult(
            check=check_name,
            category=AssessmentCategory.GEOMETRY_VALIDITY,
            status=VerificationStatus.SKIPPED,
            required_for_full=False,
            coverage=CoverageInfo(tested=0, total=0, sampling=False),
            findings=("Optional dependency `trimesh` is not installed.",),
        )

    tm = trimesh.load(str(stl_path), force="mesh")
    n_faces = int(len(tm.faces))
    comps = tm.split(only_watertight=False)
    is_wt = bool(tm.is_watertight)
    is_wc = bool(tm.is_winding_consistent)
    is_vol = bool(tm.is_volume)
    vol = float(tm.volume)
    passed = is_wt and is_wc and is_vol and vol > 0.0
    findings: list[str] = []
    if not is_wt:
        findings.append("trimesh reports mesh is not watertight.")
    if not is_wc:
        findings.append("trimesh reports inconsistent winding.")
    if not is_vol or vol <= 0.0:
        findings.append(f"trimesh reports invalid/non-positive volume ({vol}).")
    return CheckResult(
        check=check_name,
        category=AssessmentCategory.GEOMETRY_VALIDITY,
        status=VerificationStatus.PASS if passed else VerificationStatus.FAIL,
        required_for_full=False,
        coverage=CoverageInfo(tested=n_faces, total=n_faces, sampling=False),
        metrics={
            "faces": n_faces,
            "vertices": int(len(tm.vertices)),
            "connected_shells": int(len(comps)),
            "is_watertight": is_wt,
            "is_winding_consistent": is_wc,
            "is_volume": is_vol,
            "volume_m3": round(vol, 6),
        },
        findings=tuple(findings),
    )
