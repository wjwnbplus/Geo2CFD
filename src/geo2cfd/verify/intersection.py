"""Independent 3D triangle-triangle self-intersection verifier.

Closed, consistently oriented, manifold shells can STILL self-intersect (e.g., two
overlapping closed boxes in a single STL, or folded adjacent triangles). This module
uses an independent 3D AABB sweep-and-prune broad phase followed by exact adjacency-aware
3D triangle-triangle intersection predicates in float64.

Zero runtime imports from geo2cfd production geometry/terrain/fusion/regional modules.
"""
from __future__ import annotations

import numpy as np

from geo2cfd.contracts.audit import (
    AssessmentCategory,
    CheckResult,
    CoverageInfo,
    VerificationStatus,
)
from geo2cfd.verify.topology import MeshTopology


def _orient2d(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def _point_in_tri_2d(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray, eps: float = 1e-10) -> bool:
    o1 = _orient2d(a, b, p)
    o2 = _orient2d(b, c, p)
    o3 = _orient2d(c, a, p)
    has_neg = (o1 < -eps) or (o2 < -eps) or (o3 < -eps)
    has_pos = (o1 > eps) or (o2 > eps) or (o3 > eps)
    return not (has_neg and has_pos)


def _point_strictly_in_tri_2d(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray, eps: float = 1e-10) -> bool:
    o1 = _orient2d(a, b, p)
    o2 = _orient2d(b, c, p)
    o3 = _orient2d(c, a, p)
    return (o1 > eps and o2 > eps and o3 > eps) or (o1 < -eps and o2 < -eps and o3 < -eps)


def _segments_intersect_2d(
    p0: np.ndarray,
    p1: np.ndarray,
    q0: np.ndarray,
    q1: np.ndarray,
    eps: float = 1e-10,
    strict_proper: bool = False,
) -> bool:
    d1 = _orient2d(q0, q1, p0)
    d2 = _orient2d(q0, q1, p1)
    d3 = _orient2d(p0, p1, q0)
    d4 = _orient2d(p0, p1, q1)

    if strict_proper:
        return ((d1 > eps and d2 < -eps) or (d1 < -eps and d2 > eps)) and (
            (d3 > eps and d4 < -eps) or (d3 < -eps and d4 > eps)
        )

    if ((d1 > eps and d2 < -eps) or (d1 < -eps and d2 > eps)) and (
        (d3 > eps and d4 < -eps) or (d3 < -eps and d4 > eps)
    ):
        return True

    def _on_seg(a: np.ndarray, b: np.ndarray, pt: np.ndarray) -> bool:
        return (
            min(a[0], b[0]) - eps <= pt[0] <= max(a[0], b[0]) + eps
            and min(a[1], b[1]) - eps <= pt[1] <= max(a[1], b[1]) + eps
        )

    if abs(d1) <= eps and _on_seg(q0, q1, p0):
        return True
    if abs(d2) <= eps and _on_seg(q0, q1, p1):
        return True
    if abs(d3) <= eps and _on_seg(p0, p1, q0):
        return True
    if abs(d4) <= eps and _on_seg(p0, p1, q1):
        return True
    return False


def _project_dominant_2d(n: np.ndarray, pts: np.ndarray) -> np.ndarray:
    drop = int(np.argmax(np.abs(n)))
    keep = [i for i in (0, 1, 2) if i != drop]
    return pts[:, keep]


def _coplanar_tris_intersect(
    t1: np.ndarray,
    t2: np.ndarray,
    normal: np.ndarray,
    eps: float = 1e-9,
) -> bool:
    p = _project_dominant_2d(normal, t1)
    q = _project_dominant_2d(normal, t2)
    for i in range(3):
        p0, p1 = p[i], p[(i + 1) % 3]
        for j in range(3):
            q0, q1 = q[j], q[(j + 1) % 3]
            if _segments_intersect_2d(p0, p1, q0, q1, eps=eps, strict_proper=False):
                return True
    if _point_in_tri_2d(p[0], q[0], q[1], q[2], eps=eps):
        return True
    if _point_in_tri_2d(q[0], p[0], p[1], p[2], eps=eps):
        return True
    return False


def _segment_intersects_triangle_3d(
    s0: np.ndarray,
    s1: np.ndarray,
    tri: np.ndarray,
    eps: float = 1e-9,
    exclude_endpoints: bool = False,
) -> bool:
    """Möller-Trumbore segment-vs-triangle intersection in float64."""
    d = s1 - s0
    e1 = tri[1] - tri[0]
    e2 = tri[2] - tri[0]
    pvec = np.cross(d, e2)
    det = float(np.dot(e1, pvec))

    if abs(det) <= 1e-12:
        # Segment parallel to triangle plane: check if coplanar
        n = np.cross(e1, e2)
        n_norm = float(np.linalg.norm(n))
        if n_norm <= 1e-12:
            return False
        dist = abs(float(np.dot(s0 - tri[0], n))) / n_norm
        if dist > eps:
            return False
        proj = _project_dominant_2d(n, np.vstack([tri, s0[None, :], s1[None, :]]))
        a, b, c, p0, p1 = proj[0], proj[1], proj[2], proj[3], proj[4]
        if exclude_endpoints:
            # Check strict proper edge crossing or interior midpoint
            mid = 0.5 * (p0 + p1)
            if _point_strictly_in_tri_2d(mid, a, b, c, eps=eps):
                return True
            for e_a, e_b in ((a, b), (b, c), (c, a)):
                if _segments_intersect_2d(p0, p1, e_a, e_b, eps=eps, strict_proper=True):
                    return True
            return False
        if _point_in_tri_2d(p0, a, b, c, eps=eps) or _point_in_tri_2d(p1, a, b, c, eps=eps):
            return True
        for e_a, e_b in ((a, b), (b, c), (c, a)):
            if _segments_intersect_2d(p0, p1, e_a, e_b, eps=eps, strict_proper=False):
                return True
        return False

    inv_det = 1.0 / det
    tvec = s0 - tri[0]
    u = float(np.dot(tvec, pvec)) * inv_det
    if u < -eps or u > 1.0 + eps:
        return False
    qvec = np.cross(tvec, e1)
    v = float(np.dot(d, qvec)) * inv_det
    if v < -eps or (u + v) > 1.0 + eps:
        return False
    t = float(np.dot(e2, qvec)) * inv_det
    if exclude_endpoints:
        return (eps < t < 1.0 - eps)
    return (-eps <= t <= 1.0 + eps)


def _triangle_pair_intersects_3d(
    t1: np.ndarray,
    t2: np.ndarray,
    f1: np.ndarray,
    f2: np.ndarray,
    eps: float = 1e-8,
) -> bool:
    """Exact adjacency-aware 3D triangle-triangle intersection test."""
    s1 = (int(f1[0]), int(f1[1]), int(f1[2]))
    s2 = (int(f2[0]), int(f2[1]), int(f2[2]))
    shared = [v for v in s1 if v in s2]
    n_shared = len(shared)

    if n_shared == 3:
        # Duplicate face — handled separately by topology; not counted as distinct intersection here
        return False

    n1 = np.cross(t1[1] - t1[0], t1[2] - t1[0])
    n1_len = float(np.linalg.norm(n1))
    n2 = np.cross(t2[1] - t2[0], t2[2] - t2[0])
    n2_len = float(np.linalg.norm(n2))
    if n1_len <= 1e-12 or n2_len <= 1e-12:
        return False
    n1_u = n1 / n1_len
    n2_u = n2 / n2_len

    if n_shared == 2:
        # Adjacent across a shared edge: illegal ONLY if coplanar and folded onto the same side!
        if abs(float(np.dot(n1_u, n2_u))) < 1.0 - 1e-6:
            return False
        # Find the two shared vertices and the two opposite vertices
        i_opp1 = [k for k in range(3) if int(f1[k]) not in shared][0]
        i_opp2 = [k for k in range(3) if int(f2[k]) not in shared][0]
        sh_pts = [t1[k] for k in range(3) if int(f1[k]) in shared]
        p_a, p_b = sh_pts[0], sh_pts[1]
        c1, c2 = t1[i_opp1], t2[i_opp2]
        # Project to 2D on common plane and check orientation relative to shared edge
        proj = _project_dominant_2d(n1_u, np.vstack([p_a, p_b, c1, c2]))
        o1 = _orient2d(proj[0], proj[1], proj[2])
        o2 = _orient2d(proj[0], proj[1], proj[3])
        return (o1 * o2) > (eps * eps)

    if n_shared == 1:
        # Share a single vertex v_s: check if opposite edge of one intersects the other,
        # OR if coplanar and wedges strictly overlap.
        vs = shared[0]
        opp1 = [t1[k] for k in range(3) if int(f1[k]) != vs]
        opp2 = [t2[k] for k in range(3) if int(f2[k]) != vs]
        if _segment_intersects_triangle_3d(opp1[0], opp1[1], t2, eps=eps, exclude_endpoints=False):
            return True
        if _segment_intersects_triangle_3d(opp2[0], opp2[1], t1, eps=eps, exclude_endpoints=False):
            return True
        # Also check coplanar interior wedge overlap (e.g., one triangle lies strictly inside the other)
        if abs(float(np.dot(n1_u, n2_u))) >= 1.0 - 1e-6:
            # Check if centroids lie inside each other
            c1 = t1.mean(axis=0)
            c2 = t2.mean(axis=0)
            proj = _project_dominant_2d(n1_u, np.vstack([t1, t2, c1[None, :], c2[None, :]]))
            if _point_strictly_in_tri_2d(proj[6], proj[3], proj[4], proj[5], eps=eps):
                return True
            if _point_strictly_in_tri_2d(proj[7], proj[0], proj[1], proj[2], eps=eps):
                return True
        return False

    # Disjoint triangles (0 shared vertices): Möller plane-sign test + exact check
    d2 = np.dot(t2 - t1[0], n1_u)
    if (d2[0] > eps and d2[1] > eps and d2[2] > eps) or (d2[0] < -eps and d2[1] < -eps and d2[2] < -eps):
        return False

    d1 = np.dot(t1 - t2[0], n2_u)
    if (d1[0] > eps and d1[1] > eps and d1[2] > eps) or (d1[0] < -eps and d1[1] < -eps and d1[2] < -eps):
        return False

    # Coplanar case
    if np.all(np.abs(d2) <= eps) and np.all(np.abs(d1) <= eps):
        return _coplanar_tris_intersect(t1, t2, n1_u, eps=eps)

    # Non-coplanar: check if any edge of T1 intersects T2 or any edge of T2 intersects T1
    for k in range(3):
        if _segment_intersects_triangle_3d(t1[k], t1[(k + 1) % 3], t2, eps=eps, exclude_endpoints=False):
            return True
    for k in range(3):
        if _segment_intersects_triangle_3d(t2[k], t2[(k + 1) % 3], t1, eps=eps, exclude_endpoints=False):
            return True
    return False


def verify_self_intersections(
    topo: MeshTopology,
    *,
    check_name: str = "buildings_self_intersection",
    max_triangles_exhaustive: int = 250_000,
    max_reported_pairs: int = 20,
    eps: float = 1e-8,
) -> CheckResult:
    """Exhaustive 3D AABB sweep-and-prune + exact adjacency-aware triangle intersection check."""
    faces = topo.faces
    verts = topo.unique_vertices_f64
    n_tris = len(faces)
    if n_tris < 2:
        return CheckResult(
            check=check_name,
            category=AssessmentCategory.GEOMETRY_VALIDITY,
            status=VerificationStatus.PASS,
            coverage=CoverageInfo(tested=n_tris, total=n_tris, sampling=False),
            metrics={"triangles": n_tris, "candidate_pairs": 0, "intersecting_pairs": 0},
        )

    if n_tris > max_triangles_exhaustive:
        return CheckResult(
            check=check_name,
            category=AssessmentCategory.GEOMETRY_VALIDITY,
            status=VerificationStatus.SKIPPED,
            required_for_full=True,
            coverage=CoverageInfo(tested=0, total=n_tris, sampling=True),
            metrics={"triangles": n_tris, "max_triangles_exhaustive": max_triangles_exhaustive},
            findings=(
                f"Self-intersection check skipped because triangle count ({n_tris}) exceeds "
                f"configured exhaustive limit ({max_triangles_exhaustive}).",
            ),
        )

    tri_verts = verts[faces]  # (N_t, 3, 3)
    bmin = tri_verts.min(axis=1) - eps
    bmax = tri_verts.max(axis=1) + eps

    # Choose widest span axis for sweep-and-prune
    spans = bmax.max(axis=0) - bmin.min(axis=0)
    axis = int(np.argmax(spans))
    other = [a for a in (0, 1, 2) if a != axis]
    a1, a2 = other[0], other[1]

    order = np.argsort(bmin[:, axis], kind="mergesort")
    s_min0 = bmin[order, axis]
    s_max0 = bmax[order, axis]
    s_min1 = bmin[order, a1]
    s_max1 = bmax[order, a1]
    s_min2 = bmin[order, a2]
    s_max2 = bmax[order, a2]

    candidate_pairs = 0
    intersecting_pairs = 0
    sample_pairs: list[list[int]] = []

    for i_pos in range(n_tris - 1):
        max0_i = s_max0[i_pos]
        # Binary search right end of active interval on primary axis
        hi = int(np.searchsorted(s_min0, max0_i, side="right"))
        if hi <= i_pos + 1:
            continue

        # Vectorized filter on the other 2 axes
        j_slice = slice(i_pos + 1, hi)
        mask = (
            (s_min1[j_slice] <= s_max1[i_pos])
            & (s_max1[j_slice] >= s_min1[i_pos])
            & (s_min2[j_slice] <= s_max2[i_pos])
            & (s_max2[j_slice] >= s_min2[i_pos])
        )
        hits = np.nonzero(mask)[0]
        if len(hits) == 0:
            continue

        ti = int(order[i_pos])
        t1 = tri_verts[ti]
        f1 = faces[ti]
        for off in hits:
            tj = int(order[i_pos + 1 + int(off)])
            candidate_pairs += 1
            if _triangle_pair_intersects_3d(t1, tri_verts[tj], f1, faces[tj], eps=eps):
                intersecting_pairs += 1
                if len(sample_pairs) < max_reported_pairs:
                    sample_pairs.append([min(ti, tj), max(ti, tj)])

    passed = intersecting_pairs == 0
    findings: list[str] = []
    if intersecting_pairs > 0:
        findings.append(
            f"Detected {intersecting_pairs} self-intersecting triangle pairs "
            f"(first examples: {sample_pairs[:5]})."
        )

    return CheckResult(
        check=check_name,
        category=AssessmentCategory.GEOMETRY_VALIDITY,
        status=VerificationStatus.PASS if passed else VerificationStatus.FAIL,
        coverage=CoverageInfo(tested=n_tris, total=n_tris, sampling=False),
        metrics={
            "triangles": n_tris,
            "candidate_aabb_pairs": candidate_pairs,
            "intersecting_pairs": intersecting_pairs,
            "sample_intersecting_pairs": sample_pairs,
        },
        tolerances={"eps": eps},
        findings=tuple(findings),
    )
