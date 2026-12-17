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
    max_triangles_exhaustive: int = 1_000_000,
    max_reported_pairs: int = 20,
    eps: float = 1e-8,
) -> CheckResult:
    """Exhaustive 3D AABB broad-phase (GEOS STRtree XY + vectorized Z) + exact 3D triangle intersection check."""
    import shapely
    from shapely.strtree import STRtree

    faces = topo.faces
    verts = topo.unique_vertices_f64
    n_tris = len(faces)
    if n_tris < 2:
        return CheckResult(
            check=check_name,
            category=AssessmentCategory.GEOMETRY_VALIDITY,
            status=VerificationStatus.PASS,
            coverage=CoverageInfo(tested=n_tris, total=n_tris, sampling=False),
            metrics={"triangles": n_tris, "candidate_aabb_pairs": 0, "intersecting_pairs": 0},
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

    # Exact C++ R-tree broad phase in XY followed by vectorized Z-AABB filter
    xy_boxes = shapely.box(bmin[:, 0], bmin[:, 1], bmax[:, 0], bmax[:, 1])
    tree = STRtree(xy_boxes)
    pairs = tree.query(xy_boxes, predicate="intersects")

    if pairs.shape[1] == 0:
        return CheckResult(
            check=check_name,
            category=AssessmentCategory.GEOMETRY_VALIDITY,
            status=VerificationStatus.PASS,
            coverage=CoverageInfo(tested=n_tris, total=n_tris, sampling=False),
            metrics={"triangles": n_tris, "candidate_aabb_pairs": 0, "intersecting_pairs": 0, "sample_intersecting_pairs": []},
            tolerances={"eps": eps},
        )

    p0 = pairs[0]
    p1 = pairs[1]
    keep = (p0 < p1) & (bmin[p0, 2] <= bmax[p1, 2]) & (bmax[p0, 2] >= bmin[p1, 2])
    c_i = p0[keep]
    c_j = p1[keep]
    candidate_pairs = int(len(c_i))

    # Fast vectorized elimination for non-coplanar adjacent triangles sharing 2 vertices (the ~85% common case!)
    # If two triangles share 2 vertices AND |dot(n1_u, n2_u)| < 1 - 1e-6, they CANNOT intersect except on the shared edge!
    e1 = tri_verts[:, 1, :] - tri_verts[:, 0, :]
    e2 = tri_verts[:, 2, :] - tri_verts[:, 0, :]
    nrm = np.cross(e1, e2)
    nlen = np.linalg.norm(nrm, axis=1, keepdims=True)
    n_u = nrm / np.where(nlen > 1e-12, nlen, 1.0)

    # Count shared vertex IDs vectorized: (K, 3, 1) == (K, 1, 3) -> sum -> (K,)
    fi = faces[c_i]
    fj = faces[c_j]
    n_shared = np.sum(fi[:, :, None] == fj[:, None, :], axis=(1, 2))
    ndot = np.einsum("ij,ij->i", n_u[c_i], n_u[c_j])
    ndot_abs = np.abs(ndot)

    # 1. Skip duplicate faces (n_shared == 3) and valid non-coplanar edge-adjacent pairs
    need_exact = ~((n_shared == 3) | ((n_shared == 2) & (ndot_abs < 1.0 - 1e-6)))

    # 2. Exact vectorized coplanar edge-adjacent test: consistent opposite shared-edge winding
    #    with parallel same-sign normals (dot > 1 - 1e-6) mathematically guarantees opposite half-planes.
    copl2 = need_exact & (n_shared == 2) & (ndot > 1.0 - 1e-6)
    if np.any(copl2):
        idx2 = np.nonzero(copl2)[0]
        a, b = fi[idx2], fj[idx2]
        opp = np.zeros(len(idx2), dtype=bool)
        for k in range(3):
            kn = (k + 1) % 3
            for m in range(3):
                mn = (m + 1) % 3
                opp |= (a[:, k] == b[:, mn]) & (a[:, kn] == b[:, m])
        need_exact[idx2[opp]] = False

    # 3. Exact vectorized half-space separation for 0- and 1-shared-vertex pairs
    for k_sh in (0, 1):
        m_sh = need_exact & (n_shared == k_sh)
        if not np.any(m_sh):
            continue
        idx = np.nonzero(m_sh)[0]
        oi, oj = c_i[idx], c_j[idx]
        d2 = np.einsum("ijk,ik->ij", tri_verts[oj] - tri_verts[oi, 0:1, :], n_u[oi])
        d1 = np.einsum("ijk,ik->ij", tri_verts[oi] - tri_verts[oj, 0:1, :], n_u[oj])
        if k_sh == 0:
            sep = (
                np.all(d2 > eps, axis=1)
                | np.all(d2 < -eps, axis=1)
                | np.all(d1 > eps, axis=1)
                | np.all(d1 < -eps, axis=1)
            )
        else:
            # 2 non-shared vertices strictly on same side of opposite plane => intersection is ONLY {v_shared}
            sep = (
                (np.sum(d2 > eps, axis=1) == 2)
                | (np.sum(d2 < -eps, axis=1) == 2)
                | (np.sum(d1 > eps, axis=1) == 2)
                | (np.sum(d1 < -eps, axis=1) == 2)
            )
        need_exact[idx[sep]] = False

    # 4. Exact vectorized Möller (1997) intersection-line interval test for remaining non-coplanar pairs
    non_copl = need_exact & (ndot_abs < 1.0 - 1e-6)
    if np.any(non_copl):
        idx = np.nonzero(non_copl)[0]
        oi, oj = c_i[idx], c_j[idx]
        ti, tj = tri_verts[oi], tri_verts[oj]
        dir_l = np.cross(n_u[oi], n_u[oj])
        dir_l /= np.maximum(np.linalg.norm(dir_l, axis=1, keepdims=True), 1e-15)
        di = np.einsum("ijk,ik->ij", ti - tj[:, 0:1, :], n_u[oj])
        dj = np.einsum("ijk,ik->ij", tj - ti[:, 0:1, :], n_u[oi])
        pi = np.einsum("ijk,ik->ij", ti, dir_l)
        pj = np.einsum("ijk,ik->ij", tj, dir_l)

        def _plane_cut_interval(p_v: np.ndarray, d_v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            lo = np.full(len(p_v), np.inf, dtype=np.float64)
            hi = np.full(len(p_v), -np.inf, dtype=np.float64)
            on_p = np.abs(d_v) <= eps
            for k in range(3):
                lo = np.where(on_p[:, k], np.minimum(lo, p_v[:, k]), lo)
                hi = np.where(on_p[:, k], np.maximum(hi, p_v[:, k]), hi)
            for a, b in ((0, 1), (1, 2), (2, 0)):
                cross = (d_v[:, a] * d_v[:, b]) < 0.0
                denom = np.where(cross, d_v[:, a] - d_v[:, b], 1.0)
                t = np.where(cross, p_v[:, a] + (p_v[:, b] - p_v[:, a]) * (d_v[:, a] / denom), 0.0)
                lo = np.where(cross, np.minimum(lo, t), lo)
                hi = np.where(cross, np.maximum(hi, t), hi)
            return lo, hi

        loi, hii = _plane_cut_interval(pi, di)
        loj, hij = _plane_cut_interval(pj, dj)
        sh1 = n_shared[idx] == 1
        disj = (hii < loj - eps) | (hij < loi - eps) | (sh1 & ((hii <= loj + eps) | (hij <= loi + eps)))
        need_exact[idx[disj]] = False

    # 5. Exact vectorized 2D Separating Axis Theorem (SAT) for remaining coplanar 0- and 1-shared-vertex pairs
    copl01 = need_exact & (ndot_abs >= 1.0 - 1e-6) & ((n_shared == 0) | (n_shared == 1))
    if np.any(copl01):
        idx = np.nonzero(copl01)[0]
        oi, oj = c_i[idx], c_j[idx]
        ti, tj = tri_verts[oi], tri_verts[oj]
        # Drop dominant normal component per pair to project faithfully into 2D
        drop = np.argmax(np.abs(n_u[oi]), axis=1)
        ax0 = np.where(drop == 0, 1, 0)
        ax1 = np.where(drop == 2, 1, 2)
        rows_ar = np.arange(len(idx))[:, None]
        ai = np.stack([ti[rows_ar, np.arange(3), ax0[:, None]], ti[rows_ar, np.arange(3), ax1[:, None]]], axis=-1)
        bj = np.stack([tj[rows_ar, np.arange(3), ax0[:, None]], tj[rows_ar, np.arange(3), ax1[:, None]]], axis=-1)

        # Ensure both 2D triangles are CCW
        det_a = (ai[:, 1, 0] - ai[:, 0, 0]) * (ai[:, 2, 1] - ai[:, 0, 1]) - (ai[:, 1, 1] - ai[:, 0, 1]) * (ai[:, 2, 0] - ai[:, 0, 0])
        ai = np.where(det_a[:, None, None] < 0.0, ai[:, [0, 2, 1], :], ai)
        det_b = (bj[:, 1, 0] - bj[:, 0, 0]) * (bj[:, 2, 1] - bj[:, 0, 1]) - (bj[:, 1, 1] - bj[:, 0, 1]) * (bj[:, 2, 0] - bj[:, 0, 0])
        bj = np.where(det_b[:, None, None] < 0.0, bj[:, [0, 2, 1], :], bj)

        sh0 = n_shared[idx] == 0
        sh1 = n_shared[idx] == 1
        separated = np.zeros(len(idx), dtype=bool)
        for src_tri, dst_tri in ((ai, bj), (bj, ai)):
            for k in range(3):
                kn = (k + 1) % 3
                ex = src_tri[:, kn, 0] - src_tri[:, k, 0]
                ey = src_tri[:, kn, 1] - src_tri[:, k, 1]
                elen = np.maximum(np.hypot(ex, ey), 1e-15)
                # Signed perpendicular distance of dst_tri's 3 vertices to CCW edge (positive = inside src_tri)
                sd = (ex[:, None] * (dst_tri[:, :, 1] - src_tri[:, k : k + 1, 1]) - ey[:, None] * (dst_tri[:, :, 0] - src_tri[:, k : k + 1, 0])) / elen[:, None]
                # For 0-shared: all 3 strictly outside (< -eps).
                # For 1-shared: 2 vertices strictly outside (< -eps) and 3rd <= +eps => touches ONLY at shared vertex!
                separated |= sh0 & np.all(sd < -eps, axis=1)
                separated |= sh1 & (np.sum(sd < -eps, axis=1) >= 2) & np.all(sd <= eps, axis=1)
        need_exact[idx[separated]] = False

    exact_indices = np.nonzero(need_exact)[0]
    intersecting_pairs = 0
    sample_pairs: list[list[int]] = []

    for pos in exact_indices:
        ti = int(c_i[int(pos)])
        tj = int(c_j[int(pos)])
        if _triangle_pair_intersects_3d(tri_verts[ti], tri_verts[tj], faces[ti], faces[tj], eps=eps):
            intersecting_pairs += 1
            if len(sample_pairs) < max_reported_pairs:
                sample_pairs.append([ti, tj])

    # 5. Strictly nested closed-shell containment check (Van Oosterom & Strackee generalized winding number)
    nested_pairs, sample_nested = _count_nested_shells(
        faces, verts, tri_verts, max_reported_pairs=max_reported_pairs
    )

    passed = (intersecting_pairs == 0) and (nested_pairs == 0)
    findings: list[str] = []
    if intersecting_pairs > 0:
        findings.append(
            f"Detected {intersecting_pairs} self-intersecting triangle pairs "
            f"(first examples: {sample_pairs[:5]})."
        )
    if nested_pairs > 0:
        findings.append(
            f"Detected {nested_pairs} strictly nested closed-shell pair(s) (duplicate interior solid or cavity; "
            f"first examples: {sample_nested[:5]})."
        )

    return CheckResult(
        check=check_name,
        category=AssessmentCategory.GEOMETRY_VALIDITY,
        status=VerificationStatus.PASS if passed else VerificationStatus.FAIL,
        coverage=CoverageInfo(tested=n_tris, total=n_tris, sampling=False),
        metrics={
            "triangles": n_tris,
            "candidate_aabb_pairs": candidate_pairs,
            "exact_pairs_evaluated": int(len(exact_indices)),
            "intersecting_pairs": intersecting_pairs,
            "sample_intersecting_pairs": sample_pairs,
            "nested_shell_pairs": nested_pairs,
            "sample_nested_shell_pairs": sample_nested,
        },
        tolerances={"eps": eps},
        findings=tuple(findings),
    )


def _winding_number_point_in_shell(point: np.ndarray, shell_tris: np.ndarray) -> float:
    """Exact generalized winding number (Van Oosterom & Strackee, 1983); ~1.0 inside, ~0.0 outside."""
    a = shell_tris[:, 0, :] - point
    b = shell_tris[:, 1, :] - point
    c = shell_tris[:, 2, :] - point
    la = np.linalg.norm(a, axis=1)
    lb = np.linalg.norm(b, axis=1)
    lc = np.linalg.norm(c, axis=1)
    num = np.einsum("ij,ij->i", a, np.cross(b, c))
    den = (
        la * lb * lc
        + np.einsum("ij,ij->i", a, b) * lc
        + np.einsum("ij,ij->i", b, c) * la
        + np.einsum("ij,ij->i", c, a) * lb
    )
    solid_angles = 2.0 * np.arctan2(num, den)
    return float(np.sum(solid_angles) / (4.0 * np.pi))


def _count_nested_shells(
    faces: np.ndarray,
    verts: np.ndarray,
    tri_verts: np.ndarray,
    *,
    max_reported_pairs: int = 20,
    eps: float = 1e-6,
) -> tuple[int, list[list[int]]]:
    """Detect closed shells strictly enclosed inside another shell without intersecting faces."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    import shapely
    from shapely.strtree import STRtree

    n_verts = len(verts)
    if len(faces) < 8 or n_verts < 8:
        return 0, []

    rows = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    cols = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    data = np.ones(len(rows), dtype=np.int8)
    adj = coo_matrix((data, (rows, cols)), shape=(n_verts, n_verts))
    n_comp, v_labels = connected_components(adj, directed=False)
    if n_comp < 2:
        return 0, []

    f_labels = v_labels[faces[:, 0]]
    # Compute per-shell 3D AABBs vectorized
    smin = np.full((n_comp, 3), np.inf, dtype=np.float64)
    smax = np.full((n_comp, 3), -np.inf, dtype=np.float64)
    np.minimum.at(smin, v_labels, verts)
    np.maximum.at(smax, v_labels, verts)

    xy_boxes = shapely.box(smin[:, 0] - eps, smin[:, 1] - eps, smax[:, 0] + eps, smax[:, 1] + eps)
    tree = STRtree(xy_boxes)
    pairs = tree.query(xy_boxes, predicate="intersects")
    if pairs.shape[1] == 0:
        return 0, []

    outer_c = pairs[0]
    inner_c = pairs[1]
    cand_mask = (
        (outer_c != inner_c)
        & np.all(smin[outer_c] <= smin[inner_c] + eps, axis=1)
        & np.all(smax[outer_c] >= smax[inner_c] - eps, axis=1)
    )
    if not np.any(cand_mask):
        return 0, []

    # Lazily group triangle indices by shell only when AABB-nested candidates exist
    order = np.argsort(f_labels, kind="mergesort")
    f_sorted = f_labels[order]
    split_pts = np.searchsorted(f_sorted, np.arange(n_comp + 1))

    nested_count = 0
    sample_nested: list[list[int]] = []
    seen_unordered: set[tuple[int, int]] = set()
    for o_id_i, i_id_i in zip(outer_c[cand_mask].tolist(), inner_c[cand_mask].tolist()):
        uk = (min(o_id_i, i_id_i), max(o_id_i, i_id_i))
        if uk in seen_unordered:
            continue
        o_tris = tri_verts[order[split_pts[o_id_i] : split_pts[o_id_i + 1]]]
        i_tris = tri_verts[order[split_pts[i_id_i] : split_pts[i_id_i + 1]]]
        if len(o_tris) < 4 or len(i_tris) < 4:
            continue
        # Test up to 3 triangle centroids of inner shell (skip points lying directly on an outer triangle plane)
        is_inside = False
        for t_idx in range(min(3, len(i_tris))):
            pt = i_tris[t_idx].mean(axis=0)
            w = _winding_number_point_in_shell(pt, o_tris)
            if abs(w) > 0.5:
                is_inside = True
                break
        if is_inside:
            seen_unordered.add(uk)
            nested_count += 1
            if len(sample_nested) < max_reported_pairs:
                sample_nested.append([int(o_id_i), int(i_id_i)])
    return nested_count, sample_nested
