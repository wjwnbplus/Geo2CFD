"""Independent exact piecewise-linear above-ground feature verifier.

Splits EVERY OBJ feature line segment at EVERY terrain triangle boundary crossing using
exact 2D Cyrus-Beck clipping against the delivered ``terrain.stl`` triangles. Within each
triangle piece, clearance ``c(t) = z_seg(t) - z_terrain(x(t), y(t))`` is strictly linear,
so both minimum clearance and underground length are solved analytically with zero sampling
error (eliminating Astra audit §6.1's 7-sample ridge-penetration false negative).

Zero runtime imports from geo2cfd production geometry/terrain/fusion/regional modules.
"""
from __future__ import annotations

import math
import pathlib

import numpy as np

from geo2cfd.constants import DEFAULT_FEATURE_CLEARANCE_TOL_M
from geo2cfd.contracts.audit import (
    AssessmentCategory,
    CheckResult,
    CoverageInfo,
    VerificationStatus,
)
from geo2cfd.verify.stl import BinarySTLData
from geo2cfd.verify.terrain import DeliveredTerrainMesh


def _point_to_triangle_dist_sq(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Exact squared Euclidean distance from 3D point ``p`` to triangle ``(a, b, c)`` (Ericson §5.1.5)."""
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = float(np.dot(ab, ap))
    d2 = float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        return float(np.dot(ap, ap))
    bp = p - b
    d3 = float(np.dot(ab, bp))
    d4 = float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        return float(np.dot(bp, bp))
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        q = a + v * ab
        diff = p - q
        return float(np.dot(diff, diff))
    cp = p - c
    d5 = float(np.dot(ab, cp))
    d6 = float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        return float(np.dot(cp, cp))
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        q = a + w * ac
        diff = p - q
        return float(np.dot(diff, diff))
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        q = b + w * (c - b)
        diff = p - q
        return float(np.dot(diff, diff))
    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    q = a + ab * v + ac * w
    diff = p - q
    return float(np.dot(diff, diff))


def _count_detached_feature_vertices(
    v_arr: np.ndarray,
    buildings_stl: BinarySTLData,
    tol_m: float = 0.02,
) -> int:
    """Count OBJ feature vertices that do NOT lie within ``tol_m`` of delivered ``buildings.stl``."""
    if len(v_arr) == 0 or buildings_stl.n_triangles == 0:
        return len(v_arr)

    b_verts = np.asarray(buildings_stl.records["vertices"], dtype=np.float64)  # (N_t, 3, 3)
    flat_v = b_verts.reshape(-1, 3)

    # Fast path: exact quantized XY pole lookup (covers >99% of roof/vertical-edge clipped vertices)
    xy_zbounds: dict[tuple[int, int], list[float]] = {}
    qxs = np.round(flat_v[:, 0] * 64.0).astype(np.int64)
    qys = np.round(flat_v[:, 1] * 64.0).astype(np.int64)
    zs = flat_v[:, 2]
    for qx, qy, z in zip(qxs.tolist(), qys.tolist(), zs.tolist()):
        k = (qx, qy)
        prev = xy_zbounds.get(k)
        if prev is None:
            xy_zbounds[k] = [z, z]
        else:
            if z < prev[0]:
                prev[0] = z
            if z > prev[1]:
                prev[1] = z

    unmatched_idx: list[int] = []
    for idx in range(len(v_arr)):
        vx, vy, vz = float(v_arr[idx, 0]), float(v_arr[idx, 1]), float(v_arr[idx, 2])
        if not (math.isfinite(vx) and math.isfinite(vy) and math.isfinite(vz)):
            continue
        k = (int(round(vx * 64.0)), int(round(vy * 64.0)))
        zb = xy_zbounds.get(k)
        if zb is not None and (zb[0] - tol_m) <= vz <= (zb[1] + tol_m):
            continue
        unmatched_idx.append(idx)

    if not unmatched_idx:
        return 0

    # Exact fallback via STRtree over building triangle 2D AABBs + exact 3D point-to-triangle distance
    from shapely import box as shp_box
    from shapely.strtree import STRtree

    t_xmin = b_verts[:, :, 0].min(axis=1)
    t_xmax = b_verts[:, :, 0].max(axis=1)
    t_ymin = b_verts[:, :, 1].min(axis=1)
    t_ymax = b_verts[:, :, 1].max(axis=1)
    t_zmin = b_verts[:, :, 2].min(axis=1)
    t_zmax = b_verts[:, :, 2].max(axis=1)
    tree = STRtree(shp_box(t_xmin - tol_m, t_ymin - tol_m, t_xmax + tol_m, t_ymax + tol_m))
    tol_sq = tol_m * tol_m

    detached = 0
    for idx in unmatched_idx:
        p = v_arr[idx]
        cands = tree.query(shp_box(p[0], p[1], p[0], p[1]), predicate="intersects")
        hit = False
        for tid_i in cands:
            tid = int(tid_i)
            if p[2] < t_zmin[tid] - tol_m or p[2] > t_zmax[tid] + tol_m:
                continue
            if _point_to_triangle_dist_sq(p, b_verts[tid, 0], b_verts[tid, 1], b_verts[tid, 2]) <= tol_sq:
                hit = True
                break
        if not hit:
            detached += 1
    return detached


def _clip_segment_to_triangle_2d(
    p0x: float,
    p0y: float,
    dx: float,
    dy: float,
    tri_xy: np.ndarray,
    eps: float = 1e-12,
) -> tuple[float, float] | None:
    """Exact Cyrus-Beck clipping of 2D segment P(t) = P0 + t*D, t in [0, 1], against CCW triangle."""
    t_enter = 0.0
    t_exit = 1.0

    for k in range(3):
        ax = float(tri_xy[k, 0])
        ay = float(tri_xy[k, 1])
        bx = float(tri_xy[(k + 1) % 3, 0])
        by = float(tri_xy[(k + 1) % 3, 1])

        ex = bx - ax
        ey = by - ay
        # Inside condition for CCW triangle: ex*(py - ay) - ey*(px - ax) >= 0
        # Let s(t) = s0 + t * ds >= 0
        s0 = ex * (p0y - ay) - ey * (p0x - ax)
        ds = ex * dy - ey * dx

        if abs(ds) <= 1e-15:
            if s0 < -eps:
                return None
            continue

        t_hit = -s0 / ds
        if ds > 0.0:
            # Entering the half-plane as t increases
            if t_hit > t_enter:
                t_enter = t_hit
        else:
            # Leaving the half-plane as t increases
            if t_hit < t_exit:
                t_exit = t_hit

        if t_enter > t_exit + eps:
            return None

    t0 = max(0.0, min(1.0, t_enter))
    t1 = max(0.0, min(1.0, t_exit))
    if t1 < t0 - eps:
        return None
    if t1 < t0:
        t1 = t0
    return (t0, t1)


def _merge_1d_intervals(intervals: list[tuple[float, float]], eps: float = 1e-7) -> list[tuple[float, float]]:
    if not intervals:
        return []
    iv = sorted(intervals)
    merged: list[tuple[float, float]] = [iv[0]]
    for a, b in iv[1:]:
        pa, pb = merged[-1]
        if a <= pb + eps:
            if b > pb:
                merged[-1] = (pa, b)
        else:
            merged.append((a, b))
    return merged


def _analytic_negative_fraction(c0: float, c1: float, threshold: float) -> float:
    """Exact fraction in [0, 1] of linear function c(u) = (1-u)*c0 + u*c1 where c(u) < threshold."""
    b0 = c0 < threshold
    b1 = c1 < threshold
    if b0 and b1:
        return 1.0
    if not b0 and not b1:
        return 0.0
    denom = c1 - c0
    if abs(denom) <= 1e-15:
        return 1.0 if (0.5 * (c0 + c1) < threshold) else 0.0
    u_star = (threshold - c0) / denom
    u_star = max(0.0, min(1.0, u_star))
    return u_star if b0 else (1.0 - u_star)


def eval_segment_clearance_exact(
    p0: np.ndarray,
    p1: np.ndarray,
    terrain_mesh: DeliveredTerrainMesh,
    clearance_tol_m: float = DEFAULT_FEATURE_CLEARANCE_TOL_M,
) -> tuple[float, float, float, float]:
    """Evaluate exact piecewise-linear clearance of a 3D segment against ``terrain_mesh``.

    Returns
    -------
    seg_len_m, min_clearance_m, underground_len_m, uncovered_len_m
    """
    d = p1 - p0
    seg_len = float(np.linalg.norm(d))
    if seg_len <= 1e-12:
        z_t, _ = terrain_mesh.eval_point(float(p0[0]), float(p0[1]))
        if z_t is None:
            return 0.0, float("nan"), 0.0, 0.0
        return 0.0, float(p0[2] - z_t), 0.0, 0.0

    horiz_len = math.hypot(float(d[0]), float(d[1]))
    threshold = -abs(clearance_tol_m)

    # Purely vertical segment
    if horiz_len <= 1e-10:
        z_t, _ = terrain_mesh.eval_point(float(p0[0]), float(p0[1]))
        if z_t is None:
            return seg_len, float("nan"), 0.0, seg_len
        c0 = float(p0[2] - z_t)
        c1 = float(p1[2] - z_t)
        frac_ug = _analytic_negative_fraction(c0, c1, threshold)
        return seg_len, min(c0, c1), frac_ug * seg_len, 0.0

    xmin = min(float(p0[0]), float(p1[0]))
    xmax = max(float(p0[0]), float(p1[0]))
    ymin = min(float(p0[1]), float(p1[1]))
    ymax = max(float(p0[1]), float(p1[1]))
    cands = terrain_mesh.query_bbox(xmin, ymin, xmax, ymax)
    if len(cands) == 0:
        return seg_len, float("nan"), 0.0, seg_len

    p0x, p0y, p0z = float(p0[0]), float(p0[1]), float(p0[2])
    dx, dy, dz = float(d[0]), float(d[1]), float(d[2])

    min_clr = float("inf")
    covered_pieces: list[tuple[float, float]] = []
    ug_intervals: list[tuple[float, float]] = []

    for tid_i in cands:
        tid = int(tid_i)
        tv = terrain_mesh.verts[tid]
        clipped = _clip_segment_to_triangle_2d(p0x, p0y, dx, dy, tv[:, :2])
        if clipped is None:
            continue
        t0, t1 = clipped
        # Evaluate exact clearance at both endpoints of this linear piece
        x_a, y_a, z_a = p0x + t0 * dx, p0y + t0 * dy, p0z + t0 * dz
        x_b, y_b, z_b = p0x + t1 * dx, p0y + t1 * dy, p0z + t1 * dz
        c0 = z_a - terrain_mesh.eval_plane(tid, x_a, y_a)
        c1 = z_b - terrain_mesh.eval_plane(tid, x_b, y_b)

        if c0 < min_clr:
            min_clr = c0
        if c1 < min_clr:
            min_clr = c1

        if t1 > t0 + 1e-12:
            covered_pieces.append((t0, t1))
            b0 = c0 < threshold
            b1 = c1 < threshold
            if b0 and b1:
                ug_intervals.append((t0, t1))
            elif b0 or b1:
                denom = c1 - c0
                if abs(denom) > 1e-15:
                    u_star = max(0.0, min(1.0, (threshold - c0) / denom))
                    t_star = t0 + u_star * (t1 - t0)
                    if b0:
                        ug_intervals.append((t0, t_star))
                    else:
                        ug_intervals.append((t_star, t1))

    # Merge intervals to avoid double-counting shared triangle edges!
    merged_cov = _merge_1d_intervals(covered_pieces)
    cov_frac = sum(b - a for a, b in merged_cov)
    uncovered_len = max(0.0, 1.0 - cov_frac) * seg_len

    merged_ug = _merge_1d_intervals(ug_intervals)
    ug_len = sum(b - a for a, b in merged_ug) * seg_len

    if min_clr == float("inf"):
        return seg_len, float("nan"), 0.0, seg_len
    return seg_len, min_clr, ug_len, uncovered_len


def parse_obj_lines(obj_path: pathlib.Path) -> tuple[np.ndarray, np.ndarray, int]:
    """Parse OBJ vertex (`v`) and line (`l`) records independently."""
    verts: list[tuple[float, float, float]] = []
    edges: list[tuple[int, int]] = []
    n_parse_errors = 0

    with obj_path.open("r", encoding="ascii", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("v "):
                parts = line.split()
                if len(parts) < 4:
                    n_parse_errors += 1
                    continue
                try:
                    verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
                except ValueError:
                    n_parse_errors += 1
            elif line.startswith("l "):
                parts = line.split()[1:]
                if len(parts) < 2:
                    n_parse_errors += 1
                    continue
                try:
                    idxs = [int(tok.split("/")[0]) for tok in parts]
                except ValueError:
                    n_parse_errors += 1
                    continue
                for k in range(len(idxs) - 1):
                    edges.append((idxs[k] - 1, idxs[k + 1] - 1))

    v_arr = np.asarray(verts, dtype=np.float64) if verts else np.empty((0, 3), dtype=np.float64)
    e_arr = np.asarray(edges, dtype=np.int64) if edges else np.empty((0, 2), dtype=np.int64)
    return v_arr, e_arr, n_parse_errors


def verify_above_ground_features(
    obj_path: pathlib.Path,
    terrain_mesh: DeliveredTerrainMesh,
    *,
    buildings_stl: BinarySTLData | None = None,
    expected_segments: int | None = None,
    clearance_tol_m: float = DEFAULT_FEATURE_CLEARANCE_TOL_M,
    min_segment_len_m: float = 0.0,
    perimeter_bounds_xy: tuple[float, float, float, float] | None = None,
    building_attach_tol_m: float = 0.02,
    check_name: str = "above_ground_features_exact",
) -> CheckResult:
    """Independently verify OBJ feature edges lie strictly above the delivered terrain."""
    if not obj_path.exists():
        return CheckResult(
            check=check_name,
            category=AssessmentCategory.GEOMETRY_VALIDITY,
            status=VerificationStatus.FAIL,
            coverage=CoverageInfo(tested=0, total=0, sampling=False),
            findings=(f"Feature OBJ file not found: {obj_path}",),
        )

    v_arr, e_arr, n_parse_errors = parse_obj_lines(obj_path)
    n_verts = len(v_arr)
    n_segs = len(e_arr)

    n_nan = int(np.sum(~np.isfinite(v_arr).all(axis=1))) if n_verts > 0 else 0
    invalid_idx_mask = (
        (e_arr[:, 0] < 0) | (e_arr[:, 0] >= n_verts) | (e_arr[:, 1] < 0) | (e_arr[:, 1] >= n_verts)
        if n_segs > 0
        else np.empty((0,), dtype=bool)
    )
    n_invalid_indices = int(np.sum(invalid_idx_mask))

    n_perim_viol = 0
    if perimeter_bounds_xy is not None and n_verts > 0:
        px0, py0, px1, py1 = perimeter_bounds_xy
        n_perim_viol = int(
            np.sum(
                (v_arr[:, 0] < px0 - 1e-3)
                | (v_arr[:, 0] > px1 + 1e-3)
                | (v_arr[:, 1] < py0 - 1e-3)
                | (v_arr[:, 1] > py1 + 1e-3)
            )
        )

    total_len = 0.0
    underground_len = 0.0
    uncovered_len = 0.0
    min_clearance = float("inf")
    min_seg_len = float("inf")
    n_short_viol = 0
    n_underground_segs = 0
    n_oob_segs = 0

    for i in range(n_segs):
        if invalid_idx_mask[i]:
            continue
        p0 = v_arr[e_arr[i, 0]]
        p1 = v_arr[e_arr[i, 1]]
        if not (np.all(np.isfinite(p0)) and np.all(np.isfinite(p1))):
            continue
        seg_len, seg_min_clr, seg_ug_len, seg_oob_len = eval_segment_clearance_exact(
            p0, p1, terrain_mesh, clearance_tol_m=clearance_tol_m
        )
        total_len += seg_len
        if seg_len < min_seg_len:
            min_seg_len = seg_len
        if min_segment_len_m > 0.0 and seg_len < min_segment_len_m - 1e-4:
            n_short_viol += 1
        if seg_oob_len > 1e-4 or not np.isfinite(seg_min_clr):
            n_oob_segs += 1
            uncovered_len += seg_oob_len
        if np.isfinite(seg_min_clr):
            if seg_min_clr < min_clearance:
                min_clearance = seg_min_clr
            if seg_ug_len > 1e-9 or seg_min_clr < -abs(clearance_tol_m):
                n_underground_segs += 1
                underground_len += seg_ug_len

    n_detached_verts = 0
    if buildings_stl is not None and n_verts > 0:
        n_detached_verts = _count_detached_feature_vertices(v_arr, buildings_stl, tol_m=building_attach_tol_m)

    seg_count_mismatch = (expected_segments is not None) and (n_segs != int(expected_segments))

    findings: list[str] = []
    if n_parse_errors > 0:
        findings.append(f"OBJ parser encountered {n_parse_errors} malformed records.")
    if n_nan > 0:
        findings.append(f"Feature OBJ contains {n_nan} NaN/Inf vertices.")
    if n_invalid_indices > 0:
        findings.append(f"Feature OBJ contains {n_invalid_indices} out-of-range vertex indices.")
    if seg_count_mismatch:
        findings.append(
            f"Feature OBJ segment count ({n_segs}) disagrees with manifest declared count ({expected_segments})."
        )
    if n_detached_verts > 0:
        findings.append(
            f"{n_detached_verts} feature OBJ vertices are detached from delivered buildings.stl (> {building_attach_tol_m} m)."
        )
    if n_oob_segs > 0:
        findings.append(f"{n_oob_segs} feature segments extend outside the delivered terrain ({uncovered_len:.4f} m).")
    if n_underground_segs > 0 or underground_len > 1e-6 or (np.isfinite(min_clearance) and min_clearance < -abs(clearance_tol_m)):
        findings.append(
            f"{n_underground_segs} feature segments penetrate delivered terrain "
            f"(underground_length={underground_len:.5f} m, min_clearance={min_clearance:.5f} m)."
        )
    if n_short_viol > 0:
        findings.append(f"{n_short_viol} feature segments are shorter than {min_segment_len_m} m.")
    if n_perim_viol > 0:
        findings.append(f"{n_perim_viol} feature vertices violate perimeter clearance bounds.")

    passed = (
        n_parse_errors == 0
        and n_nan == 0
        and n_invalid_indices == 0
        and not seg_count_mismatch
        and n_detached_verts == 0
        and n_oob_segs == 0
        and n_underground_segs == 0
        and underground_len <= 1e-6
        and (min_clearance == float("inf") or min_clearance >= -abs(clearance_tol_m))
        and n_short_viol == 0
        and n_perim_viol == 0
    )

    return CheckResult(
        check=check_name,
        category=AssessmentCategory.GEOMETRY_VALIDITY,
        status=VerificationStatus.PASS if passed else VerificationStatus.FAIL,
        coverage=CoverageInfo(tested=n_segs, total=n_segs, sampling=False),
        metrics={
            "vertices": n_verts,
            "segments": n_segs,
            "expected_segments": expected_segments,
            "detached_from_buildings_vertices": n_detached_verts,
            "total_length_m": round(total_len, 4),
            "underground_length_m": round(underground_len, 6),
            "underground_segments": n_underground_segs,
            "out_of_terrain_segments": n_oob_segs,
            "uncovered_length_m": round(uncovered_len, 6),
            "min_clearance_above_terrain_m": None if min_clearance == float("inf") else round(min_clearance, 6),
            "min_segment_len_m": None if min_seg_len == float("inf") else round(min_seg_len, 6),
            "short_sliver_violations": n_short_viol,
            "perimeter_violations": n_perim_viol,
        },
        tolerances={
            "clearance_tol_m": clearance_tol_m,
            "min_segment_len_m": min_segment_len_m,
            "building_attach_tol_m": building_attach_tol_m,
        },
        findings=tuple(findings),
    )
