"""Source-agnostic 2.5D geometric primitives, ring cleanup, CDT triangulation, and internal self-checks.

Contains ZERO source-name knowledge (all trust and repair policies live in ``geo2cfd.policies``).
"""
from __future__ import annotations

from collections import defaultdict
import math

import numpy as np
import shapely
from shapely import make_valid
from shapely.geometry import Polygon

from geo2cfd.constants import DEFAULT_AR_LIMIT, DEFAULT_MIN_ANGLE_DEG, STL_DTYPE, XY_SCALE_DEFAULT


def canon_f32(val: float) -> float:
    f = np.float32(val)
    return 0.0 if f == 0.0 else float(f)


def extract_polygons(geom, min_area: float = 0.01) -> list[Polygon]:
    if geom is None or geom.is_empty:
        return []
    if not geom.is_valid:
        geom = make_valid(geom)
    gt = geom.geom_type
    if gt == "Polygon":
        return [geom] if geom.area >= min_area else []
    if gt == "MultiPolygon":
        return [g for g in geom.geoms if g.area >= min_area]
    if gt == "GeometryCollection":
        out: list[Polygon] = []
        for g in geom.geoms:
            out.extend(extract_polygons(g, min_area=min_area))
        return out
    return []


def signed_area_2d(pts: np.ndarray) -> float:
    return 0.5 * float(np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1]))


def merge_intervals_1d(intervals: list[tuple[float, float]], tol: float = 1e-3) -> list[tuple[float, float]]:
    if not intervals:
        return []
    iv = sorted((canon_f32(b), canon_f32(t)) for b, t in intervals if t > b + 1e-4)
    if not iv:
        return []
    merged: list[tuple[float, float]] = [iv[0]]
    for b, t in iv[1:]:
        pb, pt = merged[-1]
        if b <= pt + tol:
            merged[-1] = (pb, max(pt, t))
        else:
            merged.append((b, t))
    return merged


def interval_contains(intervals: list[tuple[float, float]], z_mid: float) -> bool:
    for b, t in intervals:
        if b < z_mid < t:
            return True
    return False


def cluster_z_levels(z_vals: list[float], tol: float = 0.05) -> dict[float, float]:
    """Cluster nearby Z elevations within ``tol`` using a non-transitive diameter bound."""
    uniq = sorted({canon_f32(z) for z in z_vals})
    if not uniq:
        return {}
    mapping: dict[float, float] = {}
    cluster = [uniq[0]]
    for z in uniq[1:]:
        if z - cluster[0] <= tol:
            cluster.append(z)
        else:
            rep = canon_f32(float(np.median(cluster)))
            for cz in cluster:
                mapping[cz] = rep
            cluster = [z]
    rep = canon_f32(float(np.median(cluster)))
    for cz in cluster:
        mapping[cz] = rep
    return mapping


def triangle_quality_metrics(verts_f64: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute (AR = L_max^2/(2A), min_angle_deg) for (F, 3, 3) float64 triangles."""
    e0 = verts_f64[:, 1, :] - verts_f64[:, 0, :]
    e1 = verts_f64[:, 2, :] - verts_f64[:, 1, :]
    e2 = verts_f64[:, 0, :] - verts_f64[:, 2, :]
    l0 = np.linalg.norm(e0, axis=1)
    l1 = np.linalg.norm(e1, axis=1)
    l2 = np.linalg.norm(e2, axis=1)
    lmax = np.maximum(np.maximum(l0, l1), l2)
    cross = np.cross(e0, -e2)
    area2 = np.linalg.norm(cross, axis=1)
    ar = (lmax * lmax) / np.maximum(area2, 1e-18)

    a0 = np.arctan2(area2, np.einsum("ij,ij->i", e0, -e2))
    a1 = np.arctan2(area2, np.einsum("ij,ij->i", -e0, e1))
    a2 = np.arctan2(area2, np.einsum("ij,ij->i", -e1, e2))
    ang_min = np.degrees(np.minimum(np.minimum(a0, a1), a2))
    return ar, ang_min


def verify_shell_topology_internal(
    verts_f32: np.ndarray,
    expected_volume_m3: float | None = None,
    *,
    ar_limit: float = DEFAULT_AR_LIMIT,
    min_angle_deg: float = DEFAULT_MIN_ANGLE_DEG,
) -> dict:
    """Fast builder-side self-check returning exact pinch XY coordinates for recovery."""
    n_tris = len(verts_f32)
    if n_tris < 4:
        return {"ok": False, "error": "too_few_triangles", "pinch_xy": []}

    v_clean = np.where(verts_f32 == 0.0, np.float32(0.0), verts_f32)
    t64 = v_clean.astype(np.float64)
    if not np.all(np.isfinite(t64)):
        return {"ok": False, "error": "nan_or_inf", "pinch_xy": []}

    e1 = t64[:, 1, :] - t64[:, 0, :]
    e2 = t64[:, 2, :] - t64[:, 0, :]
    cross = np.cross(e1, e2)
    area2 = np.linalg.norm(cross, axis=1)
    if np.any(area2 <= 2e-5):
        return {"ok": False, "error": f"degenerate_tri_min_area2={float(area2.min()):.3e}", "pinch_xy": []}

    rel = t64 - t64[0, 0, :]
    signed_vol = float(np.sum(np.einsum("ij,ij->i", rel[:, 0, :], np.cross(rel[:, 1, :], rel[:, 2, :]))) / 6.0)
    if not (math.isfinite(signed_vol) and signed_vol > 0.0):
        return {"ok": False, "error": f"non_positive_volume={signed_vol:.4f}", "pinch_xy": []}

    if expected_volume_m3 is not None:
        vol_tol = max(0.01, 1e-6 * abs(expected_volume_m3))
        if abs(signed_vol - expected_volume_m3) > vol_tol:
            return {
                "ok": False,
                "error": f"volume_mismatch_stl={signed_vol:.4f}_ref={expected_volume_m3:.4f}",
                "signed_volume_m3": signed_vol,
                "pinch_xy": [],
            }

    flat = np.ascontiguousarray(v_clean).reshape(-1, 3)
    uniq_bytes, v_inv = np.unique(flat.view(np.dtype((np.void, 12))).ravel(), return_inverse=True)
    n_verts = len(uniq_bytes)
    uniq_xyz = uniq_bytes.view(np.float32).reshape(n_verts, 3)
    f_idx = v_inv.reshape(n_tris, 3).astype(np.int64)

    if np.any((f_idx[:, 0] == f_idx[:, 1]) | (f_idx[:, 1] == f_idx[:, 2]) | (f_idx[:, 2] == f_idx[:, 0])):
        return {"ok": False, "error": "self_edge", "pinch_xy": []}

    f_sorted = np.sort(f_idx, axis=1)
    if len(np.unique(np.ascontiguousarray(f_sorted).view(np.dtype((np.void, 24))).ravel())) != n_tris:
        return {"ok": False, "error": "duplicate_face", "pinch_xy": []}

    u = np.concatenate([f_idx[:, 0], f_idx[:, 1], f_idx[:, 2]])
    v = np.concatenate([f_idx[:, 1], f_idx[:, 2], f_idx[:, 0]])
    emin = np.minimum(u, v).astype(np.uint64)
    emax = np.maximum(u, v).astype(np.uint64)
    orient = np.where(u < v, np.int8(1), np.int8(-1))
    ekey = (emin << np.uint64(32)) | emax
    order = np.argsort(ekey)
    ekey_s = ekey[order]
    orient_s = orient[order]

    is_new = np.empty(len(ekey_s), dtype=bool)
    is_new[0] = True
    is_new[1:] = ekey_s[1:] != ekey_s[:-1]
    starts = np.nonzero(is_new)[0]
    counts = np.diff(np.append(starts, len(ekey_s)))

    n_bnd = int(np.sum(counts == 1))
    n_nm = int(np.sum(counts > 2))
    pinch_xy: list[tuple[float, float]] = []
    if n_nm > 0:
        nm_keys = ekey_s[starts[counts > 2]]
        seen_xy: set[tuple[float, float]] = set()
        for k in nm_keys:
            for vid in (int(k >> np.uint64(32)), int(k & np.uint64(0xFFFFFFFF))):
                xy = (float(uniq_xyz[vid, 0]), float(uniq_xyz[vid, 1]))
                if xy not in seen_xy:
                    seen_xy.add(xy)
                    pinch_xy.append(xy)
        return {"ok": False, "error": f"nonmanifold_edges={n_nm}_boundary={n_bnd}", "pinch_xy": pinch_xy}

    if n_bnd > 0:
        return {"ok": False, "error": f"boundary_edges={n_bnd}", "pinch_xy": []}

    orient_sum = orient_s[starts].astype(np.int16) + orient_s[starts + 1].astype(np.int16)
    n_wm = int(np.sum(orient_sum != 0))
    if n_wm > 0:
        return {"ok": False, "error": f"winding_mismatch={n_wm}", "pinch_xy": []}

    # Detect folded 180-deg hairpin edges (two adjacent faces with opposite normals folding onto each other!)
    f_id = np.tile(np.arange(n_tris, dtype=np.int64), 3)
    f_id_s = f_id[order]
    unit_n = cross / np.where(area2[:, None] > 0.0, area2[:, None], 1.0)
    fa_e = f_id_s[starts]
    fb_e = f_id_s[starts + 1]
    ndot = np.einsum("ij,ij->i", unit_n[fa_e], unit_n[fb_e])
    folded_idx = np.nonzero(ndot < -0.998)[0]
    if len(folded_idx) > 0:
        seen_xy = set()
        for pos in folded_idx:
            k = ekey_s[starts[int(pos)]]
            for vid in (int(k >> np.uint64(32)), int(k & np.uint64(0xFFFFFFFF))):
                xy = (float(uniq_xyz[vid, 0]), float(uniq_xyz[vid, 1]))
                if xy not in seen_xy:
                    seen_xy.add(xy)
                    pinch_xy.append(xy)
        return {"ok": False, "error": f"folded_hairpin_edges={len(folded_idx)}", "pinch_xy": pinch_xy}

    # Verify every edge-connected shell has strictly positive signed volume (no inverted shells / sealed cavities!)
    parent_sh = np.arange(n_tris, dtype=np.int64)

    def _find_sh(x: int) -> int:
        while parent_sh[x] != x:
            parent_sh[x] = parent_sh[parent_sh[x]]
            x = int(parent_sh[x])
        return x

    for pos in range(len(starts)):
        ra = _find_sh(int(fa_e[pos]))
        rb = _find_sh(int(fb_e[pos]))
        if ra != rb:
            if ra < rb:
                parent_sh[rb] = ra
            else:
                parent_sh[ra] = rb

    roots_sh = np.array([_find_sh(i) for i in range(n_tris)], dtype=np.int64)
    uniq_sh = np.unique(roots_sh)
    if len(uniq_sh) > 1:
        for r_sh in uniq_sh:
            m_sh = roots_sh == r_sh
            t_sh = t64[m_sh]
            rel_sh = t_sh - t_sh[0, 0, :]
            v_sh = float(np.sum(np.einsum("ij,ij->i", rel_sh[:, 0, :], np.cross(rel_sh[:, 1, :], rel_sh[:, 2, :]))) / 6.0)
            if v_sh <= 0.0:
                return {"ok": False, "error": f"negative_volume_internal_shell={v_sh:.3f}", "pinch_xy": []}

    links: list[dict[int, int]] = [{} for _ in range(n_verts)]
    pinch_vids: set[int] = set()
    for a, b, c in f_idx:
        ia, ib, ic = int(a), int(b), int(c)
        if ib in links[ia]:
            pinch_vids.add(ia)
        else:
            links[ia][ib] = ic
        if ic in links[ib]:
            pinch_vids.add(ib)
        else:
            links[ib][ic] = ia
        if ia in links[ic]:
            pinch_vids.add(ic)
        else:
            links[ic][ia] = ib

    for vid in range(n_verts):
        if vid in pinch_vids:
            continue
        lk = links[vid]
        deg = len(lk)
        if deg < 3:
            pinch_vids.add(vid)
            continue
        start = next(iter(lk))
        curr = start
        steps = 0
        while True:
            nxt = lk.get(curr)
            if nxt is None:
                pinch_vids.add(vid)
                break
            steps += 1
            curr = nxt
            if curr == start or steps > deg:
                break
        if steps != deg:
            pinch_vids.add(vid)

    if pinch_vids:
        seen_xy = set()
        for vid in pinch_vids:
            xy = (float(uniq_xyz[vid, 0]), float(uniq_xyz[vid, 1]))
            if xy not in seen_xy:
                seen_xy.add(xy)
                pinch_xy.append(xy)
        return {"ok": False, "error": f"vertex_link_pinch={len(pinch_vids)}", "pinch_xy": pinch_xy}

    ar, ang_min = triangle_quality_metrics(t64)
    n_bad_q = int(np.sum((ar > ar_limit) | (ang_min < min_angle_deg)))
    return {
        "ok": True,
        "signed_volume_m3": signed_vol,
        "n_verts_3d": n_verts,
        "n_tris": n_tris,
        "max_ar": float(ar.max()),
        "min_angle_deg": float(ang_min.min()),
        "n_bad_quality_tris": n_bad_q,
        "pinch_xy": [],
    }


def pack_stl_records(verts_f32: np.ndarray) -> np.ndarray:
    v = np.where(verts_f32 == 0.0, np.float32(0.0), verts_f32.astype(np.float32))
    t64 = v.astype(np.float64)
    e1 = t64[:, 1, :] - t64[:, 0, :]
    e2 = t64[:, 2, :] - t64[:, 0, :]
    cross = np.cross(e1, e2)
    area2 = np.linalg.norm(cross, axis=1, keepdims=True)
    nrm = (cross / np.where(area2 > 0.0, area2, 1.0)).astype(np.float32)
    nrm = np.where(nrm == 0.0, np.float32(0.0), nrm)
    recs = np.empty(len(v), dtype=STL_DTYPE)
    recs["normal"] = nrm
    recs["vertices"] = v
    recs["attr"] = 0
    return recs


def clean_ring_coords(
    coords_2d: np.ndarray,
    *,
    min_edge: float = 0.25,
    xy_scale: int = XY_SCALE_DEFAULT,
) -> np.ndarray | None:
    """Convergent short-edge contraction + collinear/micro-spike cleanup quantized to ``1/xy_scale``.

    Only prunes near-collinear points with sub-5 cm chord deviation and genuinely sub-scale
    hairpin needles (mouth width < 0.15 m or micro-protrusions <= max(min_edge, 0.25 m)),
    preserving legitimate multi-meter concave notches and courtyards.
    """
    pts = np.asarray(coords_2d, dtype=np.float64)
    if len(pts) < 4:
        return None
    if np.allclose(pts[0], pts[-1], rtol=0.0, atol=1e-7):
        pts = pts[:-1]
    if len(pts) < 3:
        return None

    pts = np.round(pts * xy_scale) / float(xy_scale)
    min_vertex_edge = min(0.10, max(0.5 * min_edge, 1.0 / float(xy_scale)))
    max_micro_spike_len = max(min_edge, 0.25)

    for _ in range(15):
        m = len(pts)
        if m < 3:
            return None
        changed = False
        out = [pts[0]]
        for k in range(1, m):
            if math.hypot(pts[k, 0] - out[-1][0], pts[k, 1] - out[-1][1]) >= min_edge:
                out.append(pts[k])
            else:
                changed = True
        while len(out) > 3 and math.hypot(out[-1][0] - out[0][0], out[-1][1] - out[0][1]) < min_edge:
            out.pop()
            changed = True
        if len(out) < 3:
            return None
        pts = np.asarray(out, dtype=np.float64)

        m = len(pts)
        keep = []
        for k in range(m):
            p0 = pts[(k - 1) % m]
            p1 = pts[k]
            p2 = pts[(k + 1) % m]
            e1x, e1y = p1[0] - p0[0], p1[1] - p0[1]
            e2x, e2y = p2[0] - p1[0], p2[1] - p1[1]
            l1 = math.hypot(e1x, e1y)
            l2 = math.hypot(e2x, e2y)
            if l1 < min_vertex_edge or l2 < min_vertex_edge:
                changed = True
                continue
            base = math.hypot(p2[0] - p0[0], p2[1] - p0[1])
            if base < min_vertex_edge:
                changed = True
                continue
            cross = abs(e1x * e2y - e1y * e2x)
            alt = cross / base
            dot = (e1x * e2x + e1y * e2y) / (l1 * l2)
            is_collinear = (alt < 0.05 and dot > 0.0) or (dot > 0.99965 and alt < 0.05)
            is_micro_spike = (dot < -0.9990) and (
                base < 0.15 or (min(l1, l2) <= max_micro_spike_len and alt < 0.25)
            )
            if is_collinear or is_micro_spike:
                changed = True
                continue
            keep.append(p1)
        if len(keep) < 3:
            return None
        pts = np.asarray(keep, dtype=np.float64)
        if not changed:
            break

    if len(pts) == 3 and math.hypot(pts[-1, 0] - pts[0, 0], pts[-1, 1] - pts[0, 1]) < min_vertex_edge:
        return None
    pts_f32 = np.where(pts.astype(np.float32) == 0.0, np.float32(0.0), pts.astype(np.float32))
    if len(np.unique(pts_f32, axis=0)) != len(pts_f32) or len(pts_f32) < 3:
        return None
    return pts_f32.astype(np.float64)


def _assemble_clean_polygon_once(
    poly: Polygon,
    *,
    min_area: float,
    min_edge: float,
    min_hole_area: float,
    allow_simplify: bool,
    max_simplify_area_drift_frac: float,
    xy_scale: int,
) -> tuple[np.ndarray, list[np.ndarray], float, int, bool] | None:
    orig_area = float(poly.area)
    ps = poly
    simplified = False
    if allow_simplify and max_simplify_area_drift_frac > 0.0 and min_edge >= 0.25:
        cand = poly.simplify(min(0.25, min_edge), preserve_topology=True)
        if (
            not cand.is_empty
            and cand.geom_type == "Polygon"
            and cand.area >= min_area
            and abs(cand.area - orig_area) <= max_simplify_area_drift_frac * orig_area
        ):
            ps = cand
            simplified = len(cand.exterior.coords) != len(poly.exterior.coords)

    ext = clean_ring_coords(np.asarray(ps.exterior.coords), min_edge=min_edge, xy_scale=xy_scale)
    if ext is None or len(ext) < 3:
        ext = clean_ring_coords(np.asarray(poly.exterior.coords), min_edge=min(0.25, min_edge), xy_scale=xy_scale)
        if ext is None or len(ext) < 3:
            return None

    sa_ext = signed_area_2d(ext)
    if abs(sa_ext) < min_area:
        return None
    if sa_ext < 0:
        ext = ext[::-1].copy()
        sa_ext = -sa_ext

    ext_poly = Polygon(ext)
    if not ext_poly.is_valid:
        ext_poly = make_valid(ext_poly)
        cands = extract_polygons(ext_poly, min_area)
        if not cands:
            return None
        total_cand_area = sum(float(p.area) for p in cands)
        best_cand = max(cands, key=lambda p: p.area)
        # Refuse silent area loss if make_valid splits exterior into multiple substantial pieces
        if len(cands) > 1 and (total_cand_area - float(best_cand.area)) / max(total_cand_area, 1e-9) > 0.01:
            return None
        ext_poly = best_cand
        ext = clean_ring_coords(np.asarray(ext_poly.exterior.coords), min_edge=min(0.25, min_edge), xy_scale=xy_scale)
        if ext is None or len(ext) < 3:
            return None
        sa_ext = signed_area_2d(ext)
        if sa_ext < 0:
            ext = ext[::-1].copy()
            sa_ext = -sa_ext
        ext_poly = Polygon(ext)
        if not ext_poly.is_valid:
            return None

    used_vset = set(map(tuple, ext.astype(np.float32).tolist()))
    holes: list[np.ndarray] = []
    accepted_hole_polys: list[Polygon] = []
    hole_area_sum = 0.0
    n_dropped_holes = 0

    for iring in ps.interiors:
        hp_raw = Polygon(iring)
        if hp_raw.area < min_hole_area:
            n_dropped_holes += 1
            continue
        ok_hole = False
        for try_geom, try_me in [
            (hp_raw, min_edge),
            (hp_raw.buffer(-0.15, join_style=2), min(0.35, min_edge)),
            (hp_raw.buffer(-0.30, join_style=2), min(0.30, min_edge)),
        ]:
            cands = extract_polygons(try_geom, min_hole_area)
            if not cands:
                continue
            hp_cand = max(cands, key=lambda p: p.area)
            h_pts = clean_ring_coords(np.asarray(hp_cand.exterior.coords), min_edge=try_me, xy_scale=xy_scale)
            if h_pts is None or len(h_pts) < 3:
                continue
            sa_h = signed_area_2d(h_pts)
            if abs(sa_h) < min_hole_area:
                continue
            if sa_h > 0:
                h_pts = h_pts[::-1].copy()
                sa_h = -sa_h
            hp = Polygon(h_pts)
            if not hp.is_valid or not hp.is_simple:
                continue
            if not ext_poly.contains(hp) or ext_poly.exterior.distance(hp) < 0.12:
                continue
            if any(hp.distance(prev) < 0.12 for prev in accepted_hole_polys):
                continue
            h_vset = set(map(tuple, h_pts.astype(np.float32).tolist()))
            if len(h_vset) != len(h_pts) or (used_vset & h_vset):
                continue
            used_vset |= h_vset
            accepted_hole_polys.append(hp)
            holes.append(h_pts)
            hole_area_sum += abs(sa_h)
            ok_hole = True
            break
        if not ok_hole:
            n_dropped_holes += 1

    net_area = sa_ext - hole_area_sum
    if net_area < min_area:
        return None
    return ext, holes, net_area, n_dropped_holes, simplified


def prepare_clean_polygon(
    poly: Polygon,
    *,
    min_area: float = 0.25,
    min_edge: float = 0.25,
    min_hole_area: float = 4.0,
    max_simplify_area_drift_frac: float = 0.01,
    xy_scale: int = XY_SCALE_DEFAULT,
) -> tuple[np.ndarray, list[np.ndarray], float, int, bool] | None:
    """Clean exterior and holes with end-to-end fidelity bounds against raw input geometry.

    Compares the final cleaned polygon against the valid raw input (accounting for explicitly
    policy-dropped holes below ``min_hole_area``) using both relative area drift and symmetric
    difference. Falls back to minimal lossless quantization if standard cleaning exceeds policy
    drift, and fails closed (returning ``None``) if drift remains outside bounds.
    """
    raw_valid = poly if poly.is_valid else make_valid(poly)
    raw_polys = extract_polygons(raw_valid, min_area=1e-6)
    if not raw_polys:
        return None
    total_raw_area = sum(float(p.area) for p in raw_polys)
    raw_ref = max(raw_polys, key=lambda p: p.area)
    # Single-polygon cleaner must not silently discard secondary valid components from self-intersection
    if len(raw_polys) > 1 and (total_raw_area - float(raw_ref.area)) / max(total_raw_area, 1e-9) > 0.01:
        return None
    orig_area = float(raw_ref.area)
    if orig_area < min_area:
        return None

    # Reference geometry after dropping only policy-authorized sub-threshold holes
    kept_ref_holes = [ir for ir in raw_ref.interiors if Polygon(ir).area >= min_hole_area]
    policy_ref = Polygon(raw_ref.exterior, kept_ref_holes)
    if not policy_ref.is_valid:
        policy_ref = make_valid(policy_ref)
    policy_ref_area = max(float(policy_ref.area), 1e-9)

    drift_cap = max_simplify_area_drift_frac if max_simplify_area_drift_frac > 0.0 else 0.005
    sym_cap = max(2.0 * drift_cap, 0.015)

    attempts = [
        (True, min_edge),
        (False, min(0.05, min_edge)),
        (False, 1.0 / float(xy_scale)),
    ]
    for allow_simp, try_me in attempts:
        res = _assemble_clean_polygon_once(
            raw_ref,
            min_area=min_area,
            min_edge=try_me,
            min_hole_area=min_hole_area,
            allow_simplify=allow_simp,
            max_simplify_area_drift_frac=max_simplify_area_drift_frac,
            xy_scale=xy_scale,
        )
        if res is None:
            continue
        ext, holes, net_area, n_dropped_holes, simplified = res
        clean_poly = Polygon(ext, holes)
        if not clean_poly.is_valid:
            continue

        # Check end-to-end drift against policy reference (unintended exterior or valid-hole loss)
        area_diff = abs(float(clean_poly.area) - policy_ref_area)
        area_drift = area_diff / policy_ref_area
        try:
            sym_area_policy = float(clean_poly.symmetric_difference(policy_ref).area)
            sym_area_raw = float(clean_poly.symmetric_difference(raw_ref).area)
        except Exception:
            sym_area_policy = area_diff
            sym_area_raw = abs(float(clean_poly.area) - orig_area)
        sym_drift = sym_area_policy / policy_ref_area

        # Allow small absolute quantization tolerance ONLY when BOTH net area and symmetric difference are tiny
        if (area_diff <= 0.15 and sym_area_policy <= 0.25) or (area_drift <= drift_cap and sym_drift <= sym_cap):
            modified = bool(
                simplified
                or n_dropped_holes > 0
                or abs(float(clean_poly.area) - orig_area) > 1e-4
                or sym_area_raw > 1e-3
                or len(ext) != (len(raw_ref.exterior.coords) - 1)
            )
            return ext, holes, net_area, n_dropped_holes, modified

    return None


def triangulate_2d_polygon_cdt(poly: Polygon) -> tuple[np.ndarray, np.ndarray] | None:
    """Constrained Delaunay triangulation via GEOS preserving exact boundary vertex registry."""
    cdt_gc = shapely.constrained_delaunay_triangles(poly)
    if cdt_gc is None or cdt_gc.is_empty:
        return None

    v_map: dict[tuple[float, float], int] = {}
    v_list: list[tuple[float, float]] = []

    def get_vid(x: float, y: float) -> int:
        k = (canon_f32(x), canon_f32(y))
        vid = v_map.get(k)
        if vid is None:
            vid = len(v_list)
            v_map[k] = vid
            v_list.append(k)
        return vid

    ring_edges: set[tuple[int, int]] = set()
    all_rings = [np.asarray(poly.exterior.coords, dtype=np.float64)] + [
        np.asarray(r.coords, dtype=np.float64) for r in poly.interiors
    ]
    for coords in all_rings:
        rids: list[int] = []
        for x, y in coords[:-1]:
            vid = get_vid(x, y)
            if not rids or rids[-1] != vid:
                rids.append(vid)
        if len(rids) >= 2 and rids[0] == rids[-1]:
            rids.pop()
        if len(rids) < 3:
            return None
        m = len(rids)
        for k in range(m):
            a, b = rids[k], rids[(k + 1) % m]
            if a != b:
                ring_edges.add((a, b) if a < b else (b, a))

    n_ring_verts = len(v_list)
    tris: list[tuple[int, int, int]] = []
    edge_counts: dict[tuple[int, int], int] = defaultdict(int)

    for g in cdt_gc.geoms:
        if g.geom_type != "Polygon":
            continue
        c = np.asarray(g.exterior.coords, dtype=np.float64)
        if len(c) < 4:
            continue
        i0 = get_vid(c[0, 0], c[0, 1])
        i1 = get_vid(c[1, 0], c[1, 1])
        i2 = get_vid(c[2, 0], c[2, 1])
        if i0 == i1 or i1 == i2 or i2 == i0:
            continue
        p0, p1, p2 = v_list[i0], v_list[i1], v_list[i2]
        det = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
        if abs(det) <= 1e-9:
            continue
        if det < 0.0:
            i1, i2 = i2, i1
        tris.append((i0, i1, i2))
        for a, b in ((i0, i1), (i1, i2), (i2, i0)):
            ek = (a, b) if a < b else (b, a)
            edge_counts[ek] += 1

    if not tris or len(v_list) != n_ring_verts:
        return None
    if {ek for ek, cnt in edge_counts.items() if cnt == 1} != ring_edges:
        return None
    if any(cnt > 2 for cnt in edge_counts.values()):
        return None
    return np.asarray(v_list, dtype=np.float64), np.asarray(tris, dtype=np.int32)


def check_cap_quality_2d(
    verts_f64: np.ndarray,
    cap_tris: np.ndarray,
    expected_area: float,
    *,
    ar_limit: float = DEFAULT_AR_LIMIT,
    min_angle_deg: float = DEFAULT_MIN_ANGLE_DEG,
) -> tuple[bool, float, float]:
    t2 = verts_f64[cap_tris]
    sa = 0.5 * (
        (t2[:, 1, 0] - t2[:, 0, 0]) * (t2[:, 2, 1] - t2[:, 0, 1])
        - (t2[:, 1, 1] - t2[:, 0, 1]) * (t2[:, 2, 0] - t2[:, 0, 0])
    )
    if np.any(sa <= 1e-5) or abs(float(sa.sum()) - expected_area) > max(0.05, 1e-4 * expected_area):
        return False, 1e9, 0.0
    e0 = t2[:, 1] - t2[:, 0]
    e1 = t2[:, 2] - t2[:, 1]
    e2 = t2[:, 0] - t2[:, 2]
    l0 = np.hypot(e0[:, 0], e0[:, 1])
    l1 = np.hypot(e1[:, 0], e1[:, 1])
    l2 = np.hypot(e2[:, 0], e2[:, 1])
    lmax = np.maximum(np.maximum(l0, l1), l2)
    area2 = 2.0 * sa
    ar = (lmax * lmax) / np.maximum(area2, 1e-18)
    a0 = np.arctan2(area2, e0[:, 0] * (-e2[:, 0]) + e0[:, 1] * (-e2[:, 1]))
    a1 = np.arctan2(area2, (-e0[:, 0]) * e1[:, 0] + (-e0[:, 1]) * e1[:, 1])
    a2 = np.arctan2(area2, (-e1[:, 0]) * e2[:, 0] + (-e1[:, 1]) * e2[:, 1])
    ang_min = float(np.degrees(np.minimum(np.minimum(a0, a1), a2)).min())
    ar_max = float(ar.max())
    return (ar_max <= ar_limit and ang_min >= min_angle_deg), ar_max, ang_min
