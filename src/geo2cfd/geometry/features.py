"""Pure above-ground sharp feature-edge extraction and OBJ writer (solver-agnostic).

Uses the mandatory triangle-role sidecar (``buildings.roles.uint8``) to exclude buried
foundation-bottom edges while preserving elevated soffit and roof/facade ridges, then
clips every edge against the delivered ``TerrainSurface``.
"""
from __future__ import annotations

import math
import pathlib

import numpy as np

from geo2cfd.constants import ROLE_FOUNDATION_BOTTOM, ROLE_SOFFIT
from geo2cfd.terrain.surface import TerrainSurface


def extract_above_ground_feature_edges(
    stl_recs: np.ndarray,
    face_roles: np.ndarray,
    terrain: TerrainSurface,
    *,
    min_dihedral_deg: float = 30.0,
    max_dihedral_deg: float = 170.0,
    min_segment_len_m: float = 0.0,
    min_soffit_segment_len_m: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Extract pure above-ground sharp feature edges (0.0 m underground)."""
    n_tris = len(stl_recs)
    if n_tris == 0:
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 2), dtype=np.int32),
            {
                "raw_sharp_edges": 0,
                "excluded_acute_knife_edges": 0,
                "excluded_short_sliver_segments": 0,
                "soffit_raw_edges": 0,
                "soffit_above_ground_segments": 0,
                "soffit_above_ground_length_m": 0.0,
                "above_ground_vertices": 0,
                "above_ground_segments": 0,
                "total_length_m": 0.0,
            },
        )

    verts = np.ascontiguousarray(stl_recs["vertices"], dtype=np.float32)
    verts = np.where(verts == 0.0, np.float32(0.0), verts)
    nrms = np.asarray(stl_recs["normal"], dtype=np.float64)

    flat = verts.reshape(-1, 3)
    uniq_bytes, v_inv = np.unique(flat.view(np.dtype((np.void, 12))).ravel(), return_inverse=True)
    v_xyz = uniq_bytes.view(np.float32).reshape(len(uniq_bytes), 3).astype(np.float64)
    f_idx = v_inv.reshape(n_tris, 3).astype(np.int64)

    u = np.concatenate([f_idx[:, 0], f_idx[:, 1], f_idx[:, 2]])
    v = np.concatenate([f_idx[:, 1], f_idx[:, 2], f_idx[:, 0]])
    f_id = np.tile(np.arange(n_tris, dtype=np.int64), 3)
    emin = np.minimum(u, v).astype(np.uint64)
    emax = np.maximum(u, v).astype(np.uint64)
    ekey = (emin << np.uint64(32)) | emax

    order = np.argsort(ekey)
    ekey_s = ekey[order]
    f_s = f_id[order]
    u_s = emin[order].astype(np.int64)
    v_s = emax[order].astype(np.int64)

    is_new = np.empty(len(ekey_s), dtype=bool)
    is_new[0] = True
    is_new[1:] = ekey_s[1:] != ekey_s[:-1]
    starts = np.nonzero(is_new)[0]
    counts = np.diff(np.append(starts, len(ekey_s)))

    p_idx = starts[counts == 2]
    f0, f1 = f_s[p_idx], f_s[p_idx + 1]
    eu, ev = u_s[p_idx], v_s[p_idx]
    r0, r1 = face_roles[f0], face_roles[f1]

    not_foundation = (r0 != ROLE_FOUNDATION_BOTTOM) & (r1 != ROLE_FOUNDATION_BOTTOM)
    dots = np.einsum("ij,ij->i", nrms[f0], nrms[f1])
    cos_min = math.cos(math.radians(min_dihedral_deg))
    cos_max = math.cos(math.radians(max_dihedral_deg))
    raw_sharp = not_foundation & (dots < cos_min)
    acute_knife = raw_sharp & (dots < cos_max)
    n_acute_knife = int(np.sum(acute_knife))
    sharp = raw_sharp & (~acute_knife)
    sel = np.nonzero(sharp)[0]
    n_soffit_raw = int(np.sum((r0[sel] == ROLE_SOFFIT) | (r1[sel] == ROLE_SOFFIT)))

    sel_eu = eu[sel]
    sel_ev = ev[sel]
    sel_sof = (r0[sel] == ROLE_SOFFIT) | (r1[sel] == ROLE_SOFFIT)
    p0_all = v_xyz[sel_eu]
    p1_all = v_xyz[sel_ev]
    dx_all = np.abs(p1_all[:, 0] - p0_all[:, 0])
    dy_all = np.abs(p1_all[:, 1] - p0_all[:, 1])
    is_vert = (dx_all < 1e-11) & (dy_all < 1e-11)

    z_cell_max = np.maximum(
        np.maximum(terrain.z[:-1, :-1], terrain.z[:-1, 1:]),
        np.maximum(terrain.z[1:, :-1], terrain.z[1:, 1:]),
    )

    out_v_map: dict[tuple[int, int, int], int] = {}
    out_verts: list[tuple[float, float, float]] = []
    out_edges_set: set[tuple[int, int]] = set()
    out_edges: list[tuple[int, int]] = []
    total_len = 0.0
    soffit_segs_kept = 0
    soffit_len_m = 0.0
    n_short_sliver_dropped = 0

    def reg_pt(x: float, y: float, z: float) -> int:
        k = (int(round(x * 10000.0)), int(round(y * 10000.0)), int(round(z * 10000.0)))
        vid = out_v_map.get(k)
        if vid is None:
            vid = len(out_verts)
            out_v_map[k] = vid
            out_verts.append((x, y, z))
        return vid

    def emit_seg(xa: float, ya: float, za: float, xb: float, yb: float, zb: float, is_sof: bool) -> None:
        nonlocal total_len, soffit_segs_kept, soffit_len_m, n_short_sliver_dropped
        seg_l = math.sqrt((xb - xa) ** 2 + (yb - ya) ** 2 + (zb - za) ** 2)
        min_l = min_soffit_segment_len_m if is_sof else min_segment_len_m
        if seg_l < min_l:
            n_short_sliver_dropped += 1
            return
        ia = reg_pt(xa, ya, za)
        ib = reg_pt(xb, yb, zb)
        if ia == ib:
            return
        ek = (ia, ib) if ia < ib else (ib, ia)
        if ek in out_edges_set:
            return
        out_edges_set.add(ek)
        out_edges.append(ek)
        total_len += seg_l
        if is_sof:
            soffit_segs_kept += 1
            soffit_len_m += seg_l

    # (1) Exact vectorized vertical edge clipping
    v_idx = np.nonzero(is_vert)[0]
    if len(v_idx) > 0:
        tg_v = terrain.eval_points(p0_all[v_idx, 0], p0_all[v_idx, 1], eps_bounds=1e-2)
        z0_v = p0_all[v_idx, 2]
        z1_v = p1_all[v_idx, 2]
        zlo_v = np.minimum(z0_v, z1_v)
        zhi_v = np.maximum(z0_v, z1_v)
        za_v = np.maximum(zlo_v, tg_v)
        keep_v = (zhi_v > tg_v + 1e-4) & ((zhi_v - za_v) > 1e-5)
        for pos in np.nonzero(keep_v)[0]:
            idx_e = int(v_idx[pos])
            x_e = float(p0_all[idx_e, 0])
            y_e = float(p0_all[idx_e, 1])
            emit_seg(x_e, y_e, float(za_v[pos]), x_e, y_e, float(zhi_v[pos]), bool(sel_sof[idx_e]))

    # (2) Non-vertical edges: fast strictly-above check + exact piecewise-linear fallback
    nv_idx = np.nonzero(~is_vert)[0]
    if len(nv_idx) > 0:
        p0_nv = p0_all[nv_idx]
        p1_nv = p1_all[nv_idx]
        x_lo = np.minimum(p0_nv[:, 0], p1_nv[:, 0])
        x_hi = np.maximum(p0_nv[:, 0], p1_nv[:, 0])
        y_lo = np.minimum(p0_nv[:, 1], p1_nv[:, 1])
        y_hi = np.maximum(p0_nv[:, 1], p1_nv[:, 1])
        z_lo = np.minimum(p0_nv[:, 2], p1_nv[:, 2])
        i0 = np.clip(np.searchsorted(terrain.x, x_lo, side="right") - 1, 0, terrain.nx - 2)
        i1 = np.clip(np.searchsorted(terrain.x, x_hi, side="right") - 1, 0, terrain.nx - 2)
        j0 = np.clip(np.searchsorted(terrain.y, y_lo, side="right") - 1, 0, terrain.ny - 2)
        j1 = np.clip(np.searchsorted(terrain.y, y_hi, side="right") - 1, 0, terrain.ny - 2)
        same_cell = (i0 == i1) & (j0 == j1)
        strictly_above_same = same_cell & (z_lo > z_cell_max[j0, i0] + 1e-3)
        for pos in np.nonzero(strictly_above_same)[0]:
            idx_e = int(nv_idx[pos])
            emit_seg(
                float(p0_all[idx_e, 0]),
                float(p0_all[idx_e, 1]),
                float(p0_all[idx_e, 2]),
                float(p1_all[idx_e, 0]),
                float(p1_all[idx_e, 1]),
                float(p1_all[idx_e, 2]),
                bool(sel_sof[idx_e]),
            )
        slow_pos = np.nonzero(~strictly_above_same)[0]
        for pos in slow_pos:
            idx_e = int(nv_idx[pos])
            ci0, ci1, cj0, cj1 = int(i0[pos]), int(i1[pos]), int(j0[pos]), int(j1[pos])
            if float(z_lo[pos]) > float(z_cell_max[cj0 : cj1 + 1, ci0 : ci1 + 1].max()) + 1e-3:
                emit_seg(
                    float(p0_all[idx_e, 0]),
                    float(p0_all[idx_e, 1]),
                    float(p0_all[idx_e, 2]),
                    float(p1_all[idx_e, 0]),
                    float(p1_all[idx_e, 1]),
                    float(p1_all[idx_e, 2]),
                    bool(sel_sof[idx_e]),
                )
            else:
                is_sof = bool(sel_sof[idx_e])
                for qa, qb in terrain.clip_edge_above_terrain(p0_all[idx_e], p1_all[idx_e]):
                    emit_seg(
                        float(qa[0]),
                        float(qa[1]),
                        float(qa[2]),
                        float(qb[0]),
                        float(qb[1]),
                        float(qb[2]),
                        is_sof,
                    )

    verts_arr = np.asarray(out_verts, dtype=np.float64) if out_verts else np.empty((0, 3), dtype=np.float64)
    edges_arr = np.asarray(out_edges, dtype=np.int32) if out_edges else np.empty((0, 2), dtype=np.int32)
    return (
        verts_arr,
        edges_arr,
        {
            "raw_sharp_edges": int(len(sel)),
            "excluded_acute_knife_edges": n_acute_knife,
            "excluded_short_sliver_segments": n_short_sliver_dropped,
            "min_dihedral_deg": float(min_dihedral_deg),
            "max_dihedral_deg": float(max_dihedral_deg),
            "min_segment_len_m": float(min_segment_len_m),
            "soffit_raw_edges": n_soffit_raw,
            "soffit_above_ground_segments": int(soffit_segs_kept),
            "soffit_above_ground_length_m": round(soffit_len_m, 3),
            "above_ground_vertices": int(len(verts_arr)),
            "above_ground_segments": int(len(edges_arr)),
            "total_length_m": round(total_len, 3),
        },
    )


def write_feature_obj(
    verts: np.ndarray,
    edges: np.ndarray,
    obj_path: pathlib.Path,
    comment: str = "Geo2CFD above-ground sharp feature edges",
) -> None:
    obj_path.parent.mkdir(parents=True, exist_ok=True)
    with obj_path.open("w", encoding="ascii") as f:
        if comment:
            f.write(f"# {comment}\n")
        f.write(f"# vertices={len(verts)} edges={len(edges)}\n")
        for x, y, z in verts:
            f.write(f"v {float(x):.6f} {float(y):.6f} {float(z):.6f}\n")
        for a, b in edges:
            f.write(f"l {int(a) + 1} {int(b) + 1}\n")
