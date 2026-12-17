#!/usr/bin/env python3
"""Run Geo2CFD real-world showcases: fetch -> build --offline -> verify --full -> render PNGs."""
from __future__ import annotations

import json
import pathlib
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors
import numpy as np
import pyarrow.parquet as pq
from shapely import from_wkb

from geo2cfd.config import ProjectConfig
from geo2cfd.constants import CANONICAL_FILES, ROLE_FACADE, ROLE_ROOF, ROLE_SOFFIT
from geo2cfd.contracts.audit import VerificationLevel
from geo2cfd.fetch import fetch_project_inputs
from geo2cfd.pipeline import build_project
from geo2cfd.verify import verify_artifact_directory
from geo2cfd.verify.stl import read_binary_stl

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SHOWCASE_DOCS_DIR = REPO_ROOT / "docs" / "showcases"


def _iso_camera_basis(elev_deg: float = 30.0, azim_deg: float = -52.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return right, up, view_dir (pointing toward camera) unit vectors for orthographic isometric projection."""
    el = np.deg2rad(elev_deg)
    az = np.deg2rad(azim_deg)
    view_dir = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], dtype=np.float64)
    view_dir /= np.linalg.norm(view_dir)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(world_up, view_dir)
    right /= np.linalg.norm(right)
    up = np.cross(view_dir, right)
    up /= np.linalg.norm(up)
    return right, up, view_dir


def _build_terrain_height_grid(t_verts: np.ndarray) -> tuple[float, float, float, float, np.ndarray]:
    """Reconstruct exact south-up regular grid (x0, dx, y0, dy, z_grid) from terrain.stl vertices."""
    pts = t_verts.reshape(-1, 3)
    xs = np.unique(np.round(pts[:, 0], 4))
    ys = np.unique(np.round(pts[:, 1], 4))
    z_grid = np.full((len(ys), len(xs)), float(pts[:, 2].min()), dtype=np.float64)
    ix = np.searchsorted(xs, np.round(pts[:, 0], 4))
    iy = np.searchsorted(ys, np.round(pts[:, 1], 4))
    valid = (ix < len(xs)) & (iy < len(ys))
    z_grid[iy[valid], ix[valid]] = pts[valid, 2]
    x0 = float(xs[0])
    y0 = float(ys[0])
    dx = float((xs[-1] - xs[0]) / max(len(xs) - 1, 1)) if len(xs) > 1 else 1.0
    dy = float((ys[-1] - ys[0]) / max(len(ys) - 1, 1)) if len(ys) > 1 else 1.0
    return x0, dx, y0, dy, np.ascontiguousarray(z_grid, dtype=np.float64)


def _rasterize_triangles_zbuffer(
    sx: np.ndarray,
    sy: np.ndarray,
    sz: np.ndarray,
    world_xyz: np.ndarray,
    is_building: np.ndarray,
    v_rgb: np.ndarray,
    width: int,
    height: int,
    bg_rgb: tuple[float, float, float],
    terr_grid_params: tuple[float, float, float, float, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Exact per-pixel Z-buffer orthographic triangle rasterizer with Gouraud interpolation and above-terrain clipping.

    Draws 100% of triangles (zero truncation), interpolates height-shaded colors across vertical
    facade diagonals, and clips buried building foundation pixels strictly below ``terrain.stl``.
    """
    img = np.empty((height, width, 3), dtype=np.float32)
    img[:, :, 0] = bg_rgb[0]
    img[:, :, 1] = bg_rgb[1]
    img[:, :, 2] = bg_rgb[2]
    zbuf = np.full((height, width), -np.inf, dtype=np.float32)

    sx64 = np.ascontiguousarray(sx, dtype=np.float64)
    sy64 = np.ascontiguousarray(sy, dtype=np.float64)
    sz64 = np.ascontiguousarray(sz, dtype=np.float64)
    wxyz64 = np.ascontiguousarray(world_xyz, dtype=np.float64)
    is_b = np.ascontiguousarray(is_building, dtype=np.uint8)
    rgb32 = np.ascontiguousarray(v_rgb, dtype=np.float32)  # (N, 3, 3) per-vertex RGB
    tx0, tdx, ty0, tdy, tz_grid = terr_grid_params
    t_ny, t_nx = tz_grid.shape

    try:
        from numba import njit  # type: ignore

        @njit(cache=True)
        def _eval_terr_z(wx, wy, x0, dx, y0, dy, zg, nx, ny):
            fx = (wx - x0) / dx
            fy = (wy - y0) / dy
            if fx < 0.0:
                fx = 0.0
            elif fx > nx - 1:
                fx = float(nx - 1)
            if fy < 0.0:
                fy = 0.0
            elif fy > ny - 1:
                fy = float(ny - 1)
            ix = int(np.floor(fx))
            iy = int(np.floor(fy))
            if ix >= nx - 1:
                ix = nx - 2
            if iy >= ny - 1:
                iy = ny - 2
            if ix < 0:
                ix = 0
            if iy < 0:
                iy = 0
            u = fx - ix
            v = fy - iy
            z00 = zg[iy, ix]
            z10 = zg[iy, ix + 1]
            z01 = zg[iy + 1, ix]
            z11 = zg[iy + 1, ix + 1]
            # Exact main-diagonal triangle interpolation matching TerrainSurface
            if u >= v:
                return z00 + u * (z10 - z00) + v * (z11 - z10)
            return z00 + u * (z11 - z01) + v * (z01 - z00)

        @njit(cache=True)
        def _jit_raster_gouraud(
            sx_a, sy_a, sz_a, wxyz_a, is_b_a, rgb_a, out_img, out_z, w, h, x0, dx, y0, dy, zg, nx, ny
        ):
            n_t = sx_a.shape[0]
            for i in range(n_t):
                x0s, x1s, x2s = sx_a[i, 0], sx_a[i, 1], sx_a[i, 2]
                y0s, y1s, y2s = sy_a[i, 0], sy_a[i, 1], sy_a[i, 2]
                area = (x1s - x0s) * (y2s - y0s) - (y1s - y0s) * (x2s - x0s)
                if abs(area) < 1e-9:
                    continue
                inv_a = 1.0 / area
                min_x = int(np.floor(min(x0s, min(x1s, x2s))))
                max_x = int(np.ceil(max(x0s, max(x1s, x2s))))
                min_y = int(np.floor(min(y0s, min(y1s, y2s))))
                max_y = int(np.ceil(max(y0s, max(y1s, y2s))))
                if max_x < 0 or min_x >= w or max_y < 0 or min_y >= h:
                    continue
                if min_x < 0:
                    min_x = 0
                if max_x >= w:
                    max_x = w - 1
                if min_y < 0:
                    min_y = 0
                if max_y >= h:
                    max_y = h - 1
                z0, z1, z2 = sz_a[i, 0], sz_a[i, 1], sz_a[i, 2]
                wx0, wy0, wz0 = wxyz_a[i, 0, 0], wxyz_a[i, 0, 1], wxyz_a[i, 0, 2]
                wx1, wy1, wz1 = wxyz_a[i, 1, 0], wxyz_a[i, 1, 1], wxyz_a[i, 1, 2]
                wx2, wy2, wz2 = wxyz_a[i, 2, 0], wxyz_a[i, 2, 1], wxyz_a[i, 2, 2]
                clip_terr = is_b_a[i] == 1
                r0, g0, b0 = rgb_a[i, 0, 0], rgb_a[i, 0, 1], rgb_a[i, 0, 2]
                r1, g1, b1 = rgb_a[i, 1, 0], rgb_a[i, 1, 1], rgb_a[i, 1, 2]
                r2, g2, b2 = rgb_a[i, 2, 0], rgb_a[i, 2, 1], rgb_a[i, 2, 2]
                for py in range(min_y, max_y + 1):
                    cy = py + 0.5
                    for px in range(min_x, max_x + 1):
                        cx = px + 0.5
                        w0 = ((x1s - cx) * (y2s - cy) - (y1s - cy) * (x2s - cx)) * inv_a
                        w1 = ((x2s - cx) * (y0s - cy) - (y2s - cy) * (x0s - cx)) * inv_a
                        w2 = 1.0 - w0 - w1
                        if w0 >= -1e-6 and w1 >= -1e-6 and w2 >= -1e-6:
                            if clip_terr:
                                wz = w0 * wz0 + w1 * wz1 + w2 * wz2
                                wx = w0 * wx0 + w1 * wx1 + w2 * wx2
                                wy = w0 * wy0 + w1 * wy1 + w2 * wy2
                                zt = _eval_terr_z(wx, wy, x0, dx, y0, dy, zg, nx, ny)
                                if wz < zt - 0.02:
                                    continue
                            zv = np.float32(w0 * z0 + w1 * z1 + w2 * z2)
                            if zv > out_z[py, px]:
                                out_z[py, px] = zv
                                out_img[py, px, 0] = np.float32(w0 * r0 + w1 * r1 + w2 * r2)
                                out_img[py, px, 1] = np.float32(w0 * g0 + w1 * g1 + w2 * g2)
                                out_img[py, px, 2] = np.float32(w0 * b0 + w1 * b1 + w2 * b2)

        _jit_raster_gouraud(
            sx64, sy64, sz64, wxyz64, is_b, rgb32, img, zbuf, width, height, tx0, tdx, ty0, tdy, tz_grid, t_nx, t_ny
        )
        return img, zbuf
    except Exception:
        pass

    # Pure-NumPy fallback (exact per-pixel Z-buffer with above-terrain clipping)
    x0s, x1s, x2s = sx64[:, 0], sx64[:, 1], sx64[:, 2]
    y0s, y1s, y2s = sy64[:, 0], sy64[:, 1], sy64[:, 2]
    z0, z1, z2 = sz64[:, 0], sz64[:, 1], sz64[:, 2]
    areas = (x1s - x0s) * (y2s - y0s) - (y1s - y0s) * (x2s - x0s)
    valid_ids = np.nonzero(np.abs(areas) >= 1e-9)[0]
    for i in valid_ids:
        inv_a = 1.0 / areas[i]
        ix0 = max(0, int(np.floor(min(x0s[i], x1s[i], x2s[i]))))
        ix1 = min(width - 1, int(np.ceil(max(x0s[i], x1s[i], x2s[i]))))
        iy0 = max(0, int(np.floor(min(y0s[i], y1s[i], y2s[i]))))
        iy1 = min(height - 1, int(np.ceil(max(y0s[i], y1s[i], y2s[i]))))
        if ix1 < ix0 or iy1 < iy0:
            continue
        xs = np.arange(ix0, ix1 + 1, dtype=np.float64)[None, :] + 0.5
        ys = np.arange(iy0, iy1 + 1, dtype=np.float64)[:, None] + 0.5
        w0 = ((x1s[i] - xs) * (y2s[i] - ys) - (y1s[i] - ys) * (x2s[i] - xs)) * inv_a
        w1 = ((x2s[i] - xs) * (y0s[i] - ys) - (y2s[i] - ys) * (x0s[i] - xs)) * inv_a
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not np.any(inside):
            continue
        if is_b[i] == 1:
            wx = w0 * wxyz64[i, 0, 0] + w1 * wxyz64[i, 1, 0] + w2 * wxyz64[i, 2, 0]
            wy = w0 * wxyz64[i, 0, 1] + w1 * wxyz64[i, 1, 1] + w2 * wxyz64[i, 2, 1]
            wz = w0 * wxyz64[i, 0, 2] + w1 * wxyz64[i, 1, 2] + w2 * wxyz64[i, 2, 2]
            fx = np.clip((wx - tx0) / tdx, 0.0, t_nx - 1.000001)
            fy = np.clip((wy - ty0) / tdy, 0.0, t_ny - 1.000001)
            gx = np.clip(np.floor(fx).astype(np.int32), 0, max(t_nx - 2, 0))
            gy = np.clip(np.floor(fy).astype(np.int32), 0, max(t_ny - 2, 0))
            u = fx - gx
            v = fy - gy
            z00 = tz_grid[gy, gx]
            z10 = tz_grid[gy, np.minimum(gx + 1, t_nx - 1)]
            z01 = tz_grid[np.minimum(gy + 1, t_ny - 1), gx]
            z11 = tz_grid[np.minimum(gy + 1, t_ny - 1), np.minimum(gx + 1, t_nx - 1)]
            zt = np.where(u >= v, z00 + u * (z10 - z00) + v * (z11 - z10), z00 + u * (z11 - z01) + v * (z01 - z00))
            inside &= wz >= zt - 0.02
            if not np.any(inside):
                continue
        zv = (w0 * z0[i] + w1 * z1[i] + w2 * z2[i]).astype(np.float32)
        sub_z = zbuf[iy0 : iy1 + 1, ix0 : ix1 + 1]
        upd = inside & (zv > sub_z)
        if np.any(upd):
            sub_z[upd] = zv[upd]
            c_interp = (
                w0[upd, None] * rgb32[i, 0]
                + w1[upd, None] * rgb32[i, 1]
                + w2[upd, None] * rgb32[i, 2]
            ).astype(np.float32)
            img[iy0 : iy1 + 1, ix0 : ix1 + 1][upd] = c_interp
    return img, zbuf


def _rasterize_segments_zbuffer(
    seg_x: np.ndarray,
    seg_y: np.ndarray,
    seg_z: np.ndarray,
    img: np.ndarray,
    zbuf: np.ndarray,
    line_rgb: tuple[float, float, float],
    alpha: float = 0.45,
    z_bias: float = 0.35,
) -> None:
    """Draw depth-tested 3D sharp feature segments onto an existing Z-buffer image."""
    h, w = zbuf.shape
    rgb = np.array(line_rgb, dtype=np.float32)
    try:
        from numba import njit  # type: ignore

        @njit(cache=True)
        def _jit_lines(sx, sy, sz, out_img, out_z, lr, lg, lb, al, zb, w_i, h_i):
            n_s = sx.shape[0]
            for i in range(n_s):
                x0, x1 = sx[i, 0], sx[i, 1]
                y0, y1 = sy[i, 0], sy[i, 1]
                z0, z1 = sz[i, 0], sz[i, 1]
                steps = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
                if steps > 4000:
                    steps = 4000
                for s in range(steps + 1):
                    t = s / steps
                    px = int(x0 + t * (x1 - x0))
                    py = int(y0 + t * (y1 - y0))
                    if 0 <= px < w_i and 0 <= py < h_i:
                        zv = np.float32(z0 + t * (z1 - z0) + zb)
                        if zv >= out_z[py, px]:
                            out_img[py, px, 0] = (1.0 - al) * out_img[py, px, 0] + al * lr
                            out_img[py, px, 1] = (1.0 - al) * out_img[py, px, 1] + al * lg
                            out_img[py, px, 2] = (1.0 - al) * out_img[py, px, 2] + al * lb

        _jit_lines(
            np.ascontiguousarray(seg_x, dtype=np.float64),
            np.ascontiguousarray(seg_y, dtype=np.float64),
            np.ascontiguousarray(seg_z, dtype=np.float64),
            img,
            zbuf,
            np.float32(rgb[0]),
            np.float32(rgb[1]),
            np.float32(rgb[2]),
            np.float32(alpha),
            np.float32(z_bias),
            w,
            h,
        )
        return
    except Exception:
        pass

    for i in range(len(seg_x)):
        x0, x1 = seg_x[i, 0], seg_x[i, 1]
        y0, y1 = seg_y[i, 0], seg_y[i, 1]
        z0, z1 = seg_z[i, 0], seg_z[i, 1]
        steps = min(4000, int(max(abs(x1 - x0), abs(y1 - y0))) + 1)
        t = np.linspace(0.0, 1.0, steps + 1)
        px = (x0 + t * (x1 - x0)).astype(np.int32)
        py = (y0 + t * (y1 - y0)).astype(np.int32)
        zv = (z0 + t * (z1 - z0) + z_bias).astype(np.float32)
        ok = (px >= 0) & (px < w) & (py >= 0) & (py < h)
        px, py, zv = px[ok], py[ok], zv[ok]
        vis = zv >= zbuf[py, px]
        if np.any(vis):
            px, py = px[vis], py[vis]
            img[py, px] = (1.0 - alpha) * img[py, px] + alpha * rgb


def _load_obj_segments(obj_path: pathlib.Path) -> np.ndarray:
    """Parse ``buildings_above.obj`` into (M, 2, 3) float64 line segments."""
    if not obj_path.exists():
        return np.empty((0, 2, 3), dtype=np.float64)
    verts: list[tuple[float, float, float]] = []
    segs: list[tuple[int, int]] = []
    for line in obj_path.read_text(encoding="ascii", errors="ignore").splitlines():
        if line.startswith("v "):
            parts = line.split()
            if len(parts) >= 4:
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif line.startswith("l "):
            parts = line.split()
            if len(parts) >= 3:
                segs.append((int(parts[1]) - 1, int(parts[2]) - 1))
    if not verts or not segs:
        return np.empty((0, 2, 3), dtype=np.float64)
    va = np.asarray(verts, dtype=np.float64)
    sa = np.asarray(segs, dtype=np.int64)
    return va[sa]


def render_urban_showcase(
    out_dir: pathlib.Path,
    png_path: pathlib.Path,
    title: str,
    subtitle: str,
    *,
    elev_deg: float = 30.0,
    azim_deg: float = -52.0,
) -> None:
    """Create a publication-grade 2-panel (planform height map + exact Z-buffered 3D isometric render) PNG."""
    with read_binary_stl(out_dir / CANONICAL_FILES["buildings_stl"]) as bstl:
        b_verts = np.asarray(bstl.records["vertices"], dtype=np.float64)
        b_nrms = np.asarray(bstl.records["normal"], dtype=np.float64)
    with read_binary_stl(out_dir / CANONICAL_FILES["terrain_stl"]) as tstl:
        t_verts = np.asarray(tstl.records["vertices"], dtype=np.float64)
        t_nrms = np.asarray(tstl.records["normal"], dtype=np.float64)

    roles = np.frombuffer((out_dir / CANONICAL_FILES["buildings_roles"]).read_bytes(), dtype=np.uint8)
    cat = pq.read_table(out_dir / CANONICAL_FILES["buildings_catalog"]).to_pylist()

    fig = plt.figure(figsize=(14.8, 6.4), dpi=160, facecolor="#0f172a")
    fig.suptitle(title, color="#f8fafc", fontsize=14, fontweight="bold", y=0.97)
    fig.text(0.5, 0.922, subtitle, color="#94a3b8", fontsize=9.5, ha="center")

    # Left panel: Planform building height map + terrain elevation contour
    ax1 = fig.add_subplot(1, 2, 1, facecolor="#111827")
    t_pts = t_verts.reshape(-1, 3)
    t_zmin, t_zmax = float(t_pts[:, 2].min()), float(t_pts[:, 2].max())
    if t_zmax - t_zmin > 0.5:
        xs = np.unique(np.round(t_pts[:, 0], 3))
        ys = np.unique(np.round(t_pts[:, 1], 3))
        if len(xs) > 1 and len(ys) > 1:
            z_img = np.full((len(ys), len(xs)), np.nan)
            ix = np.searchsorted(xs, np.round(t_pts[:, 0], 3))
            iy = np.searchsorted(ys, np.round(t_pts[:, 1], 3))
            valid = (ix < len(xs)) & (iy < len(ys))
            z_img[iy[valid], ix[valid]] = t_pts[valid, 2]
            ax1.imshow(
                z_img,
                origin="lower",
                extent=[xs[0], xs[-1], ys[0], ys[-1]],
                cmap="terrain",
                alpha=0.45,
                aspect="equal",
            )

    heights_agl = [max(float(r["z_top_m"]) - float(r["ground_reference_m"]), 3.0) for r in cat]
    h_max = max(heights_agl) if heights_agl else 50.0
    norm = colors.Normalize(vmin=0.0, vmax=max(60.0, min(h_max, 350.0)))
    cmap = cm.plasma

    for r, h in zip(cat, heights_agl):
        g = from_wkb(r["footprint_wkb"])
        polys = [g] if g.geom_type == "Polygon" else list(g.geoms)
        col = cmap(norm(h))
        for p in polys:
            xy = np.asarray(p.exterior.coords)
            ax1.fill(xy[:, 0], xy[:, 1], facecolor=col, edgecolor="#e2e8f0", linewidth=0.25, alpha=0.92)
            for hole in p.interiors:
                hxy = np.asarray(hole.coords)
                ax1.fill(hxy[:, 0], hxy[:, 1], facecolor="#111827", edgecolor="#94a3b8", linewidth=0.2, alpha=1.0)

    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax1, fraction=0.042, pad=0.02)
    cb.set_label("Building height AGL (m)", color="#e2e8f0", fontsize=9)
    cb.ax.yaxis.set_tick_params(color="#cbd5e1", labelcolor="#cbd5e1", labelsize=8)
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_title("Planform Footprints & Ground Elevation", color="#e2e8f0", fontsize=10.5, pad=8)
    ax1.set_xlabel("Local X (m)", color="#cbd5e1", fontsize=9)
    ax1.set_ylabel("Local Y (m)", color="#cbd5e1", fontsize=9)
    ax1.tick_params(colors="#94a3b8", labelsize=8)
    for sp in ax1.spines.values():
        sp.set_color("#334155")

    # Right panel: Exact per-pixel Z-buffered 3D orthographic isometric render (100% of triangles!)
    ax2 = fig.add_subplot(1, 2, 2, facecolor="#0f172a")
    vis_mask = (roles == ROLE_ROOF) | (roles == ROLE_FACADE) | (roles == ROLE_SOFFIT)
    v_vis = b_verts[vis_mask]
    n_vis = b_nrms[vis_mask]
    r_vis = roles[vis_mask]

    # Combine 100% of terrain triangles + 100% of visible building triangles into a single Z-buffer pass
    light1 = np.array([0.48, -0.58, 0.66], dtype=np.float64)
    light1 /= np.linalg.norm(light1)
    light2 = np.array([-0.55, 0.35, 0.75], dtype=np.float64)
    light2 /= np.linalg.norm(light2)

    # Terrain per-vertex shading (subtle hypsometric slate-blue gradient + hillshade)
    t_shade = np.clip(
        0.42
        + 0.45 * np.maximum(0.0, np.einsum("ij,j->i", t_nrms, light1))
        + 0.18 * np.maximum(0.0, np.einsum("ij,j->i", t_nrms, light2)),
        0.28,
        1.05,
    )
    t_elev_v = np.clip((t_verts[:, :, 2] - t_zmin) / max(t_zmax - t_zmin, 1.0), 0.0, 1.0)
    t_base_v = np.stack(
        [
            0.16 + 0.12 * t_elev_v,
            0.23 + 0.14 * t_elev_v,
            0.31 + 0.10 * t_elev_v,
        ],
        axis=-1,
    )
    t_rgb = np.clip(t_base_v * t_shade[:, None, None], 0.0, 1.0)

    # Building per-vertex height color * per-face directional lighting (eliminates diagonal facade banding!)
    b_shade = np.clip(
        0.34
        + 0.56 * np.maximum(0.0, np.einsum("ij,j->i", n_vis, light1))
        + 0.18 * np.maximum(0.0, np.einsum("ij,j->i", n_vis, light2)),
        0.24,
        1.08,
    )
    role_boost = np.where(r_vis == ROLE_ROOF, 1.06, np.where(r_vis == ROLE_SOFFIT, 0.72, 0.96))
    z_vert_rel = np.clip(v_vis[:, :, 2] - t_zmin, 0.0, None)
    b_base_v = cmap(norm(z_vert_rel))[:, :, :3]
    b_rgb = np.clip(b_base_v * (b_shade * role_boost)[:, None, None], 0.0, 1.0)

    all_tris = np.concatenate([t_verts, v_vis], axis=0)
    all_rgb = np.concatenate([t_rgb, b_rgb], axis=0)
    is_bldg_flags = np.concatenate(
        [np.zeros(len(t_verts), dtype=np.uint8), np.ones(len(v_vis), dtype=np.uint8)], axis=0
    )
    terr_grid_params = _build_terrain_height_grid(t_verts)

    # Camera projection
    right, up, view_dir = _iso_camera_basis(elev_deg=elev_deg, azim_deg=azim_deg)
    all_pts = all_tris.reshape(-1, 3)
    center = np.array(
        [
            0.5 * (all_pts[:, 0].min() + all_pts[:, 0].max()),
            0.5 * (all_pts[:, 1].min() + all_pts[:, 1].max()),
            0.5 * (all_pts[:, 2].min() + all_pts[:, 2].max()),
        ],
        dtype=np.float64,
    )
    shifted = all_tris - center[None, None, :]
    px_cam = np.einsum("ijk,k->ij", shifted, right)
    py_cam = np.einsum("ijk,k->ij", shifted, up)
    pz_cam = np.einsum("ijk,k->ij", shifted, view_dir)

    # 2x supersampled exact Z-buffer rasterization (clipped strictly above terrain.stl)
    ss = 2
    out_w, out_h = 960, 760
    rw, rh = out_w * ss, out_h * ss
    pad = 0.055
    u_min, u_max = float(px_cam.min()), float(px_cam.max())
    v_min, v_max = float(py_cam.min()), float(py_cam.max())
    u_span = max(u_max - u_min, 1.0)
    v_span = max(v_max - v_min, 1.0)
    scale = min((rw * (1.0 - 2.0 * pad)) / u_span, (rh * (1.0 - 2.0 * pad)) / v_span)
    u_mid = 0.5 * (u_min + u_max)
    v_mid = 0.5 * (v_min + v_max)

    sx = (px_cam - u_mid) * scale + 0.5 * rw
    sy = 0.5 * rh - (py_cam - v_mid) * scale

    bg_rgb = (15.0 / 255.0, 23.0 / 255.0, 42.0 / 255.0)
    img_hi, zbuf_hi = _rasterize_triangles_zbuffer(
        sx, sy, pz_cam, all_tris, is_bldg_flags, all_rgb, rw, rh, bg_rgb, terr_grid_params
    )

    # Overlay depth-tested above-ground sharp building feature edges for crisp CAD-like definition
    feat_segs = _load_obj_segments(out_dir / CANONICAL_FILES["features_obj"])
    if len(feat_segs) > 0:
        f_sh = feat_segs - center[None, None, :]
        fx = (np.einsum("ijk,k->ij", f_sh, right) - u_mid) * scale + 0.5 * rw
        fy = 0.5 * rh - (np.einsum("ijk,k->ij", f_sh, up) - v_mid) * scale
        fz = np.einsum("ijk,k->ij", f_sh, view_dir)
        _rasterize_segments_zbuffer(fx, fy, fz, img_hi, zbuf_hi, line_rgb=(0.06, 0.09, 0.15), alpha=0.48, z_bias=0.45)

    # 2x2 box filter downsample for clean anti-aliasing
    img_aa = img_hi.reshape(out_h, ss, out_w, ss, 3).mean(axis=(1, 3))
    ax2.imshow(np.clip(img_aa, 0.0, 1.0), interpolation="bilinear")
    ax2.set_axis_off()

    # Crisp 3D orientation triad & exact triangle count caption (no hidden truncation!)
    triad_o = np.array([out_w * 0.085, out_h * 0.87])
    triad_len = 52.0
    for axis_vec, lbl, col, lbl_scale in (
        (np.array([1.0, 0.0, 0.0]), "+X (E)", "#38bdf8", 1.42),
        (np.array([0.0, 1.0, 0.0]), "+Y (N)", "#4ade80", 1.48),
        (np.array([0.0, 0.0, 1.0]), "+Z", "#facc15", 1.28),
    ):
        du = float(np.dot(axis_vec, right)) * triad_len
        dv = -float(np.dot(axis_vec, up)) * triad_len
        ax2.annotate(
            "",
            xy=(triad_o[0] + du, triad_o[1] + dv),
            xytext=(triad_o[0], triad_o[1]),
            arrowprops={"arrowstyle": "->", "color": col, "lw": 1.5},
        )
        ax2.text(
            triad_o[0] + du * lbl_scale,
            triad_o[1] + dv * lbl_scale,
            lbl,
            color=col,
            fontsize=7.8,
            ha="center",
            va="center",
            fontweight="bold",
        )

    ax2.text(
        0.985,
        0.02,
        f"Exact Z-buffer (above-terrain clip): 100% of {len(v_vis):,} building tris + {len(t_verts):,} terrain tris",
        transform=ax2.transAxes,
        color="#94a3b8",
        fontsize=7.5,
        ha="right",
        va="bottom",
    )
    ax2.set_title("3D Watertight Stepped Shells (Exact Z-Buffer Isometric)", color="#e2e8f0", fontsize=10.5, pad=8)

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.90])
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def render_regional_showcase(
    full_dir: pathlib.Path,
    reg_dir: pathlib.Path,
    png_path: pathlib.Path,
    title: str,
    subtitle: str,
) -> None:
    """Render 2-panel regional showcase: Explicit vs Removed inventory + 250 m residual z0 map."""
    ret_cat = pq.read_table(reg_dir / "buildings_retained_catalog.parquet").to_pylist()
    rem_cat = pq.read_table(reg_dir / "buildings_removed_catalog.parquet").to_pylist()
    tiles = pq.read_table(reg_dir / "z0_residual_tiles.parquet").to_pylist()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.2), dpi=160, facecolor="#0f172a")
    fig.suptitle(title, color="#f8fafc", fontsize=14, fontweight="bold", y=0.97)
    fig.text(0.5, 0.922, subtitle, color="#94a3b8", fontsize=9.5, ha="center")

    # Left: Explicit retained (cyan/amber) vs Removed (muted slate)
    ax1.set_facecolor("#111827")
    rem_xy = []
    for r in rem_cat:
        g = from_wkb(r["footprint_wkb"])
        c = g.centroid
        rem_xy.append((c.x, c.y))
    ret_xy = []
    for r in ret_cat:
        g = from_wkb(r["footprint_wkb"])
        c = g.centroid
        ret_xy.append((c.x, c.y))

    if rem_xy:
        a = np.asarray(rem_xy)
        ax1.scatter(a[:, 0], a[:, 1], s=1.2, c="#475569", alpha=0.55, label=f"Removed -> residual z0 ({len(rem_xy):,})")
    if ret_xy:
        b = np.asarray(ret_xy)
        ax1.scatter(b[:, 0], b[:, 1], s=2.2, c="#38bdf8", alpha=0.85, label=f"Retained explicit STL ({len(ret_xy):,})")
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_title("Disjoint Explicit / Removed Building Partition", color="#e2e8f0", fontsize=10.5)
    ax1.set_xlabel("Local X (m)", color="#cbd5e1", fontsize=9)
    ax1.set_ylabel("Local Y (m)", color="#cbd5e1", fontsize=9)
    ax1.tick_params(colors="#94a3b8", labelsize=8)
    leg = ax1.legend(loc="upper right", facecolor="#1e293b", edgecolor="#334155", labelcolor="#f1f5f9", fontsize=8.5)
    for sp in ax1.spines.values():
        sp.set_color("#334155")

    # Right: Residual-only Macdonald z0 grid
    ax2.set_facecolor("#111827")
    txs = [int(t["tx_idx"]) for t in tiles]
    tys = [int(t["ty_idx"]) for t in tiles]
    nx, ny = max(txs) + 1, max(tys) + 1
    z0_grid = np.zeros((ny, nx), dtype=np.float64)
    xs_c = np.zeros(nx)
    ys_c = np.zeros(ny)
    for t in tiles:
        tx, ty = int(t["tx_idx"]), int(t["ty_idx"])
        z0_grid[ty, tx] = float(t["z0_macdonald_raw_m"])
        xs_c[tx] = float(t["cx_local_m"])
        ys_c[ty] = float(t["cy_local_m"])

    im = ax2.imshow(
        z0_grid,
        origin="lower",
        extent=[xs_c.min() - 125, xs_c.max() + 125, ys_c.min() - 125, ys_c.max() + 125],
        cmap="inferno",
        vmin=0.0,
        vmax=max(1.5, float(np.quantile(z0_grid, 0.98))),
        aspect="equal",
    )
    cb = fig.colorbar(im, ax=ax2, fraction=0.042, pad=0.02)
    cb.set_label("Residual Macdonald z0_raw (m)", color="#e2e8f0", fontsize=9)
    cb.ax.yaxis.set_tick_params(color="#cbd5e1", labelcolor="#cbd5e1", labelsize=8)
    ax2.set_title("250 m Residual-Only Morphological Roughness (Experimental)", color="#e2e8f0", fontsize=10.5)
    ax2.set_xlabel("Local X (m)", color="#cbd5e1", fontsize=9)
    ax2.set_ylabel("Local Y (m)", color="#cbd5e1", fontsize=9)
    ax2.tick_params(colors="#94a3b8", labelsize=8)
    for sp in ax2.spines.values():
        sp.set_color("#334155")

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.90])
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def run_showcase(name: str, yaml_rel: str, title: str, *, is_regional: bool = False, skip_fetch: bool = False) -> dict:
    t0 = time.perf_counter()
    yaml_path = REPO_ROOT / yaml_rel
    cfg = ProjectConfig.from_yaml(yaml_path)
    lock_p = cfg.base_dir / "inputs.lock.json"
    if skip_fetch:
        if not lock_p.exists():
            raise FileNotFoundError(
                f"--offline was requested for showcase '{name}', but lockfile is missing: {lock_p}"
            )
        print(f"\n=== [{name}] Reusing cached inputs.lock.json (strict offline) ===", flush=True)
    else:
        print(f"\n=== [{name}] Fetching inputs ===", flush=True)
        lock_payload = fetch_project_inputs(cfg)
        print(f"  Fetched lock keys: {list(lock_payload['inputs'].keys())}", flush=True)

    print(f"=== [{name}] Building offline ===", flush=True)
    build_res = build_project(cfg, offline=True)
    print(
        f"  Built groups={build_res.groups_built}, quarantined={build_res.groups_quarantined}, "
        f"tris={build_res.total_triangles:,} in {build_res.elapsed_s:.2f}s",
        flush=True,
    )

    print(f"=== [{name}] Running independent verify --full ===", flush=True)
    # For large regional meshes (>50k tris), cap self-intersection limit high enough to run exhaustively or measure
    rep = verify_artifact_directory(
        build_res.output_dir,
        level=VerificationLevel.FULL,
        check_trimesh=(build_res.total_triangles <= 80_000),
        max_self_intersection_tris=1_000_000,
    )
    rep_dict = rep.to_dict()
    try:
        rep_dict["target_dir"] = pathlib.Path(rep_dict["target_dir"]).resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except Exception:
        pass
    SHOWCASE_DOCS_DIR.mkdir(parents=True, exist_ok=True)
    (SHOWCASE_DOCS_DIR / f"{name}_verify_report.json").write_text(
        json.dumps(rep_dict, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("  Assessments:", rep_dict["assessments"], flush=True)

    q_audit = build_res.audits.get("quarantine") or {}
    bld_q = next((c["metrics"] for c in rep_dict["checks"] if c["check"] == "buildings_stl_structure_and_quality"), {})
    gnd_m = next((c["metrics"] for c in rep_dict["checks"] if c["check"] == "buildings_grounding_exact_overlay"), {})
    summary = {
        "showcase": name,
        "recipe": yaml_rel,
        "groups_built": build_res.groups_built,
        "groups_quarantined": build_res.groups_quarantined,
        "quarantined_total_area_m2": q_audit.get("quarantined_total_area_m2", 0.0),
        "quarantined_max_height_m": q_audit.get("quarantined_max_height_m", 0.0),
        "total_triangles": build_res.total_triangles,
        "quality_metrics": {
            "bad_quality_union_tris": bld_q.get("bad_quality_union_tris"),
            "max_ar": bld_q.get("max_ar"),
            "min_angle_deg": bld_q.get("min_angle_deg"),
            "min_edge_len_m": bld_q.get("min_edge_len_m"),
        },
        "roof_clearance_metrics": {
            "roof_triangles_total": gnd_m.get("roof_triangles_total"),
            "terrain_piercing_roof_triangles": gnd_m.get("terrain_piercing_roof_triangles"),
            "affected_roof_triangle_area_m2": gnd_m.get("affected_roof_triangle_area_m2"),
            "worst_roof_pierce_m": gnd_m.get("worst_roof_pierce_m"),
            "min_roof_clearance_above_terrain_m": gnd_m.get("min_roof_clearance_above_terrain_m"),
        },
        "build_elapsed_s": build_res.elapsed_s,
        "verify_elapsed_s": rep_dict["elapsed_s"],
        "overall_acceptance": rep_dict["overall_acceptance"],
        "assessments": rep_dict["assessments"],
        "terrain_mode": build_res.manifest["terrain"]["mode"],
        "terrain_suitability": build_res.manifest["terrain"]["suitability"],
        "geometry_changes_count": build_res.manifest["buildings"]["geometry_changes_count"],
        "source_integrity": {
            "incomplete_relations_total": build_res.manifest.get("source_integrity", {}).get("incomplete_relations_total", 0),
            "incomplete_relations_in_domain": build_res.manifest.get("source_integrity", {}).get("incomplete_relations_in_domain", 0),
        },
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }

    if is_regional or cfg.regional_experimental.enabled:
        reg_dir = build_res.output_dir / "regional_experimental"
        reg_summary = build_res.audits.get("regional_experimental") or json.loads(
            (reg_dir / "regional_summary.json").read_text(encoding="utf-8")
        )
        inv_chk_d = next((c for c in rep_dict["checks"] if c["check"] == "regional_disjoint_inventory"), {})
        inv_status = str(inv_chk_d.get("status", "MISSING"))
        summary["regional_experimental"] = {
            **reg_summary,
            "independent_disjoint_inventory_status": inv_status,
            "independent_disjoint_inventory_metrics": inv_chk_d.get("metrics", {}),
        }
        print(
            "  Regional disjoint inventory:",
            inv_status,
            reg_summary.get("retained_groups"),
            "/",
            reg_summary.get("full_groups"),
            flush=True,
        )
        render_regional_showcase(
            build_res.output_dir,
            reg_dir,
            SHOWCASE_DOCS_DIR / f"{name}_render.png",
            title,
            f"Retained={reg_summary['retained_groups']:,} | Removed={reg_summary['removed_groups']:,} | "
            f"Disjoint Inventory={inv_status} | Geometry={rep_dict['assessments']['geometry_validity']}",
        )
    else:
        render_urban_showcase(
            build_res.output_dir,
            SHOWCASE_DOCS_DIR / f"{name}_render.png",
            title,
            f"Groups={build_res.groups_built:,} | Triangles={build_res.total_triangles:,} | "
            f"Geometry={rep_dict['assessments']['geometry_validity']} | "
            f"Terrain Suitability={rep_dict['assessments']['terrain_suitability']}",
        )

    (SHOWCASE_DOCS_DIR / f"{name}_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    args = list(sys.argv[1:])
    skip_fetch = "--offline" in args
    targets = [a for a in args if a != "--offline"] or [
        "futian_cbd_public",
        "manhattan_midtown",
        "hongkong_central_admiralty",
        "regional_15km_experimental",
    ]
    specs = {
        "futian_cbd_public": (
            "examples/futian_cbd_public/project.yaml",
            "Geo2CFD Showcase 1 — Shenzhen Futian CBD (Public OSM + Flat Terrain)",
            False,
        ),
        "manhattan_midtown": (
            "examples/manhattan_midtown/project.yaml",
            "Geo2CFD Showcase 2 — New York Manhattan Midtown (Imperial Units + Dense Relations)",
            False,
        ),
        "hongkong_central_admiralty": (
            "examples/hongkong_central_admiralty/project.yaml",
            "Geo2CFD Showcase 3 — Hong Kong Central–Admiralty (Guarded Copernicus DSM Override)",
            False,
        ),
        "regional_15km_experimental": (
            "examples/regional_15km_experimental/project.yaml",
            "Geo2CFD Showcase 4 — 15 km Regional Experimental Thinning & Residual Macdonald z0",
            True,
        ),
    }
    all_summaries = {}
    for t in targets:
        rel, title, is_reg = specs[t]
        all_summaries[t] = run_showcase(t, rel, title, is_regional=is_reg, skip_fetch=skip_fetch)
    print("\n=== ALL REQUESTED SHOWCASES COMPLETE ===")
    print(json.dumps(all_summaries, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
