"""Exact-affine piecewise-linear TerrainSurface matching exported float32 terrain.stl.

Design invariants:
- Immutable float32 XYZ grid matching ``terrain.stl`` triangle-for-triangle;
- Exact pixel-center affine grid supporting arbitrary local origins (domain center or SW corner);
- Four-state ``water_state`` array (LAND / WATER_INLAND / WATER_OCEAN / UNKNOWN);
- Separates exact ``(t_min, t_max)`` from configurable ``ground_reference_method``.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import pathlib
import struct

import numpy as np
import shapely
from shapely.geometry import Polygon

from geo2cfd.constants import STL_DTYPE, STL_HEADER_BYTES
from geo2cfd.contracts.domain import Extent2D, LocalTransform
from geo2cfd.contracts.terrain import GroundReferenceMethod, WaterState


@dataclass(frozen=True)
class PolygonTerrainStats:
    """Exact terrain extrema plus explicitly documented ground-reference elevation over a polygon."""

    t_min: float
    t_max: float
    t_ref: float
    ground_reference_method: GroundReferenceMethod
    water_ocean_frac: float
    water_inland_frac: float
    unknown_frac: float


def make_exact_affine_grid(
    extent_local: Extent2D,
    res_m: float,
    local_transform: LocalTransform | None = None,
) -> tuple[int, int, float, float, np.ndarray, np.ndarray, object | None]:
    """Construct exact integer-cell local grid covering ``extent_local`` + world-projected Affine."""
    if res_m <= 0.0:
        raise ValueError(f"Grid resolution must be positive, got {res_m}")
    n_cells_x = max(1, int(math.ceil(extent_local.width / res_m - 1e-12)))
    n_cells_y = max(1, int(math.ceil(extent_local.height / res_m - 1e-12)))
    nx, ny = n_cells_x + 1, n_cells_y + 1
    dx = dy = float(res_m)
    x_local = extent_local.xmin + np.arange(nx, dtype=np.float64) * dx
    y_local = extent_local.ymin + np.arange(ny, dtype=np.float64) * dy

    tf = None
    if local_transform is not None:
        from rasterio.transform import from_origin

        s = float(local_transform.horizontal_unit_to_m)
        world_x_left = (local_transform.origin_easting_m + float(x_local[0]) - 0.5 * dx) / s
        world_y_top = (local_transform.origin_northing_m + float(y_local[-1]) + 0.5 * dy) / s
        tf = from_origin(world_x_left, world_y_top, dx / s, dy / s)
    return nx, ny, dx, dy, x_local, y_local, tf


def verify_affine_roundtrip(
    x_local: np.ndarray,
    y_local: np.ndarray,
    tf: object,
    local_transform: LocalTransform,
) -> float:
    """Verify exact pixel-center affine round-trip error across corners, edges, and center."""
    nx, ny = len(x_local), len(y_local)
    test_ij = [
        (0, 0),
        (nx - 1, 0),
        (0, ny - 1),
        (nx - 1, ny - 1),
        (nx // 2, ny // 2),
        (nx // 2, 0),
        (nx // 2, ny - 1),
        (0, ny // 2),
        (nx - 1, ny // 2),
    ]
    max_err = 0.0
    for i, j in test_ij:
        row = (ny - 1) - j
        e_aff, n_aff = tf @ (i + 0.5, row + 0.5)
        lx, ly, _ = local_transform.world_to_local(float(e_aff), float(n_aff), 0.0)
        err = math.hypot(lx - float(x_local[i]), ly - float(y_local[j]))
        if err > max_err:
            max_err = err
    return max_err


def write_terrain_stl(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    z_grid: np.ndarray,
    out_path: pathlib.Path,
    header_str: str = "GEO2CFD TERRAIN UNITS=m",
) -> int:
    """Write upward-oriented binary terrain STL using canonical (00-11) diagonal."""
    ny, nx = z_grid.shape
    if len(x_arr) != nx or len(y_arr) != ny:
        raise ValueError(f"Grid shape mismatch: z={z_grid.shape}, len(x)={len(x_arr)}, len(y)={len(y_arr)}")
    if not np.all(np.isfinite(z_grid)):
        raise ValueError("Non-finite elevation in terrain grid.")

    xf = np.asarray(x_arr, dtype=np.float32)
    yf = np.asarray(y_arr, dtype=np.float32)
    zf = np.asarray(z_grid, dtype=np.float32)
    xf = np.where(xf == 0.0, np.float32(0.0), xf)
    yf = np.where(yf == 0.0, np.float32(0.0), yf)
    zf = np.where(zf == 0.0, np.float32(0.0), zf)

    XX, YY = np.meshgrid(xf, yf)
    p00 = np.stack([XX[:-1, :-1], YY[:-1, :-1], zf[:-1, :-1]], axis=-1).reshape(-1, 3)
    p10 = np.stack([XX[:-1, 1:], YY[:-1, 1:], zf[:-1, 1:]], axis=-1).reshape(-1, 3)
    p11 = np.stack([XX[1:, 1:], YY[1:, 1:], zf[1:, 1:]], axis=-1).reshape(-1, 3)
    p01 = np.stack([XX[1:, :-1], YY[1:, :-1], zf[1:, :-1]], axis=-1).reshape(-1, 3)

    verts = np.concatenate(
        [np.stack([p00, p10, p11], axis=1), np.stack([p00, p11, p01], axis=1)],
        axis=0,
    )
    n_tris = int(len(verts))

    e1 = verts[:, 1, :].astype(np.float64) - verts[:, 0, :].astype(np.float64)
    e2 = verts[:, 2, :].astype(np.float64) - verts[:, 0, :].astype(np.float64)
    nrm = np.cross(e1, e2)
    nlen = np.linalg.norm(nrm, axis=1, keepdims=True)
    if np.any(nlen <= 0.0) or np.any(nrm[:, 2] <= 0.0):
        raise ValueError("Degenerate or non-upward triangle in terrain STL.")
    nrm_f32 = (nrm / nlen).astype(np.float32)
    nrm_f32 = np.where(nrm_f32 == 0.0, np.float32(0.0), nrm_f32)

    recs = np.empty(n_tris, dtype=STL_DTYPE)
    recs["normal"] = nrm_f32
    recs["vertices"] = verts
    recs["attr"] = 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    hdr = header_str.encode("ascii", errors="ignore")[:STL_HEADER_BYTES].ljust(STL_HEADER_BYTES, b" ")
    with out_path.open("wb") as f:
        f.write(hdr)
        f.write(struct.pack("<I", n_tris))
        recs.tofile(f)
    return n_tris


class TerrainSurface:
    """Immutable float32 piecewise-linear terrain surface matching exported ``terrain.stl``."""

    def __init__(
        self,
        x_arr: np.ndarray,
        y_arr: np.ndarray,
        z_grid: np.ndarray,
        *,
        water_state: np.ndarray | None = None,
        world_z_f64: np.ndarray | None = None,
        name: str = "terrain",
    ) -> None:
        xf = np.asarray(x_arr, dtype=np.float32).copy()
        yf = np.asarray(y_arr, dtype=np.float32).copy()
        zf = np.asarray(z_grid, dtype=np.float32).copy()
        xf = np.where(xf == 0.0, np.float32(0.0), xf)
        yf = np.where(yf == 0.0, np.float32(0.0), yf)
        zf = np.where(zf == 0.0, np.float32(0.0), zf)

        if zf.ndim != 2 or zf.shape != (len(yf), len(xf)):
            raise ValueError(f"z_grid shape {zf.shape} does not match (len(y)={len(yf)}, len(x)={len(xf)}).")
        if len(xf) < 2 or len(yf) < 2:
            raise ValueError("TerrainSurface requires at least a 2x2 grid.")
        if not (np.all(np.diff(xf) > 0.0) and np.all(np.diff(yf) > 0.0)):
            raise ValueError("TerrainSurface x and y coordinates must be strictly increasing.")
        if not np.all(np.isfinite(zf)):
            raise ValueError("TerrainSurface contains NaN or Inf elevations.")

        if water_state is not None and not np.isin(water_state, (0, 1, 2, 3)).all():
            raise ValueError("water_state must contain only codes 0, 1, 2, 3.")
        self.world_z_f64 = world_z_f64  # Optional pre-quantization elevations for pit repair.
        ws = (
            np.asarray(water_state, dtype=np.uint8).copy()
            if water_state is not None
            else np.full(zf.shape, np.uint8(WaterState.LAND), dtype=np.uint8)
        )
        if ws.shape != zf.shape:
            raise ValueError(f"water_state shape {ws.shape} does not match z_grid shape {zf.shape}.")

        # Freeze backing arrays to guarantee immutability
        xf.setflags(write=False)
        yf.setflags(write=False)
        zf.setflags(write=False)
        ws.setflags(write=False)

        self.x_f32 = xf
        self.y_f32 = yf
        self.z_f32 = zf
        self.water_state = ws
        self.x = xf.astype(np.float64)
        self.y = yf.astype(np.float64)
        self.z = zf.astype(np.float64)
        self.ny, self.nx = zf.shape
        self.name = name
        self.xmin, self.xmax = float(self.x[0]), float(self.x[-1])
        self.ymin, self.ymax = float(self.y[0]), float(self.y[-1])
        self.diagonal_convention = "p00_to_p11"

    @property
    def ocean_mask(self) -> np.ndarray:
        return self.water_state == np.uint8(WaterState.WATER_OCEAN)

    @property
    def content_sha256(self) -> str:
        h = hashlib.sha256()
        h.update(self.x_f32.tobytes())
        h.update(self.y_f32.tobytes())
        h.update(self.z_f32.tobytes())
        h.update(self.water_state.tobytes())
        return h.hexdigest()

    def subset(self, x0: float, y0: float, x1: float, y1: float, name: str = "subset") -> TerrainSurface:
        ix0 = max(0, int(np.searchsorted(self.x, x0, side="right")) - 1)
        ix1 = min(self.nx - 1, int(np.searchsorted(self.x, x1, side="left")))
        iy0 = max(0, int(np.searchsorted(self.y, y0, side="right")) - 1)
        iy1 = min(self.ny - 1, int(np.searchsorted(self.y, y1, side="left")))
        return TerrainSurface(
            self.x_f32[ix0 : ix1 + 1],
            self.y_f32[iy0 : iy1 + 1],
            self.z_f32[iy0 : iy1 + 1, ix0 : ix1 + 1],
            water_state=self.water_state[iy0 : iy1 + 1, ix0 : ix1 + 1],
            name=name,
        )

    def write_stl(self, out_path: pathlib.Path, header_str: str = "GEO2CFD TERRAIN UNITS=m") -> int:
        return write_terrain_stl(self.x_f32, self.y_f32, self.z_f32, out_path, header_str)

    def eval_points(self, xs: np.ndarray, ys: np.ndarray, eps_bounds: float = 1e-4) -> np.ndarray:
        xv = np.asarray(xs, dtype=np.float64)
        yv = np.asarray(ys, dtype=np.float64)
        if xv.size == 0:
            return np.empty(0, dtype=np.float64)
        oob = (
            (xv < self.xmin - eps_bounds)
            | (xv > self.xmax + eps_bounds)
            | (yv < self.ymin - eps_bounds)
            | (yv > self.ymax + eps_bounds)
        )
        if np.any(oob):
            bad_k = int(np.nonzero(oob)[0][0])
            raise ValueError(f"OOB terrain query on '{self.name}': ({xv[bad_k]:.3f}, {yv[bad_k]:.3f})")
        xc = np.clip(xv, self.xmin, self.xmax)
        yc = np.clip(yv, self.ymin, self.ymax)
        i = np.clip(np.searchsorted(self.x, xc, side="right") - 1, 0, self.nx - 2)
        j = np.clip(np.searchsorted(self.y, yc, side="right") - 1, 0, self.ny - 2)
        u = (xc - self.x[i]) / (self.x[i + 1] - self.x[i])
        v = (yc - self.y[j]) / (self.y[j + 1] - self.y[j])
        z00 = self.z[j, i]
        z10 = self.z[j, i + 1]
        z11 = self.z[j + 1, i + 1]
        z01 = self.z[j + 1, i]
        return np.where(
            u >= v,
            z00 + u * (z10 - z00) + v * (z11 - z10),
            z00 + u * (z11 - z01) + v * (z01 - z00),
        )

    def _segment_mesh_crossings(self, x0: float, y0: float, x1: float, y1: float) -> list[float]:
        ts: list[float] = []
        dx, dy = x1 - x0, y1 - y0
        sx0, sx1 = (x0, x1) if x0 <= x1 else (x1, x0)
        sy0, sy1 = (y0, y1) if y0 <= y1 else (y1, y0)
        ix0 = max(0, int(np.searchsorted(self.x, sx0, side="right")) - 1)
        ix1 = min(self.nx - 1, int(np.searchsorted(self.x, sx1, side="left")))
        iy0 = max(0, int(np.searchsorted(self.y, sy0, side="right")) - 1)
        iy1 = min(self.ny - 1, int(np.searchsorted(self.y, sy1, side="left")))
        if abs(dx) > 1e-12:
            for xi in self.x[ix0 : ix1 + 1]:
                t = (float(xi) - x0) / dx
                if 1e-11 < t < 1.0 - 1e-11:
                    ts.append(t)
        if abs(dy) > 1e-12:
            for yj in self.y[iy0 : iy1 + 1]:
                t = (float(yj) - y0) / dy
                if 1e-11 < t < 1.0 - 1e-11:
                    ts.append(t)
        cell_ts = [0.0] + sorted(ts) + [1.0]
        diag_ts: list[float] = []
        for k in range(len(cell_ts) - 1):
            ta, tb = cell_ts[k], cell_ts[k + 1]
            if tb - ta <= 1e-12:
                continue
            tm = 0.5 * (ta + tb)
            xm, ym = x0 + tm * dx, y0 + tm * dy
            if xm < self.xmin - 1e-6 or xm > self.xmax + 1e-6 or ym < self.ymin - 1e-6 or ym > self.ymax + 1e-6:
                continue
            ci = min(max(int(np.searchsorted(self.x, xm, side="right")) - 1, 0), self.nx - 2)
            cj = min(max(int(np.searchsorted(self.y, ym, side="right")) - 1, 0), self.ny - 2)
            gx0, gx1 = float(self.x[ci]), float(self.x[ci + 1])
            gy0, gy1 = float(self.y[cj]), float(self.y[cj + 1])
            cx_w, cy_h = gx1 - gx0, gy1 - gy0
            a_coef = (x0 - gx0) / cx_w - (y0 - gy0) / cy_h
            b_coef = dx / cx_w - dy / cy_h
            if abs(b_coef) > 1e-14:
                td = -a_coef / b_coef
                if ta + 1e-11 < td < tb - 1e-11:
                    diag_ts.append(td)
        if diag_ts:
            ts.extend(diag_ts)
        return ts

    def _exact_area_weighted_mean_z(self, poly: Polygon) -> float:
        """Exact analytical integral ``(1/Area) * int_poly z(x, y) dA`` over piecewise-linear terrain triangles."""
        minx, miny, maxx, maxy = poly.bounds
        ci0 = max(0, min(self.nx - 2, int(np.searchsorted(self.x, minx, side="right")) - 1))
        ci1 = max(ci0, min(self.nx - 2, int(np.searchsorted(self.x, maxx, side="left"))))
        cj0 = max(0, min(self.ny - 2, int(np.searchsorted(self.y, miny, side="right")) - 1))
        cj1 = max(cj0, min(self.ny - 2, int(np.searchsorted(self.y, maxy, side="left"))))

        sum_za = 0.0
        sum_a = 0.0
        for cj in range(cj0, cj1 + 1):
            y0, y1 = float(self.y[cj]), float(self.y[cj + 1])
            dy = y1 - y0
            if y1 < miny - 1e-12 or y0 > maxy + 1e-12:
                continue
            for ci in range(ci0, ci1 + 1):
                x0, x1 = float(self.x[ci]), float(self.x[ci + 1])
                dx = x1 - x0
                if x1 < minx - 1e-12 or x0 > maxx + 1e-12:
                    continue
                z00 = float(self.z[cj, ci])
                z10 = float(self.z[cj, ci + 1])
                z11 = float(self.z[cj + 1, ci + 1])
                z01 = float(self.z[cj + 1, ci])

                # Lower-right triangle (p00, p10, p11): z = z00 + u*(z10-z00) + v*(z11-z10)
                t1 = Polygon([(x0, y0), (x1, y0), (x1, y1)])
                inter1 = poly.intersection(t1)
                if not inter1.is_empty:
                    ia1 = float(inter1.area)
                    if ia1 > 1e-12:
                        c1 = inter1.centroid
                        u1 = (float(c1.x) - x0) / dx
                        v1 = (float(c1.y) - y0) / dy
                        sum_za += ia1 * (z00 + u1 * (z10 - z00) + v1 * (z11 - z10))
                        sum_a += ia1

                # Upper-left triangle (p00, p11, p01): z = z00 + u*(z11-z01) + v*(z01-z00)
                t2 = Polygon([(x0, y0), (x1, y1), (x0, y1)])
                inter2 = poly.intersection(t2)
                if not inter2.is_empty:
                    ia2 = float(inter2.area)
                    if ia2 > 1e-12:
                        c2 = inter2.centroid
                        u2 = (float(c2.x) - x0) / dx
                        v2 = (float(c2.y) - y0) / dy
                        sum_za += ia2 * (z00 + u2 * (z11 - z01) + v2 * (z01 - z00))
                        sum_a += ia2

        if sum_a <= 1e-12:
            rp = poly.representative_point()
            return float(self.eval_points(np.array([rp.x]), np.array([rp.y]), eps_bounds=1e-3)[0])
        return float(sum_za / sum_a)

    def polygon_z_extrema(
        self,
        poly: Polygon,
        *,
        ground_reference_method: GroundReferenceMethod = GroundReferenceMethod.SAMPLE_MEDIAN,
        constant_reference_m: float | None = None,
    ) -> PolygonTerrainStats:
        """Compute exact ``[t_min, t_max]`` over ``poly`` plus selectable ground reference ``t_ref``."""
        minx, miny, maxx, maxy = poly.bounds
        if minx < self.xmin - 1e-3 or maxx > self.xmax + 1e-3 or miny < self.ymin - 1e-3 or maxy > self.ymax + 1e-3:
            raise ValueError(f"Polygon bounds exceed TerrainSurface '{self.name}'")

        sample_xs: list[np.ndarray] = []
        sample_ys: list[np.ndarray] = []
        rings = [np.asarray(poly.exterior.coords, dtype=np.float64)] + [
            np.asarray(r.coords, dtype=np.float64) for r in poly.interiors
        ]
        for coords in rings:
            if len(coords) < 2:
                continue
            sample_xs.append(coords[:-1, 0])
            sample_ys.append(coords[:-1, 1])
            cx_l: list[float] = []
            cy_l: list[float] = []
            for k in range(len(coords) - 1):
                x0, y0 = float(coords[k, 0]), float(coords[k, 1])
                x1, y1 = float(coords[k + 1, 0]), float(coords[k + 1, 1])
                if abs(x1 - x0) < 1e-12 and abs(y1 - y0) < 1e-12:
                    continue
                for t in self._segment_mesh_crossings(x0, y0, x1, y1):
                    cx_l.append(x0 + t * (x1 - x0))
                    cy_l.append(y0 + t * (y1 - y0))
            if cx_l:
                sample_xs.append(np.asarray(cx_l, dtype=np.float64))
                sample_ys.append(np.asarray(cy_l, dtype=np.float64))

        ix0 = int(np.searchsorted(self.x, minx, side="left"))
        ix1 = int(np.searchsorted(self.x, maxx, side="right"))
        iy0 = int(np.searchsorted(self.y, miny, side="left"))
        iy1 = int(np.searchsorted(self.y, maxy, side="right"))

        z_nodes_inside: np.ndarray | None = None
        ws_inside: np.ndarray | None = None
        if ix1 > ix0 and iy1 > iy0:
            GX, GY = np.meshgrid(self.x[ix0:ix1], self.y[iy0:iy1])
            inside = shapely.covers(poly, shapely.points(GX.ravel(), GY.ravel()))
            if np.any(inside):
                z_nodes_inside = self.z[iy0:iy1, ix0:ix1].ravel()[inside]
                ws_inside = self.water_state[iy0:iy1, ix0:ix1].ravel()[inside]

        rp = poly.representative_point()
        sample_xs.append(np.array([rp.x], dtype=np.float64))
        sample_ys.append(np.array([rp.y], dtype=np.float64))
        z_bnd = self.eval_points(np.concatenate(sample_xs), np.concatenate(sample_ys), eps_bounds=1e-3)

        if z_nodes_inside is not None and len(z_nodes_inside) > 0:
            z_all = np.concatenate([z_bnd, z_nodes_inside])
            ws_sample = ws_inside
        else:
            z_all = z_bnd
            ci = min(max(int(np.searchsorted(self.x, rp.x, side="right")) - 1, 0), self.nx - 2)
            cj = min(max(int(np.searchsorted(self.y, rp.y, side="right")) - 1, 0), self.ny - 2)
            ws_sample = self.water_state[cj : cj + 2, ci : ci + 2].ravel()

        t_min = float(np.min(z_all))
        t_max = float(np.max(z_all))

        if ground_reference_method == GroundReferenceMethod.SAMPLE_MEDIAN:
            if z_nodes_inside is not None and len(z_nodes_inside) >= 3:
                t_ref = float(np.median(z_nodes_inside))
            else:
                t_ref = float(np.median(z_all))
        elif ground_reference_method == GroundReferenceMethod.CENTROID:
            c = poly.centroid
            if poly.covers(c):
                t_ref = float(self.eval_points(np.array([c.x]), np.array([c.y]), eps_bounds=1e-3)[0])
            else:
                t_ref = float(self.eval_points(np.array([rp.x]), np.array([rp.y]), eps_bounds=1e-3)[0])
        elif ground_reference_method == GroundReferenceMethod.AREA_WEIGHTED_MEAN:
            t_ref = self._exact_area_weighted_mean_z(poly)
        elif ground_reference_method == GroundReferenceMethod.CONSTANT:
            t_ref = float(constant_reference_m) if constant_reference_m is not None else float(self.z[0, 0])
        else:
            raise ValueError(f"Unsupported ground_reference_method={ground_reference_method!r}")

        ocean_frac = float(np.mean(ws_sample == np.uint8(WaterState.WATER_OCEAN)))
        inland_frac = float(np.mean(ws_sample == np.uint8(WaterState.WATER_INLAND)))
        unknown_frac = float(np.mean(ws_sample == np.uint8(WaterState.UNKNOWN)))

        return PolygonTerrainStats(
            t_min=t_min,
            t_max=t_max,
            t_ref=t_ref,
            ground_reference_method=ground_reference_method,
            water_ocean_frac=ocean_frac,
            water_inland_frac=inland_frac,
            unknown_frac=unknown_frac,
        )

    def clip_edge_above_terrain(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        eps_z: float = 1e-4,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Clip a 3D line segment to its strictly above-terrain portions along exact grid+diagonal crossings."""
        p0 = np.asarray(p0, dtype=np.float64)
        p1 = np.asarray(p1, dtype=np.float64)
        dx, dy, dz = float(p1[0] - p0[0]), float(p1[1] - p0[1]), float(p1[2] - p0[2])
        seg_len = math.sqrt(dx * dx + dy * dy + dz * dz)
        if seg_len < 1e-9:
            return []
        if abs(dx) < 1e-11 and abs(dy) < 1e-11:
            t_g = float(self.eval_points(np.array([p0[0]]), np.array([p0[1]]), eps_bounds=1e-2)[0])
            z_lo, z_hi = (float(p0[2]), float(p1[2])) if p0[2] <= p1[2] else (float(p1[2]), float(p0[2]))
            if z_hi <= t_g + eps_z:
                return []
            za = max(z_lo, t_g)
            if z_hi - za <= 1e-5:
                return []
            return [(np.array([p0[0], p0[1], za]), np.array([p0[0], p0[1], z_hi]))]

        ts = [0.0, 1.0] + self._segment_mesh_crossings(float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1]))
        ts.sort()
        uniq_t = [ts[0]]
        for t in ts[1:]:
            if t - uniq_t[-1] > 1e-11:
                uniq_t.append(t)
        uniq_t[-1] = 1.0
        t_arr = np.asarray(uniq_t, dtype=np.float64)
        g = (p0[2] + t_arr * dz) - self.eval_points(p0[0] + t_arr * dx, p0[1] + t_arr * dy, eps_bounds=1e-2)
        kept: list[tuple[float, float]] = []
        for k in range(len(t_arr) - 1):
            ta, tb, ga, gb = float(t_arr[k]), float(t_arr[k + 1]), float(g[k]), float(g[k + 1])
            if ga <= eps_z and gb <= eps_z:
                continue
            if ga >= -eps_z and gb >= -eps_z:
                kept.append((ta, tb))
            elif ga > 0.0 and gb < 0.0:
                tr = ta + (ga / (ga - gb)) * (tb - ta)
                if tr > ta + 1e-10:
                    kept.append((ta, tr))
            elif ga < 0.0 and gb > 0.0:
                tr = ta + (ga / (ga - gb)) * (tb - ta)
                if tb > tr + 1e-10:
                    kept.append((tr, tb))
        if not kept:
            return []
        merged = [kept[0]]
        for a, b in kept[1:]:
            pa, pb = merged[-1]
            if a <= pb + 1e-9:
                merged[-1] = (pa, max(pb, b))
            else:
                merged.append((a, b))
        return [(p0 + a * (p1 - p0), p0 + b * (p1 - p0)) for a, b in merged if (b - a) * seg_len >= 1e-4]
