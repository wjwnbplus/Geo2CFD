"""Independent terrain STL verifier and actual-triangulation terrain evaluator.

Unlike regular-grid evaluators that reconstruct a grid and assume a diagonal convention
(Astra audit §6.2), ``DeliveredTerrainMesh`` evaluates elevations, exact triangle/polygon
extrema, and exact segment crossings directly against the ACTUAL delivered triangles in
``terrain.stl``. Alternate diagonals produce the true interpolated elevation of the STL.

Zero runtime imports from geo2cfd production geometry/terrain/fusion/regional modules.
"""
from __future__ import annotations

from collections import defaultdict
import math
import pathlib

import numpy as np

from geo2cfd.constants import (
    DEFAULT_DEGENERATE_TERRAIN_AREA_M2,
    DEFAULT_NORMAL_DOT_MIN,
    DEFAULT_NORMAL_LEN_TOL,
)
from geo2cfd.contracts.audit import (
    AssessmentCategory,
    CheckResult,
    CoverageInfo,
    VerificationStatus,
)
from geo2cfd.verify.stl import BinarySTLData, read_binary_stl


def _clip_polygon_halfplane_2d(
    poly: list[tuple[float, float]],
    ax: float,
    ay: float,
    bx: float,
    by: float,
    eps: float = 1e-12,
) -> list[tuple[float, float]]:
    """Sutherland-Hodgman clip of 2D polygon against left half-plane of directed edge A->B."""
    if not poly:
        return []
    ex = bx - ax
    ey = by - ay

    def _side(px: float, py: float) -> float:
        return ex * (py - ay) - ey * (px - ax)

    out: list[tuple[float, float]] = []
    n = len(poly)
    for i in range(n):
        p1x, p1y = poly[i]
        p2x, p2y = poly[(i + 1) % n]
        s1 = _side(p1x, p1y)
        s2 = _side(p2x, p2y)
        in1 = s1 >= -eps
        in2 = s2 >= -eps
        if in1 and in2:
            out.append((p2x, p2y))
        elif in1 and not in2:
            denom = s1 - s2
            if abs(denom) > 1e-30:
                t = s1 / denom
                out.append((p1x + t * (p2x - p1x), p1y + t * (p2y - p1y)))
        elif not in1 and in2:
            denom = s1 - s2
            if abs(denom) > 1e-30:
                t = s1 / denom
                out.append((p1x + t * (p2x - p1x), p1y + t * (p2y - p1y)))
            out.append((p2x, p2y))
    return out


def _polygon_area_2d(poly: list[tuple[float, float]]) -> float:
    n = len(poly)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return 0.5 * abs(s)


def _clip_convex_polygons_2d(
    subject: list[tuple[float, float]],
    clip_ccw: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    poly = subject
    m = len(clip_ccw)
    for i in range(m):
        ax, ay = clip_ccw[i]
        bx, by = clip_ccw[(i + 1) % m]
        poly = _clip_polygon_halfplane_2d(poly, ax, ay, bx, by)
        if not poly:
            return []
    return poly


class DeliveredTerrainMesh:
    """Actual-triangulation 2.5D terrain surface parsed directly from serialized ``terrain.stl``.

    Supports arbitrary triangulations (regular grids with either diagonal, mixed diagonals,
    or unstructured TINs) with exact plane interpolation and O(1) 2D grid-bucket lookup.
    """

    def __init__(self, verts_f64: np.ndarray) -> None:
        self.verts = np.ascontiguousarray(verts_f64, dtype=np.float64)  # (N_t, 3, 3)
        self.n_tris = int(len(self.verts))
        if self.n_tris == 0:
            raise ValueError("DeliveredTerrainMesh requires at least one triangle.")

        # Ensure positive XY winding check and exact plane coefficients z = a*x + b*y + c
        x0 = self.verts[:, 0, 0]
        y0 = self.verts[:, 0, 1]
        z0 = self.verts[:, 0, 2]
        x1 = self.verts[:, 1, 0]
        y1 = self.verts[:, 1, 1]
        z1 = self.verts[:, 1, 2]
        x2 = self.verts[:, 2, 0]
        y2 = self.verts[:, 2, 1]
        z2 = self.verts[:, 2, 2]

        self.det2d = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if np.any(self.det2d <= 0.0):
            raise ValueError("DeliveredTerrainMesh contains non-upward or vertical triangles in XY.")

        inv_det = 1.0 / self.det2d
        # Plane gradient (dz/dx, dz/dy) solved analytically from 3 vertices
        self.plane_a = ((z1 - z0) * (y2 - y0) - (z2 - z0) * (y1 - y0)) * inv_det
        self.plane_b = ((x1 - x0) * (z2 - z0) - (x2 - x0) * (z1 - z0)) * inv_det
        self.plane_c = z0 - self.plane_a * x0 - self.plane_b * y0

        self.xy_min = self.verts[:, :, :2].min(axis=1)  # (N_t, 2)
        self.xy_max = self.verts[:, :, :2].max(axis=1)  # (N_t, 2)
        self.bbox_min = self.verts.reshape(-1, 3).min(axis=0)
        self.bbox_max = self.verts.reshape(-1, 3).max(axis=0)

        # Build 2D uniform spatial hash grid over actual triangle XY bounding boxes
        span_x = max(float(self.bbox_max[0] - self.bbox_min[0]), 1e-6)
        span_y = max(float(self.bbox_max[1] - self.bbox_min[1]), 1e-6)
        med_dx = max(float(np.median(self.xy_max[:, 0] - self.xy_min[:, 0])), span_x / 512.0, 1e-6)
        med_dy = max(float(np.median(self.xy_max[:, 1] - self.xy_min[:, 1])), span_y / 512.0, 1e-6)

        self._nx = max(1, min(512, int(math.ceil(span_x / med_dx))))
        self._ny = max(1, min(512, int(math.ceil(span_y / med_dy))))
        self._dx = span_x / self._nx
        self._dy = span_y / self._ny
        self._x0 = float(self.bbox_min[0])
        self._y0 = float(self.bbox_min[1])

        ix0 = np.clip(np.floor((self.xy_min[:, 0] - self._x0) / self._dx).astype(np.int32), 0, self._nx - 1)
        ix1 = np.clip(np.floor((self.xy_max[:, 0] - self._x0) / self._dx).astype(np.int32), 0, self._nx - 1)
        iy0 = np.clip(np.floor((self.xy_min[:, 1] - self._y0) / self._dy).astype(np.int32), 0, self._ny - 1)
        iy1 = np.clip(np.floor((self.xy_max[:, 1] - self._y0) / self._dy).astype(np.int32), 0, self._ny - 1)

        buckets: dict[int, list[int]] = defaultdict(list)
        nx = self._nx
        for tid in range(self.n_tris):
            a0, a1 = int(ix0[tid]), int(ix1[tid])
            b0, b1 = int(iy0[tid]), int(iy1[tid])
            for gy in range(b0, b1 + 1):
                row_off = gy * nx
                for gx in range(a0, a1 + 1):
                    buckets[row_off + gx].append(tid)
        self._buckets: dict[int, np.ndarray] = {
            k: np.asarray(v, dtype=np.int32) for k, v in buckets.items()
        }

    @classmethod
    def from_stl_data(cls, stl: BinarySTLData) -> DeliveredTerrainMesh:
        verts = np.asarray(stl.records["vertices"], dtype=np.float64)
        return cls(verts)

    @classmethod
    def from_stl(cls, path: pathlib.Path) -> DeliveredTerrainMesh:
        return cls.from_stl_data(read_binary_stl(path))

    def query_bbox(self, xmin: float, ymin: float, xmax: float, ymax: float, eps: float = 1e-9) -> np.ndarray:
        """Return unique terrain triangle indices whose XY bounding box overlaps [xmin, xmax] x [ymin, ymax]."""
        if xmax < self.bbox_min[0] - eps or xmin > self.bbox_max[0] + eps:
            return np.empty((0,), dtype=np.int32)
        if ymax < self.bbox_min[1] - eps or ymin > self.bbox_max[1] + eps:
            return np.empty((0,), dtype=np.int32)

        ix0 = max(0, min(self._nx - 1, int(math.floor((xmin - eps - self._x0) / self._dx))))
        ix1 = max(0, min(self._nx - 1, int(math.floor((xmax + eps - self._x0) / self._dx))))
        iy0 = max(0, min(self._ny - 1, int(math.floor((ymin - eps - self._y0) / self._dy))))
        iy1 = max(0, min(self._ny - 1, int(math.floor((ymax + eps - self._y0) / self._dy))))

        nx = self._nx
        parts: list[np.ndarray] = []
        for gy in range(iy0, iy1 + 1):
            row_off = gy * nx
            for gx in range(ix0, ix1 + 1):
                arr = self._buckets.get(row_off + gx)
                if arr is not None:
                    parts.append(arr)
        if not parts:
            return np.empty((0,), dtype=np.int32)
        cands = parts[0] if len(parts) == 1 else np.unique(np.concatenate(parts))
        mask = (
            (self.xy_max[cands, 0] >= xmin - eps)
            & (self.xy_min[cands, 0] <= xmax + eps)
            & (self.xy_max[cands, 1] >= ymin - eps)
            & (self.xy_min[cands, 1] <= ymax + eps)
        )
        return cands[mask]

    def eval_plane(self, tid: int, x: float, y: float) -> float:
        return float(self.plane_a[tid] * x + self.plane_b[tid] * y + self.plane_c[tid])

    def eval_point(self, x: float, y: float, eps: float = 1e-9) -> tuple[float | None, int]:
        """Evaluate exact elevation z(x, y) on the actual delivered triangle containing (x, y).

        Returns ``(z_or_None, n_strictly_interior_matches)``.
        """
        cands = self.query_bbox(x, y, x, y, eps=eps)
        if len(cands) == 0:
            return None, 0

        z_found: float | None = None
        n_interior = 0
        for tid_i in cands:
            tid = int(tid_i)
            v = self.verts[tid]
            x0, y0 = float(v[0, 0]), float(v[0, 1])
            x1, y1 = float(v[1, 0]), float(v[1, 1])
            x2, y2 = float(v[2, 0]), float(v[2, 1])
            det = float(self.det2d[tid])
            # Barycentric coordinates
            l0 = ((x1 - x) * (y2 - y) - (y1 - y) * (x2 - x)) / det
            l1 = ((x2 - x) * (y0 - y) - (y2 - y) * (x0 - x)) / det
            l2 = 1.0 - l0 - l1
            if l0 >= -eps and l1 >= -eps and l2 >= -eps:
                z_val = float(l0 * v[0, 2] + l1 * v[1, 2] + l2 * v[2, 2])
                if z_found is None:
                    z_found = z_val
                if l0 > eps and l1 > eps and l2 > eps:
                    n_interior += 1
        return z_found, n_interior

    def triangle_z_extrema(self, tri_xy: np.ndarray) -> tuple[float, float, float]:
        """Compute exact (T_min, T_max, uncovered_area_m2) of delivered terrain over a 2D triangle.

        Uses exact Sutherland-Hodgman polygon clipping of ``tri_xy`` against every overlapping
        terrain triangle, so interior terrain vertices, narrow ridges, pits, and triangle-edge
        intersections are ALL evaluated analytically!
        """
        # Ensure subject triangle is CCW in XY
        x0, y0 = float(tri_xy[0, 0]), float(tri_xy[0, 1])
        x1, y1 = float(tri_xy[1, 0]), float(tri_xy[1, 1])
        x2, y2 = float(tri_xy[2, 0]), float(tri_xy[2, 1])
        signed2 = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        tri_area = 0.5 * abs(signed2)
        if tri_area <= 1e-14:
            return float("inf"), float("-inf"), 0.0
        subj = [(x0, y0), (x1, y1), (x2, y2)] if signed2 > 0.0 else [(x0, y0), (x2, y2), (x1, y1)]

        xmin = min(x0, x1, x2)
        xmax = max(x0, x1, x2)
        ymin = min(y0, y1, y2)
        ymax = max(y0, y1, y2)
        cands = self.query_bbox(xmin, ymin, xmax, ymax)

        t_min = float("inf")
        t_max = float("-inf")
        covered_area = 0.0
        for tid_i in cands:
            tid = int(tid_i)
            tv = self.verts[tid]
            clip_tri = [
                (float(tv[0, 0]), float(tv[0, 1])),
                (float(tv[1, 0]), float(tv[1, 1])),
                (float(tv[2, 0]), float(tv[2, 1])),
            ]
            inter = _clip_convex_polygons_2d(subj, clip_tri)
            if len(inter) < 3:
                continue
            ia = _polygon_area_2d(inter)
            if ia <= 1e-12:
                continue
            covered_area += ia
            a = float(self.plane_a[tid])
            b = float(self.plane_b[tid])
            c = float(self.plane_c[tid])
            for px, py in inter:
                z = a * px + b * py + c
                if z < t_min:
                    t_min = z
                if z > t_max:
                    t_max = z

        uncovered = max(0.0, tri_area - covered_area)
        return t_min, t_max, uncovered

    def polygon_z_extrema(self, shapely_geom) -> tuple[float, float, float]:
        """Compute exact (T_min, T_max, uncovered_area_m2) of delivered terrain over any Shapely polygon."""
        from shapely.geometry import Polygon as ShpPolygon

        if shapely_geom is None or shapely_geom.is_empty:
            return float("inf"), float("-inf"), 0.0
        poly_area = float(shapely_geom.area)
        if poly_area <= 1e-12:
            return float("inf"), float("-inf"), 0.0

        xmin, ymin, xmax, ymax = shapely_geom.bounds
        cands = self.query_bbox(xmin, ymin, xmax, ymax)

        t_min = float("inf")
        t_max = float("-inf")
        covered_area = 0.0

        def _scan_geom_coords(g, a: float, b: float, c: float) -> None:
            nonlocal t_min, t_max
            gt = g.geom_type
            if gt == "Polygon":
                for px, py in g.exterior.coords:
                    z = a * px + b * py + c
                    if z < t_min:
                        t_min = z
                    if z > t_max:
                        t_max = z
                for hole in g.interiors:
                    for px, py in hole.coords:
                        z = a * px + b * py + c
                        if z < t_min:
                            t_min = z
                        if z > t_max:
                            t_max = z
            elif gt in ("MultiPolygon", "GeometryCollection"):
                for sub in g.geoms:
                    _scan_geom_coords(sub, a, b, c)

        for tid_i in cands:
            tid = int(tid_i)
            tv = self.verts[tid]
            t_poly = ShpPolygon(
                [
                    (float(tv[0, 0]), float(tv[0, 1])),
                    (float(tv[1, 0]), float(tv[1, 1])),
                    (float(tv[2, 0]), float(tv[2, 1])),
                ]
            )
            inter = shapely_geom.intersection(t_poly)
            if inter.is_empty:
                continue
            ia = float(inter.area)
            if ia <= 1e-12:
                continue
            covered_area += ia
            _scan_geom_coords(inter, float(self.plane_a[tid]), float(self.plane_b[tid]), float(self.plane_c[tid]))

        uncovered = max(0.0, poly_area - covered_area)
        return t_min, t_max, uncovered

    def count_xy_overlaps(self) -> int:
        """Exact positive-area XY overlap check via STRtree + vectorized 2D SAT + exact clipping (P0-5)."""
        from shapely import box as shp_box
        from shapely.strtree import STRtree

        if self.n_tris <= 1:
            return 0

        boxes = shp_box(self.xy_min[:, 0], self.xy_min[:, 1], self.xy_max[:, 0], self.xy_max[:, 1])
        tree = STRtree(boxes)
        pairs = tree.query(boxes, predicate="intersects")
        if pairs.shape[1] == 0:
            return 0

        p_i = pairs[0]
        p_j = pairs[1]
        keep = p_i < p_j
        if not np.any(keep):
            return 0
        p_i = p_i[keep]
        p_j = p_j[keep]

        # Strict 2D AABB interior overlap filter (eliminates edge/vertex-only neighbor touches)
        eps_box = 1e-11
        strict_box = (
            (self.xy_min[p_i, 0] < self.xy_max[p_j, 0] - eps_box)
            & (self.xy_min[p_j, 0] < self.xy_max[p_i, 0] - eps_box)
            & (self.xy_min[p_i, 1] < self.xy_max[p_j, 1] - eps_box)
            & (self.xy_min[p_j, 1] < self.xy_max[p_i, 1] - eps_box)
        )
        p_i = p_i[strict_box]
        p_j = p_j[strict_box]
        if len(p_i) == 0:
            return 0

        # Vectorized 2D SAT across all 6 CCW triangle edges (exact by Hyperplane Separation Theorem)
        a_xy = self.verts[p_i, :, :2]  # (M, 3, 2)
        b_xy = self.verts[p_j, :, :2]  # (M, 3, 2)
        eps_sat = 1e-9
        separated = np.zeros(len(p_i), dtype=bool)

        for src_xy, dst_xy in ((a_xy, b_xy), (b_xy, a_xy)):
            for k in range(3):
                p0 = src_xy[:, k, :]             # (M, 2)
                p1 = src_xy[:, (k + 1) % 3, :]   # (M, 2)
                ex = p1[:, 0] - p0[:, 0]
                ey = p1[:, 1] - p0[:, 1]
                # Cross product (edge) x (q_m - p0) for all 3 vertices m of dst triangle
                c0 = ex * (dst_xy[:, 0, 1] - p0[:, 1]) - ey * (dst_xy[:, 0, 0] - p0[:, 0])
                c1 = ex * (dst_xy[:, 1, 1] - p0[:, 1]) - ey * (dst_xy[:, 1, 0] - p0[:, 0])
                c2 = ex * (dst_xy[:, 2, 1] - p0[:, 1]) - ey * (dst_xy[:, 2, 0] - p0[:, 0])
                max_c = np.maximum(np.maximum(c0, c1), c2)
                separated |= max_c <= eps_sat

        cand_idx = np.nonzero(~separated)[0]
        if len(cand_idx) == 0:
            return 0

        # Confirm exact positive intersection area via Sutherland-Hodgman clip
        n_overlaps = 0
        for idx in cand_idx:
            ia = int(p_i[idx])
            ib = int(p_j[idx])
            ta = [
                (float(self.verts[ia, 0, 0]), float(self.verts[ia, 0, 1])),
                (float(self.verts[ia, 1, 0]), float(self.verts[ia, 1, 1])),
                (float(self.verts[ia, 2, 0]), float(self.verts[ia, 2, 1])),
            ]
            tb = [
                (float(self.verts[ib, 0, 0]), float(self.verts[ib, 0, 1])),
                (float(self.verts[ib, 1, 0]), float(self.verts[ib, 1, 1])),
                (float(self.verts[ib, 2, 0]), float(self.verts[ib, 2, 1])),
            ]
            inter = _clip_convex_polygons_2d(ta, tb)
            if len(inter) >= 3 and _polygon_area_2d(inter) > 1e-8:
                n_overlaps += 1
        return n_overlaps


def verify_terrain_stl(
    terrain_path: pathlib.Path,
    *,
    check_name: str = "terrain_stl_structure_and_topology",
    degenerate_area_m2: float = DEFAULT_DEGENERATE_TERRAIN_AREA_M2,
    normal_dot_min: float = DEFAULT_NORMAL_DOT_MIN,
    normal_len_tol: float = DEFAULT_NORMAL_LEN_TOL,
) -> tuple[CheckResult, DeliveredTerrainMesh | None]:
    """Independently verify terrain.stl (open upward surface, single boundary loop, single-valued XY)."""
    try:
        stl = read_binary_stl(terrain_path)
    except (FileNotFoundError, ValueError, OSError) as exc:
        return (
            CheckResult(
                check=check_name,
                category=AssessmentCategory.GEOMETRY_VALIDITY,
                status=VerificationStatus.FAIL,
                coverage=CoverageInfo(tested=0, total=0, sampling=False),
                metrics={"error": str(exc)},
                findings=(str(exc),),
            ),
            None,
        )

    n_tris = stl.n_triangles
    if n_tris == 0:
        stl.close()
        return (
            CheckResult(
                check=check_name,
                category=AssessmentCategory.GEOMETRY_VALIDITY,
                status=VerificationStatus.FAIL,
                coverage=CoverageInfo(tested=0, total=0, sampling=False),
                metrics={"triangles": 0},
                findings=("Terrain STL contains zero triangles.",),
            ),
            None,
        )

    try:
        verts = np.asarray(stl.records["vertices"], dtype=np.float64)
        nrms = np.asarray(stl.records["normal"], dtype=np.float64)
        v_all = np.ascontiguousarray(stl.records["vertices"], dtype=np.float32).reshape(-1, 3)
    finally:
        stl.close()

    finite_row = np.isfinite(verts).all(axis=(1, 2)) & np.isfinite(nrms).all(axis=1)
    n_nan = int(np.sum(~finite_row))

    e1 = verts[:, 1, :] - verts[:, 0, :]
    e2 = verts[:, 2, :] - verts[:, 0, :]
    cross = np.cross(e1, e2)
    area2 = np.linalg.norm(cross, axis=1)
    n_degen = int(np.sum((~finite_row) | (0.5 * area2 <= degenerate_area_m2)))
    n_downward = int(np.sum((~finite_row) | (cross[:, 2] <= 0.0)))

    unit_geom = cross / np.where(area2[:, None] > 0.0, area2[:, None], 1.0)
    dot = np.einsum("ij,ij->i", unit_geom, nrms)
    nlen = np.linalg.norm(nrms, axis=1)
    n_bad_normal = int(np.sum((~finite_row) | (dot < normal_dot_min) | (np.abs(nlen - 1.0) > normal_len_tol)))

    # Independent edge & boundary-loop reconstruction from serialized float32 coordinates
    v_all = np.where(v_all == 0.0, np.float32(0.0), v_all)
    v_uniq_raw, v_inv = np.unique(v_all.view(np.dtype((np.void, 12))).ravel(), return_inverse=True)
    v_uniq = v_uniq_raw.view(np.float32).reshape(-1, 3).astype(np.float64)
    f_idx = v_inv.reshape(n_tris, 3).astype(np.uint64)

    u = np.concatenate([f_idx[:, 0], f_idx[:, 1], f_idx[:, 2]])
    v = np.concatenate([f_idx[:, 1], f_idx[:, 2], f_idx[:, 0]])
    orient = np.where(u < v, np.int8(1), np.int8(-1))
    ekey = (np.minimum(u, v) << np.uint64(32)) | np.maximum(u, v)
    order = np.argsort(ekey, kind="mergesort")
    ekey_s = ekey[order]
    orient_s = orient[order]

    is_new = np.empty(len(ekey_s), dtype=bool)
    is_new[0] = True
    is_new[1:] = ekey_s[1:] != ekey_s[:-1]
    starts = np.nonzero(is_new)[0]
    counts = np.diff(np.append(starts, len(ekey_s)))

    n_nonmanifold = int(np.sum(counts > 2))
    pair_starts = starts[counts == 2]
    n_winding_mismatch = int(
        np.sum(orient_s[pair_starts].astype(np.int16) + orient_s[pair_starts + 1].astype(np.int16) != 0)
    )

    bnd_keys = ekey_s[starts[counts == 1]]
    bnd_adj: dict[int, list[int]] = defaultdict(list)
    for k in bnd_keys:
        a = int(k >> np.uint64(32))
        b = int(k & np.uint64(0xFFFFFFFF))
        bnd_adj[a].append(b)
        bnd_adj[b].append(a)

    non_deg2 = sum(1 for nbrs in bnd_adj.values() if len(nbrs) != 2)
    visited: set[int] = set()
    n_loops = 0
    n_self_intersecting_loops = 0
    from shapely.geometry import LinearRing

    for st in bnd_adj:
        if st in visited:
            continue
        n_loops += 1
        if non_deg2 == 0:
            # Trace ordered boundary loop for exact 2D simplicity check
            ring_ids = [st]
            visited.add(st)
            prev = -1
            cur = st
            while True:
                nbrs = bnd_adj[cur]
                nxt = nbrs[0] if nbrs[0] != prev else nbrs[1]
                if nxt == st:
                    break
                if nxt in visited:
                    break
                visited.add(nxt)
                ring_ids.append(nxt)
                prev, cur = cur, nxt
            if len(ring_ids) >= 3:
                ring_xy = [(float(v_uniq[vid, 0]), float(v_uniq[vid, 1])) for vid in ring_ids]
                ring_xy.append(ring_xy[0])
                try:
                    if not LinearRing(ring_xy).is_simple:
                        n_self_intersecting_loops += 1
                except Exception:
                    n_self_intersecting_loops += 1
        else:
            stack = [st]
            while stack:
                cur = stack.pop()
                if cur in visited:
                    continue
                visited.add(cur)
                for nb in bnd_adj[cur]:
                    if nb not in visited:
                        stack.append(nb)

    mesh: DeliveredTerrainMesh | None = None
    n_xy_overlaps = 0
    if n_nan == 0 and n_downward == 0:
        mesh = DeliveredTerrainMesh(verts)
        n_xy_overlaps = mesh.count_xy_overlaps()

    bmin = verts[finite_row].reshape(-1, 3).min(axis=0) if np.any(finite_row) else np.zeros(3)
    bmax = verts[finite_row].reshape(-1, 3).max(axis=0) if np.any(finite_row) else np.zeros(3)

    findings: list[str] = []
    if n_nan > 0:
        findings.append(f"Terrain STL has {n_nan} NaN/Inf triangles.")
    if n_degen > 0:
        findings.append(f"Terrain STL has {n_degen} degenerate triangles.")
    if n_downward > 0:
        findings.append(f"Terrain STL has {n_downward} non-upward triangles (cross_z <= 0).")
    if n_bad_normal > 0:
        findings.append(f"Terrain STL has {n_bad_normal} mismatched/non-unit stored normals.")
    if n_nonmanifold > 0:
        findings.append(f"Terrain STL has {n_nonmanifold} non-manifold edges.")
    if n_winding_mismatch > 0:
        findings.append(f"Terrain STL has {n_winding_mismatch} interior edges with inconsistent winding.")
    if non_deg2 > 0 or n_loops != 1:
        findings.append(
            f"Terrain STL outer boundary must be a single simple loop (found loops={n_loops}, non_deg2={non_deg2})."
        )
    if n_xy_overlaps > 0:
        findings.append(
            f"Terrain STL is not single-valued in XY ({n_xy_overlaps} positive-area overlapping triangle pairs)."
        )
    if n_self_intersecting_loops > 0:
        findings.append(f"Terrain STL outer boundary has {n_self_intersecting_loops} 2D self-intersecting loop(s).")

    passed = (
        n_nan == 0
        and n_degen == 0
        and n_downward == 0
        and n_bad_normal == 0
        and n_nonmanifold == 0
        and n_winding_mismatch == 0
        and non_deg2 == 0
        and n_loops == 1
        and n_xy_overlaps == 0
        and n_self_intersecting_loops == 0
    )

    return (
        CheckResult(
            check=check_name,
            category=AssessmentCategory.GEOMETRY_VALIDITY,
            status=VerificationStatus.PASS if passed else VerificationStatus.FAIL,
            coverage=CoverageInfo(tested=n_tris, total=n_tris, sampling=False),
            metrics={
                "header": stl.header,
                "file_bytes": stl.file_bytes,
                "triangles": n_tris,
                "nan_or_inf_triangles": n_nan,
                "degenerate_triangles": n_degen,
                "downward_triangles": n_downward,
                "bad_stored_normals": n_bad_normal,
                "nonmanifold_edges": n_nonmanifold,
                "winding_mismatch_edges": n_winding_mismatch,
                "boundary_edges": int(len(bnd_keys)),
                "boundary_loops": n_loops,
                "non_deg2_boundary_vertices": non_deg2,
                "self_intersecting_boundary_loops": n_self_intersecting_loops,
                "xy_overlap_triangles": n_xy_overlaps,
                "bbox_min_m": [round(float(x), 4) for x in bmin],
                "bbox_max_m": [round(float(x), 4) for x in bmax],
            },
            tolerances={
                "degenerate_area_m2": degenerate_area_m2,
                "normal_dot_min": normal_dot_min,
                "normal_len_tol": normal_len_tol,
            },
            findings=tuple(findings),
        ),
        mesh,
    )
