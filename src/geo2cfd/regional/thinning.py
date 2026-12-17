"""Experimental regional building selection and residual-only morphological Macdonald roughness.

Status: **Experimental (opt-in)**.
Public characterization:
  "Residual-only morphological roughness with explicit/removed building inventory separation."
  Aerodynamic drag equivalence to full explicit urban simulations is an empirical validation
  question and is not guaranteed universally.

Key design guarantees:
- Disjoint partition ``B_full == B_explicit ⊔ B_removed``;
- Bit-exact STL slicing via explicit ``(triangle_start, triangle_count, triangle_sha256)`` spans;
- Directional frontal widths via polygon vertex projection onto 16 wind-sector axes;
- Partial boundary tile support + polygon-tile intersection conserving removed area & volume;
- Area-weighted four-state ``WaterState`` land/water integration + empty-ocean-safe coastal belt;
- Fail-closed hard triangle budget enforcement when mandatory structures exceed budget;
- Raw uncapped Macdonald ``z0_macdonald_raw_m`` preserved separately from ``z0_policy_capped_m``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
import pathlib
import struct
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from shapely import from_wkb
from shapely.geometry import MultiPolygon, Point, Polygon, box

from geo2cfd.constants import STL_DTYPE, STL_HEADER_BYTES, STL_PREFIX_BYTES
from geo2cfd.contracts.domain import Extent2D
from geo2cfd.contracts.terrain import WaterState
from geo2cfd.terrain.surface import TerrainSurface
from geo2cfd.terrain.water import compute_coastal_belt_mask


MODEL_VARIANT_ID = "macdonald_1998_grimmond_oke_residual_v01"
MAC_ALPHA = 4.43
MAC_BETA = 1.0
MAC_CD = 1.2
KAPPA = 0.41

# 16 compass azimuths (deg clockwise from Grid North, meteorological wind-from direction)
SECTOR_DEGS = np.arange(0.0, 360.0, 22.5, dtype=np.float64)


class RegionalBudgetInfeasibleError(ValueError):
    """Raised when mandatory protected buildings exceed ``hard_triangle_budget``."""

    def __init__(self, hard_budget: int, mandatory_triangles: int, mandatory_groups: int) -> None:
        self.hard_triangle_budget = int(hard_budget)
        self.mandatory_triangles = int(mandatory_triangles)
        self.mandatory_groups = int(mandatory_groups)
        super().__init__(
            f"Hard triangle budget ({hard_budget}) is infeasible: {mandatory_groups} mandatory protected "
            f"building group(s) already require {mandatory_triangles} triangles "
            f"(minimum feasible hard_triangle_budget = {mandatory_triangles})."
        )


@dataclass(frozen=True)
class ProtectionAnchor:
    name: str
    x_local_m: float
    y_local_m: float
    radius_m: float


@dataclass(frozen=True)
class RegionalThinningConfig:
    """Explicitly configurable experimental regional thinning parameters."""

    hard_triangle_budget: int | None = None
    soft_triangle_target: int = 1_000_000
    perimeter_clearance_m: float = 200.0
    coastal_belt_m: float = 300.0
    coastal_min_height_m: float = 12.0
    tall_landmark_min_height_m: float = 80.0
    core_tall_height_m: float = 50.0
    core_tall_radius_m: float = 15_000.0
    tile_size_m: float = 250.0
    selection_tile_size_m: float = 500.0
    z0_land_background_m: float = 0.03
    z0_water_background_m: float = 0.0005
    z0_policy_cap_m: float | None = None  # None -> preserve uncapped Macdonald raw output
    free_area_min_frac: float = 0.25
    use_total_land_area_denom: bool = False
    anchors: tuple[ProtectionAnchor, ...] = ()


@dataclass
class RegionalThinningResult:
    retained_stl_path: pathlib.Path
    retained_roles_path: pathlib.Path
    retained_catalog_path: pathlib.Path
    removed_catalog_path: pathlib.Path
    residual_tiles_path: pathlib.Path
    summary: dict[str, Any] = field(default_factory=dict)


def _smoothstep(t: np.ndarray) -> np.ndarray:
    tc = np.clip(t, 0.0, 1.0)
    return tc * tc * (3.0 - 2.0 * tc)


def _extract_poly_components(geom: Polygon | MultiPolygon) -> list[Polygon]:
    if geom.geom_type == "Polygon":
        return [geom] if not geom.is_empty and geom.area > 0.0 else []
    if geom.geom_type in ("MultiPolygon", "GeometryCollection"):
        out: list[Polygon] = []
        for sub in geom.geoms:
            out.extend(_extract_poly_components(sub))
        return out
    return []


def compute_directional_projected_widths(
    geom: Polygon | MultiPolygon,
    sector_degs: np.ndarray = SECTOR_DEGS,
) -> np.ndarray:
    """Exact projected frontal width of ``Polygon`` or ``MultiPolygon`` perpendicular to each wind azimuth.

    For wind-from azimuth ``theta`` (0=North along +Y, 90=East along +X):
      - Flow axis is ``(sin(theta), cos(theta))``;
      - Perpendicular frontal projection axis is ``(cos(theta), -sin(theta))``.
    For a ``MultiPolygon``, computes the 1D interval-union silhouette width across all polygon components
    so no component is dropped and separated buildings are not over-counted as solid bridges.
    """
    comps = _extract_poly_components(geom)
    if not comps:
        return np.zeros(len(sector_degs), dtype=np.float64)

    rad = np.radians(sector_degs)
    px = np.cos(rad)
    py = -np.sin(rad)

    if len(comps) == 1:
        coords = np.asarray(comps[0].exterior.coords, dtype=np.float64)[:, :2]
        proj = coords[:, 0:1] * px[None, :] + coords[:, 1:2] * py[None, :]
        return np.maximum(proj.max(axis=0) - proj.min(axis=0), 0.0)

    # MultiPolygon: compute exact per-sector 1D interval union length across all components
    n_sec = len(sector_degs)
    comp_mins = np.empty((len(comps), n_sec), dtype=np.float64)
    comp_maxs = np.empty((len(comps), n_sec), dtype=np.float64)
    for c_i, poly in enumerate(comps):
        coords = np.asarray(poly.exterior.coords, dtype=np.float64)[:, :2]
        proj = coords[:, 0:1] * px[None, :] + coords[:, 1:2] * py[None, :]
        comp_mins[c_i] = proj.min(axis=0)
        comp_maxs[c_i] = proj.max(axis=0)

    widths = np.zeros(n_sec, dtype=np.float64)
    for s_i in range(n_sec):
        ivs = sorted((float(comp_mins[c_i, s_i]), float(comp_maxs[c_i, s_i])) for c_i in range(len(comps)))
        cur_a, cur_b = ivs[0]
        tot = 0.0
        for a, b in ivs[1:]:
            if a <= cur_b:
                if b > cur_b:
                    cur_b = b
            else:
                tot += max(0.0, cur_b - cur_a)
                cur_a, cur_b = a, b
        tot += max(0.0, cur_b - cur_a)
        widths[s_i] = tot
    return widths


def macdonald_residual_roughness(
    lambda_p: np.ndarray,
    lambda_f: np.ndarray,
    h_mean: np.ndarray,
    *,
    z0_land_background_m: float = 0.03,
    lambda_p_clip: float = 0.90,
    lambda_f_clip: float = 0.35,
    d_ratio_clip: float = 0.92,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Macdonald (1998) + Grimmond & Oke (1999) sheltering variant returning (z0_raw_building, z0_with_bg, d_res).

    Returns genuinely uncapped building roughness ``z0_raw_building`` (0.0 where no removed buildings)
    separately from background land roughness so downstream users and verifiers can distinguish
    raw model output, clipping, and any solver-specific cap!
    """
    lp = np.clip(lambda_p, 0.0, lambda_p_clip)
    lf = np.clip(lambda_f, 0.0, lambda_f_clip)
    hm = np.maximum(h_mean, 0.0)

    active = (lp > 1e-4) & (lf > 1e-4) & (hm > 1.0)
    d_out = np.zeros_like(lp, dtype=np.float64)
    z0_bldg_raw = np.zeros_like(lp, dtype=np.float64)
    z0_total_raw = np.full_like(lp, z0_land_background_m, dtype=np.float64)

    if np.any(active):
        lpa = lp[active]
        lfa = lf[active]
        hma = hm[active]
        d_ratio = np.clip(1.0 + (MAC_ALPHA ** (-lpa)) * (lpa - 1.0), 0.0, d_ratio_clip)
        one_minus_d = np.maximum(1.0 - d_ratio, 1.0 - d_ratio_clip)
        term = (0.5 * MAC_BETA * MAC_CD / (KAPPA * KAPPA)) * one_minus_d * lfa
        expo = -np.power(np.maximum(term, 1e-9), -0.5)
        z0_val = hma * one_minus_d * np.exp(np.clip(expo, -30.0, 0.0))
        d_out[active] = hma * d_ratio
        z0_bldg_raw[active] = z0_val
        z0_total_raw[active] = np.maximum(z0_val, z0_land_background_m)

    return z0_bldg_raw, z0_total_raw, d_out


def _validate_thinning_config(cfg: RegionalThinningConfig) -> None:
    """Reject non-finite, boolean, or out-of-range thinning/anchor parameters before any distance math."""
    def _chk(val: Any, name: str, *, min_val: float | None = None, strictly_pos: bool = False) -> None:
        if isinstance(val, bool) or not isinstance(val, (int, float, np.number)) or not np.isfinite(float(val)):
            raise ValueError(f"RegionalThinningConfig.{name} must be a finite number, got {val!r}.")
        fv = float(val)
        if strictly_pos and fv <= 0.0:
            raise ValueError(f"RegionalThinningConfig.{name} must be > 0, got {fv}.")
        if min_val is not None and fv < min_val:
            raise ValueError(f"RegionalThinningConfig.{name} must be >= {min_val}, got {fv}.")

    _chk(cfg.perimeter_clearance_m, "perimeter_clearance_m", min_val=0.0)
    _chk(cfg.coastal_belt_m, "coastal_belt_m", min_val=0.0)
    _chk(cfg.tile_size_m, "tile_size_m", strictly_pos=True)
    _chk(cfg.z0_land_background_m, "z0_land_background_m", min_val=0.0)
    _chk(cfg.z0_water_background_m, "z0_water_background_m", min_val=0.0)
    if cfg.z0_policy_cap_m is not None:
        _chk(cfg.z0_policy_cap_m, "z0_policy_cap_m", strictly_pos=True)
    if cfg.hard_triangle_budget is not None:
        _chk(cfg.hard_triangle_budget, "hard_triangle_budget", min_val=0.0)
    _chk(cfg.soft_triangle_target, "soft_triangle_target", min_val=0.0)
    for idx, anc in enumerate(cfg.anchors):
        _chk(anc.x_local_m, f"anchors[{idx}].x_local_m")
        _chk(anc.y_local_m, f"anchors[{idx}].y_local_m")
        _chk(anc.radius_m, f"anchors[{idx}].radius_m", min_val=0.0)


def run_experimental_regional_thinning(
    full_stl_path: pathlib.Path,
    full_roles_path: pathlib.Path,
    full_catalog_path: pathlib.Path,
    terrain: TerrainSurface,
    domain_extent: Extent2D,
    out_dir: pathlib.Path,
    *,
    config: RegionalThinningConfig | None = None,
    meridian_convergence_deg: float = 0.0,
) -> RegionalThinningResult:
    """Partition full explicit buildings into retained bit-exact STL + removed residual roughness tiles."""
    cfg = config or RegionalThinningConfig()
    _validate_thinning_config(cfg)
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cat_table = pq.read_table(full_catalog_path)
    rows = cat_table.to_pylist()
    n = len(rows)

    if n == 0:
        raise ValueError("Cannot run regional thinning on an empty building catalog.")

    # Parse full Polygon/MultiPolygon footprints (preserving all components)
    polys: list[Polygon | MultiPolygon] = []
    poly_comps: list[list[Polygon]] = []
    bnds = np.zeros((n, 4), dtype=np.float64)
    cx = np.zeros(n, dtype=np.float64)
    cy = np.zeros(n, dtype=np.float64)
    am = np.zeros(n, dtype=np.float64)
    hm = np.zeros(n, dtype=np.float64)
    h_eff = np.zeros(n, dtype=np.float64)
    nt = np.zeros(n, dtype=np.int64)
    tall_supported = np.ones(n, dtype=bool)
    dir_widths = np.zeros((n, len(SECTOR_DEGS)), dtype=np.float64)

    for i, r in enumerate(rows):
        wkb = r.get("footprint_wkb") or r.get("wkb")
        if not wkb:
            raise ValueError(f"Catalog row {r.get('group_id')} missing footprint_wkb.")
        g_raw = from_wkb(wkb)
        comps = _extract_poly_components(g_raw)
        if not comps:
            raise ValueError(f"Catalog row {r.get('group_id')} has empty polygon footprint_wkb.")
        g: Polygon | MultiPolygon = comps[0] if len(comps) == 1 else MultiPolygon(comps)
        polys.append(g)
        poly_comps.append(comps)
        bnds[i] = g.bounds
        c = g.centroid
        cx[i], cy[i] = float(c.x), float(c.y)
        am[i] = float(g.area)
        nt[i] = int(r["triangle_count"])
        z_gref = float(r.get("ground_reference_m", 0.0))
        z_top = float(r.get("z_top_m", z_gref + 10.0))
        z_bot = float(r.get("z_bot_m", z_gref - 4.0))
        hm[i] = max(z_top - z_gref, 1.0)
        # Approximate effective above-ground height from solid volume minus buried depth
        vol = float(r.get("signed_volume_m3", r.get("expected_volume_m3", am[i] * hm[i])))
        buried = max(0.0, z_gref - z_bot)
        h_eff[i] = float(np.clip((vol / max(am[i], 1.0)) - buried, 1.0, hm[i]))
        if "tall_height_supported" in r and r["tall_height_supported"] is not None:
            tall_supported[i] = bool(r["tall_height_supported"])
        dir_widths[i] = compute_directional_projected_widths(g, SECTOR_DEGS)

    # 1. Mandatory perimeter clearance measured from exact union footprint bounds!
    pc = float(cfg.perimeter_clearance_m)
    in_perim = (
        (bnds[:, 0] < domain_extent.xmin + pc)
        | (bnds[:, 1] < domain_extent.ymin + pc)
        | (bnds[:, 2] > domain_extent.xmax - pc)
        | (bnds[:, 3] > domain_extent.ymax - pc)
    )

    # 2. Protection anchors evaluated against exact footprint geometry distance
    min_excess_d = np.full(n, 1e9, dtype=np.float64)
    for anc in cfg.anchors:
        anc_pt = Point(anc.x_local_m, anc.y_local_m)
        d_exact = np.array([float(g.distance(anc_pt)) - anc.radius_m for g in polys], dtype=np.float64)
        min_excess_d = np.minimum(min_excess_d, d_exact)

    # 3. Coastal belt mask (EXPLICITLY empty-ocean-safe via geo2cfd.terrain.water, checking ALL MultiPolygon parts!)
    res_t = float(terrain.x[1] - terrain.x[0])
    coastal_mask = compute_coastal_belt_mask(terrain.water_state, res_m=res_t, belt_m=cfg.coastal_belt_m)
    in_coastal = np.zeros(n, dtype=bool)
    for i, comps in enumerate(poly_comps):
        for cp in comps:
            rp = cp.representative_point()
            ix_p = int(np.clip(round((float(rp.x) - terrain.xmin) / res_t), 0, terrain.nx - 1))
            iy_p = int(np.clip(round((float(rp.y) - terrain.ymin) / res_t), 0, terrain.ny - 1))
            if coastal_mask[iy_p, ix_p]:
                in_coastal[i] = True
                break
    is_coastal_barrier = in_coastal & (hm >= cfg.coastal_min_height_m)

    in_zone0 = min_excess_d <= 0.0
    is_tall = tall_supported & (
        (hm >= cfg.tall_landmark_min_height_m)
        | ((hm >= cfg.core_tall_height_m) & (min_excess_d <= cfg.core_tall_radius_m))
    )
    mandatory_raw = in_zone0 | is_coastal_barrier | is_tall
    mandatory = mandatory_raw & (~in_perim)

    # Distinguish hard vs soft triangle budgets; fail closed when mandatory buildings exceed hard budget
    mand_tris = int(nt[mandatory].sum())
    if cfg.hard_triangle_budget is not None:
        if int(cfg.hard_triangle_budget) < 0:
            raise ValueError(f"hard_triangle_budget must be non-negative, got {cfg.hard_triangle_budget}.")
        if mand_tris > int(cfg.hard_triangle_budget):
            raise RegionalBudgetInfeasibleError(
                hard_budget=int(cfg.hard_triangle_budget),
                mandatory_triangles=mand_tris,
                mandatory_groups=int(mandatory.sum()),
            )
        rem_budget = int(cfg.hard_triangle_budget) - mand_tris
    else:
        rem_budget = max(0, int(cfg.soft_triangle_target) - mand_tris)

    # Smooth spatial retention weight outside protection anchors
    if cfg.anchors:
        w_spatial = np.where(
            min_excess_d <= 0.0,
            1.0,
            np.where(
                min_excess_d <= 3000.0,
                1.0 - 0.45 * _smoothstep(min_excess_d / 3000.0),
                np.where(
                    min_excess_d <= 15000.0,
                    0.55 - 0.35 * _smoothstep((min_excess_d - 3000.0) / 12000.0),
                    0.20,
                ),
            ),
        )
    else:
        w_spatial = np.full(n, 0.50, dtype=np.float64)

    eff_score = (h_eff * np.sqrt(np.maximum(am, 1.0))) / np.maximum(nt.astype(np.float64), 1.0)
    non_mand_idx = np.nonzero((~mandatory) & (~in_perim))[0]

    keep_mask = mandatory.copy()
    if rem_budget > 0 and len(non_mand_idx) > 0:
        raw_exp = float(np.sum(nt[non_mand_idx] * w_spatial[non_mand_idx]))
        scale_alpha = rem_budget / max(raw_exp, 1.0)

        sel_sz = float(cfg.selection_tile_size_m)
        tx_s = np.floor((cx[non_mand_idx] - domain_extent.xmin) / sel_sz).astype(int)
        ty_s = np.floor((cy[non_mand_idx] - domain_extent.ymin) / sel_sz).astype(int)
        by_tile: dict[tuple[int, int], list[int]] = {}
        for pos, g_i in enumerate(non_mand_idx):
            by_tile.setdefault((int(tx_s[pos]), int(ty_s[pos])), []).append(int(g_i))

        used_non_mand_tris = 0
        for tkey in sorted(by_tile.keys()):
            idxs = np.asarray(by_tile[tkey], dtype=np.int64)
            tile_q = min(1.0, max(0.0, float(np.mean(w_spatial[idxs])) * scale_alpha))
            quota_tris = int(round(tile_q * float(nt[idxs].sum())))
            if quota_tris <= 0:
                continue
            loc_ord = np.argsort(-eff_score[idxs], kind="mergesort")
            acc = 0
            for k in loc_ord:
                g_i = int(idxs[k])
                if cfg.hard_triangle_budget is not None and (mand_tris + used_non_mand_tris + int(nt[g_i]) > cfg.hard_triangle_budget):
                    continue
                if acc + int(nt[g_i]) <= quota_tris or (acc == 0 and tile_q >= 0.15):
                    keep_mask[g_i] = True
                    acc += int(nt[g_i])
                    used_non_mand_tris += int(nt[g_i])
                if acc >= quota_tris:
                    break

    rem_mask = ~keep_mask

    # 4. Bit-exact STL & role sidecar slicing using explicit (triangle_start, triangle_count) spans!
    ret_stl_path = out_dir / "buildings_retained.stl"
    ret_roles_path = out_dir / "buildings_retained.roles.uint8"
    ret_cat_path = out_dir / "buildings_retained_catalog.parquet"
    rem_cat_path = out_dir / "buildings_removed_catalog.parquet"
    tiles_path = out_dir / "z0_residual_tiles.parquet"

    with full_stl_path.open("rb") as f_in:
        hdr_raw = f_in.read(STL_HEADER_BYTES)
        n_full_tris = int(struct.unpack("<I", f_in.read(4))[0])
    full_recs = np.memmap(full_stl_path, dtype=STL_DTYPE, mode="r", offset=STL_PREFIX_BYTES, shape=(n_full_tris,))
    full_roles = np.frombuffer(full_roles_path.read_bytes(), dtype=np.uint8)

    kept_rows_out: list[dict[str, Any]] = []
    removed_rows_out: list[dict[str, Any]] = []
    kept_tris_total = int(nt[keep_mask].sum())

    try:
        offset = 0
        with ret_stl_path.open("wb") as f_out, ret_roles_path.open("wb") as f_rout:
            f_out.write(hdr_raw)
            f_out.write(struct.pack("<I", kept_tris_total))
            for i, r in enumerate(rows):
                if keep_mask[i]:
                    st = int(r["triangle_start"])
                    cnt = int(r["triangle_count"])
                    rec_slice = np.ascontiguousarray(full_recs[st : st + cnt])
                    role_slice = np.ascontiguousarray(full_roles[st : st + cnt])
                    raw_bytes = rec_slice.tobytes()
                    sha = hashlib.sha256(raw_bytes).hexdigest()
                    if str(r.get("triangle_sha256", "")).lower() and sha != str(r["triangle_sha256"]).lower():
                        raise ValueError(f"Full STL SHA256 mismatch for group {r['group_id']} during bit-exact slicing.")
                    f_out.write(raw_bytes)
                    f_rout.write(role_slice.tobytes())
                    r_copy = dict(r)
                    r_copy["triangle_start"] = offset
                    r_copy["triangle_count"] = cnt
                    r_copy["role_start"] = offset
                    r_copy["role_count"] = cnt
                    r_copy["triangle_sha256"] = sha
                    kept_rows_out.append(r_copy)
                    offset += cnt
                else:
                    removed_rows_out.append(dict(r))
    finally:
        mm = getattr(full_recs, "_mmap", None)
        if mm is not None:
            mm.close()

    if kept_rows_out:
        pq.write_table(pa.Table.from_pylist(kept_rows_out), ret_cat_path)
    else:
        pq.write_table(cat_table.slice(0, 0), ret_cat_path)

    if removed_rows_out:
        pq.write_table(pa.Table.from_pylist(removed_rows_out), rem_cat_path)
    else:
        pq.write_table(cat_table.slice(0, 0), rem_cat_path)

    # 5. Residual-only morphological roughness grid (partial boundary tiles + exact polygon-tile conservation!)
    tsize = float(cfg.tile_size_m)
    nx_t = max(1, int(math.ceil(domain_extent.width / tsize - 1e-12)))
    ny_t = max(1, int(math.ceil(domain_extent.height / tsize - 1e-12)))
    n_tiles = nx_t * ny_t

    tile_boxes: list[Polygon] = []
    tile_areas = np.zeros(n_tiles, dtype=np.float64)
    tile_cx = np.zeros(n_tiles, dtype=np.float64)
    tile_cy = np.zeros(n_tiles, dtype=np.float64)
    water_frac = np.zeros(n_tiles, dtype=np.float64)
    unknown_frac = np.zeros(n_tiles, dtype=np.float64)

    # Precompute terrain Voronoi cell edges inside [xmin, xmax] x [ymin, ymax] for true area-weighted water integration
    x_arr = np.asarray(terrain.x, dtype=np.float64)
    y_arr = np.asarray(terrain.y, dtype=np.float64)
    x_edges = np.empty(len(x_arr) + 1, dtype=np.float64)
    y_edges = np.empty(len(y_arr) + 1, dtype=np.float64)
    x_edges[0], x_edges[-1] = x_arr[0], x_arr[-1]
    y_edges[0], y_edges[-1] = y_arr[0], y_arr[-1]
    if len(x_arr) > 1:
        x_edges[1:-1] = 0.5 * (x_arr[:-1] + x_arr[1:])
    if len(y_arr) > 1:
        y_edges[1:-1] = 0.5 * (y_arr[:-1] + y_arr[1:])

    for ty in range(ny_t):
        y0 = domain_extent.ymin + ty * tsize
        y1 = min(domain_extent.ymax, y0 + tsize)
        wy = np.maximum(0.0, np.minimum(y_edges[1:], y1) - np.maximum(y_edges[:-1], y0))
        iy_sel = np.nonzero(wy > 1e-12)[0]
        for tx in range(nx_t):
            tid = ty * nx_t + tx
            x0 = domain_extent.xmin + tx * tsize
            x1 = min(domain_extent.xmax, x0 + tsize)
            tile_boxes.append(box(x0, y0, x1, y1))
            tile_areas[tid] = (x1 - x0) * (y1 - y0)
            tile_cx[tid] = 0.5 * (x0 + x1)
            tile_cy[tid] = 0.5 * (y0 + y1)

            wx = np.maximum(0.0, np.minimum(x_edges[1:], x1) - np.maximum(x_edges[:-1], x0))
            ix_sel = np.nonzero(wx > 1e-12)[0]
            if len(iy_sel) > 0 and len(ix_sel) > 0:
                cell_areas = np.outer(wy[iy_sel], wx[ix_sel])
                cov_area = float(cell_areas.sum())
                ws_sub = terrain.water_state[np.ix_(iy_sel, ix_sel)]
                is_w = (ws_sub == np.uint8(WaterState.WATER_OCEAN)) | (ws_sub == np.uint8(WaterState.WATER_INLAND))
                is_u = ws_sub == np.uint8(WaterState.UNKNOWN)
                water_frac[tid] = float(np.sum(cell_areas * is_w)) / max(cov_area, 1e-12)
                unknown_frac[tid] = float(np.sum(cell_areas * is_u)) / max(cov_area, 1e-12)
            else:
                unknown_frac[tid] = 1.0

    # Intersect every building polygon with overlapping tiles -> exact conservation of area & volume!
    a_full = np.zeros(n_tiles, dtype=np.float64)
    a_kept = np.zeros(n_tiles, dtype=np.float64)
    a_rem = np.zeros(n_tiles, dtype=np.float64)
    v_rem = np.zeros(n_tiles, dtype=np.float64)
    af_rem_16 = np.zeros((n_tiles, len(SECTOR_DEGS)), dtype=np.float64)
    n_kept_t = np.zeros(n_tiles, dtype=np.int32)
    n_rem_t = np.zeros(n_tiles, dtype=np.int32)

    for i in range(n):
        g = polys[i]
        ga = max(am[i], 1e-6)
        ix0 = max(0, min(nx_t - 1, int(math.floor((bnds[i, 0] - domain_extent.xmin) / tsize))))
        ix1 = max(0, min(nx_t - 1, int(math.floor((bnds[i, 2] - domain_extent.xmin) / tsize))))
        iy0 = max(0, min(ny_t - 1, int(math.floor((bnds[i, 1] - domain_extent.ymin) / tsize))))
        iy1 = max(0, min(ny_t - 1, int(math.floor((bnds[i, 3] - domain_extent.ymin) / tsize))))
        is_k = bool(keep_mask[i])
        af_vec_bldg = dir_widths[i] * h_eff[i]

        if ix0 == ix1 and iy0 == iy1:
            tid = iy0 * nx_t + ix0
            a_full[tid] += ga
            if is_k:
                a_kept[tid] += ga
                n_kept_t[tid] += 1
            else:
                a_rem[tid] += ga
                v_rem[tid] += ga * h_eff[i]
                af_rem_16[tid] += af_vec_bldg
                n_rem_t[tid] += 1
        else:
            for ty in range(iy0, iy1 + 1):
                for tx in range(ix0, ix1 + 1):
                    tid = ty * nx_t + tx
                    ia = float(g.intersection(tile_boxes[tid]).area)
                    if ia <= 1e-6:
                        continue
                    frac = ia / ga
                    a_full[tid] += ia
                    if is_k:
                        a_kept[tid] += ia
                        n_kept_t[tid] += 1
                    else:
                        a_rem[tid] += ia
                        v_rem[tid] += ia * h_eff[i]
                        af_rem_16[tid] += frac * af_vec_bldg
                        n_rem_t[tid] += 1

    h_rem = np.where(a_rem > 1e-3, v_rem / np.maximum(a_rem, 1e-3), 0.0)
    land_area = np.maximum(tile_areas * (1.0 - water_frac), 1.0)
    if cfg.use_total_land_area_denom:
        a_denom = land_area
    else:
        a_denom = np.maximum(land_area - a_kept, cfg.free_area_min_frac * land_area)

    lp_rem = a_rem / a_denom
    lf_rem_iso = af_rem_16.mean(axis=1) / a_denom
    z0_bldg_raw, z0_total_raw, d_res = macdonald_residual_roughness(
        lp_rem, lf_rem_iso, h_rem, z0_land_background_m=cfg.z0_land_background_m
    )

    is_water_tile = (water_frac >= 0.95) & (a_full < 1.0)
    z0_bldg_raw = np.where(is_water_tile | (n_rem_t == 0), 0.0, z0_bldg_raw)
    z0_total_raw = np.where(
        is_water_tile,
        cfg.z0_water_background_m,
        np.where(n_rem_t == 0, cfg.z0_land_background_m, z0_total_raw),
    )
    z0_policy_capped = (
        np.minimum(z0_total_raw, float(cfg.z0_policy_cap_m))
        if cfg.z0_policy_cap_m is not None
        else z0_total_raw.copy()
    )
    d_res = np.where(is_water_tile | (n_rem_t == 0), 0.0, d_res)

    tile_rows = []
    af_rem_iso = af_rem_16.mean(axis=1)
    for tid in range(n_tiles):
        ty, tx = divmod(tid, nx_t)
        tile_rows.append(
            {
                "tile_id": tid,
                "tx_idx": tx,
                "ty_idx": ty,
                "cx_local_m": float(tile_cx[tid]),
                "cy_local_m": float(tile_cy[tid]),
                "tile_area_m2": float(tile_areas[tid]),
                "water_frac": float(water_frac[tid]),
                "unknown_frac": float(unknown_frac[tid]),
                "n_kept_groups": int(n_kept_t[tid]),
                "n_removed_groups": int(n_rem_t[tid]),
                "area_kept_m2": float(a_kept[tid]),
                "area_full_m2": float(a_full[tid]),
                "area_denom_m2": float(a_denom[tid]),
                "area_removed_m2": float(a_rem[tid]),
                "volume_removed_m3": float(v_rem[tid]),
                "frontal_area_removed_iso_m2": float(af_rem_iso[tid]),
                "lambda_p_removed": float(lp_rem[tid]),
                "lambda_f_removed_iso": float(lf_rem_iso[tid]),
                "h_removed_mean_m": float(h_rem[tid]),
                "z0_building_raw_m": float(z0_bldg_raw[tid]),
                "z0_macdonald_raw_m": float(z0_total_raw[tid]),
                "z0_policy_capped_m": float(z0_policy_capped[tid]),
                "d_residual_diag_m": float(d_res[tid]),
            }
        )
    pq.write_table(pa.Table.from_pylist(tile_rows), tiles_path)

    rem_area_expected = float(am[rem_mask].sum())
    rem_area_conserved = float(a_rem.sum())
    rem_vol_expected = float((am[rem_mask] * h_eff[rem_mask]).sum())
    rem_vol_conserved = float(v_rem.sum())

    summary = {
        "status": "experimental",
        "characterization": "Residual-only morphological roughness with explicit/removed building inventory separation.",
        "model_variant": MODEL_VARIANT_ID,
        "macdonald_params": {
            "alpha": float(MAC_ALPHA),
            "beta": float(MAC_BETA),
            "cd": float(MAC_CD),
            "kappa": float(KAPPA),
            "lambda_p_clip": 0.90,
            "lambda_f_clip": 0.35,
            "d_ratio_clip": 0.92,
            "free_area_min_frac": float(cfg.free_area_min_frac),
            "use_total_land_area_denom": bool(cfg.use_total_land_area_denom),
            "z0_land_background_m": float(cfg.z0_land_background_m),
            "z0_water_background_m": float(cfg.z0_water_background_m),
            "z0_policy_cap_m": float(cfg.z0_policy_cap_m) if cfg.z0_policy_cap_m is not None else None,
            "tile_size_m": float(cfg.tile_size_m),
        },
        "direction_convention": {
            "sector_azimuths_deg": SECTOR_DEGS.tolist(),
            "reference": "clockwise from grid north, meteorological wind-from direction",
            "meridian_convergence_deg": float(meridian_convergence_deg),
        },
        "full_groups": int(n),
        "retained_groups": int(keep_mask.sum()),
        "removed_groups": int(rem_mask.sum()),
        "full_triangles": int(nt.sum()),
        "retained_triangles": kept_tris_total,
        "perimeter_clearance_m": pc,
        "perimeter_excluded_groups": int(in_perim.sum()),
        "removed_area_expected_m2": round(rem_area_expected, 3),
        "removed_area_conserved_m2": round(rem_area_conserved, 3),
        "removed_volume_expected_m3": round(rem_vol_expected, 3),
        "removed_volume_conserved_m3": round(rem_vol_conserved, 3),
        "tiles_total": n_tiles,
        "water_tiles": int(is_water_tile.sum()),
        "zero_removed_building_z0_violations": int(np.sum((n_rem_t == 0) & (z0_bldg_raw > 1e-9))),
    }
    return RegionalThinningResult(
        retained_stl_path=ret_stl_path,
        retained_roles_path=ret_roles_path,
        retained_catalog_path=ret_cat_path,
        removed_catalog_path=rem_cat_path,
        residual_tiles_path=tiles_path,
        summary=summary,
    )
