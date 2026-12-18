"""Opt-in bounded harmonic construction-pit repair (DEFAULT OFF).

When explicitly enabled, repairs only bounded non-water depressions using a constrained
minimum-Dirichlet-energy obstacle solver (z_new >= z_old, fixed Dirichlet rim) and emits
original terrain, elevation delta, repair mask, and decision evidence while asserting
ZERO protected water/unknown pixels are altered.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from geo2cfd.terrain.water import build_water_protection_mask


@dataclass(frozen=True)
class PitRepairResult:
    z_raw: np.ndarray
    z_repaired: np.ndarray
    delta_z: np.ndarray
    repair_mask: np.ndarray
    water_protected_mask: np.ndarray
    audit: dict[str, Any]


def harmonic_fill_pit_patch(z_grid: np.ndarray, pit_mask: np.ndarray) -> np.ndarray:
    """Constrained minimum-Dirichlet-energy obstacle solver (Projected Gauss-Seidel/SOR, z >= z_old)."""
    ys, xs = np.nonzero(pit_mask)
    if len(ys) == 0:
        return z_grid.copy()
    y0, y1 = max(0, int(ys.min()) - 1), min(z_grid.shape[0] - 1, int(ys.max()) + 1)
    x0, x1 = max(0, int(xs.min()) - 1), min(z_grid.shape[1] - 1, int(xs.max()) + 1)
    sub_old = z_grid[y0 : y1 + 1, x0 : x1 + 1].astype(np.float64).copy()
    sub_m = pit_mask[y0 : y1 + 1, x0 : x1 + 1]
    z = sub_old.copy()
    h, w = z.shape
    unk_rc = list(zip(*np.nonzero(sub_m)))
    omega = 1.45
    for _ in range(2000):
        max_diff = 0.0
        for r, c in unk_rc:
            s = 0.0
            deg = 0
            if r > 0:
                s += z[r - 1, c]
                deg += 1
            if r + 1 < h:
                s += z[r + 1, c]
                deg += 1
            if c > 0:
                s += z[r, c - 1]
                deg += 1
            if c + 1 < w:
                s += z[r, c + 1]
                deg += 1
            z_gs = s / float(deg)
            z_new = (1.0 - omega) * z[r, c] + omega * z_gs
            if z_new < sub_old[r, c]:
                z_new = sub_old[r, c]
            diff = abs(z_new - z[r, c])
            if diff > max_diff:
                max_diff = diff
            z[r, c] = z_new
        if max_diff < 1e-8:
            break

    out_z = z_grid.copy()
    for r, c in unk_rc:
        out_z[y0 + r, x0 + c] = z[r, c]
    return out_z


def repair_construction_pits_opt_in(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    z_raw: np.ndarray,
    water_state: np.ndarray,
    *,
    bldg_xy: np.ndarray,
    bldg_h: np.ndarray | None = None,
    water_buffer_pixels: int = 2,
    deep_seed_max_z_m: float = -0.5,
    pit_zone_max_z_m: float = 0.25,
    vertical_offset_m: float = 0.0,
    world_z_f64: np.ndarray | None = None,
    min_depth_m: float = 2.0,
    max_pit_pixels: int = 250,
    max_rim_iqr_m: float = 6.0,
    max_sector_rim_range_m: float = 6.0,
    min_higher_sectors: int = 6,
) -> PitRepairResult:
    """Opt-in bounded harmonic pit repair with strict water protection and full decision evidence."""
    # Preserve the public local-Z result while deciding and filling in world coordinates.
    local = np.asarray(z_raw, dtype=np.float32)
    z_orig = (np.asarray(world_z_f64, dtype=np.float64) if world_z_f64 is not None
              else local.astype(np.float64) + float(vertical_offset_m))
    if z_orig.shape != local.shape or not np.isfinite(z_orig).all():
        raise ValueError("Invalid world elevation grid for pit repair.")
    z_work = z_orig.copy()
    water_prot = build_water_protection_mask(water_state, buffer_pixels=water_buffer_pixels, protect_unknown=True)
    repair_mask = np.zeros(z_orig.shape, dtype=bool)

    if len(bldg_xy) == 0:
        return PitRepairResult(
            z_raw=local,
            z_repaired=local.copy(),
            delta_z=np.zeros_like(local),
            repair_mask=repair_mask,
            water_protected_mask=water_prot,
            audit={"repaired_pit_count": 0, "skipped_count": 0, "protected_water_pixels_modified": 0, "repaired_pits": []},
        )

    res_x = float(x_arr[1] - x_arr[0])
    res_y = float(y_arr[1] - y_arr[0])
    px_area = res_x * res_y
    struct2 = ndimage.generate_binary_structure(2, 2)

    b_ix = np.clip(np.round((bldg_xy[:, 0] - float(x_arr[0])) / res_x).astype(int), 0, len(x_arr) - 1)
    b_iy = np.clip(np.round((bldg_xy[:, 1] - float(y_arr[0])) / res_y).astype(int), 0, len(y_arr) - 1)
    bldg_grid = np.zeros(z_orig.shape, dtype=bool)
    bldg_grid[b_iy, b_ix] = True
    built_near = ndimage.binary_dilation(bldg_grid, structure=struct2, iterations=2)
    b_tree = cKDTree(bldg_xy)
    bh_arr = np.asarray(bldg_h, dtype=np.float64) if bldg_h is not None else np.zeros(len(bldg_xy), dtype=np.float64)

    deep_seed = (~water_prot) & built_near & (z_orig < deep_seed_max_z_m)
    pit_zone = (~water_prot) & (z_orig < pit_zone_max_z_m)
    lbl_z, _ = ndimage.label(pit_zone, structure=struct2)
    seed_lbls = np.unique(lbl_z[deep_seed])
    seed_lbls = seed_lbls[seed_lbls > 0]

    repaired_pits: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for pid_idx, lbl_id in enumerate(seed_lbls, start=1):
        m = lbl_z == lbl_id
        n_px = int(m.sum())
        if n_px < 1 or n_px > max_pit_pixels:
            skipped.append({"raw_label": int(lbl_id), "n_pixels": n_px, "reason": "size_out_of_range"})
            continue

        ys_p, xs_p = np.nonzero(m)
        cx_p, cy_p = float(x_arr[xs_p].mean()), float(y_arr[ys_p].mean())
        z_min_p = float(z_orig[m].min())

        rim_mask = ndimage.binary_dilation(m, structure=struct2, iterations=1) & (~m)
        rim_ys, rim_xs = np.nonzero(rim_mask)
        rim_z = z_orig[rim_ys, rim_xs].astype(np.float64)
        if len(rim_z) == 0:
            skipped.append({"raw_label": int(lbl_id), "n_pixels": n_px, "reason": "empty_rim"})
            continue
        rim_q25, rim_q50, rim_q75 = np.quantile(rim_z, [0.25, 0.50, 0.75])
        rim_iqr = float(rim_q75 - rim_q25)
        depth = float(rim_q50 - z_min_p)

        sec_vals: list[list[float]] = [[] for _ in range(8)]
        sec_high = [False] * 8
        for ry, rx, rz in zip(rim_ys, rim_xs, rim_z):
            ang = math.atan2(float(y_arr[ry]) - cy_p, float(x_arr[rx]) - cx_p)
            s_i = int(math.floor(((ang + math.pi) / (2.0 * math.pi)) * 8.0)) % 8
            sec_vals[s_i].append(float(rz))
            if (not water_prot[ry, rx]) and (rz > z_min_p + 1.5):
                sec_high[s_i] = True
        sec_meds = [float(np.median(v)) for v in sec_vals if v]
        sec_range = (max(sec_meds) - min(sec_meds)) if len(sec_meds) >= 2 else 999.0
        sectors_ok = int(sum(sec_high))

        rad_m = max(
            1.5 * max(res_x, res_y),
            0.5 * math.hypot((xs_p.max() - xs_p.min() + 1) * res_x, (ys_p.max() - ys_p.min() + 1) * res_y),
        )
        b_idxs = b_tree.query_ball_point([cx_p, cy_p], r=rad_m)
        max_bh = float(bh_arr[b_idxs].max()) if b_idxs else 0.0
        has_evid = (len(b_idxs) >= 2) or (max_bh >= 15.0)

        if (
            depth < min_depth_m
            or sectors_ok < min_higher_sectors
            or not has_evid
            or rim_iqr > max_rim_iqr_m
            or sec_range > max_sector_rim_range_m
        ):
            skipped.append(
                {
                    "raw_label": int(lbl_id),
                    "cx_m": round(cx_p, 2),
                    "cy_m": round(cy_p, 2),
                    "depth_m": round(depth, 3),
                    "rim_iqr_m": round(rim_iqr, 3),
                    "sec_rim_range_m": round(sec_range, 3),
                    "sectors_ok": sectors_ok,
                    "bldg_count": len(b_idxs),
                }
            )
            continue

        z_before = z_work[m].astype(np.float64).copy()
        z_work = harmonic_fill_pit_patch(z_work, m)
        repair_mask |= m
        z_after = z_work[m].astype(np.float64)
        dz = z_after - z_before
        repaired_pits.append(
            {
                "pit_id": f"PIT_{pid_idx:03d}",
                "n_pixels": n_px,
                "area_m2": round(n_px * px_area, 2),
                "cx_local_m": round(cx_p, 2),
                "cy_local_m": round(cy_p, 2),
                "z_min_before_m": round(z_min_p, 3),
                "z_min_after_m": round(float(z_after.min()), 3),
                "rim_median_m": round(float(rim_q50), 3),
                "max_dz_m": round(float(dz.max()), 3),
                "fill_volume_m3": round(float(np.sum(dz) * px_area), 2),
                "sectors_ok": sectors_ok,
                "bldg_evidence_count": len(b_idxs),
            }
        )

    water_changed = int(np.sum(z_work[water_prot] != z_orig[water_prot]))
    if water_changed != 0:
        raise RuntimeError(f"Water protection mask violation: {water_changed} protected pixels modified!")

    z_local = local.copy()
    z_local[repair_mask] = z_work[repair_mask] - float(vertical_offset_m)
    delta_z = z_local - local
    return PitRepairResult(
        z_raw=local,
        z_repaired=z_local,
        delta_z=delta_z,
        repair_mask=repair_mask,
        water_protected_mask=water_prot,
        audit={
            "repaired_pit_count": len(repaired_pits),
            "skipped_count": len(skipped),
            "vertical_offset_m": float(vertical_offset_m),
            "protected_water_pixels_modified": water_changed,
            "total_pixels_repaired": int(repair_mask.sum()),
            "total_fill_volume_m3": round(sum(p["fill_volume_m3"] for p in repaired_pits), 2),
            "repaired_pits": repaired_pits,
            "skipped_candidates": skipped,
        },
    )
