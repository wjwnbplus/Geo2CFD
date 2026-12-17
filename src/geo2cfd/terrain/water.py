"""Four-state spatial water classification and coastal belt utilities.

Replaces global zero-elevation ocean heuristics with explicit four-state classification:
  - ``WaterState.LAND`` (0)
  - ``WaterState.WATER_INLAND`` (1)
  - ``WaterState.WATER_OCEAN`` (2)
  - ``WaterState.UNKNOWN`` (3)

Explicitly handles empty ocean masks in distance transforms (preventing false coastal-belt artifacts on land-only rasters).
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy import ndimage
import shapely
from shapely.geometry.base import BaseGeometry

from geo2cfd.contracts.terrain import WaterState


def compute_coastal_belt_mask(
    water_state: np.ndarray,
    res_m: float,
    belt_m: float = 300.0,
) -> np.ndarray:
    """Return boolean mask of LAND cells within ``belt_m`` of ``WATER_OCEAN`` cells.

    Works at any resolution ``res_m`` and explicitly returns all-False when no ocean
    cells exist (fixing scipy ``distance_transform_edt`` all-True origin artifact).
    """
    if not math.isfinite(float(res_m)) or res_m <= 0.0:
        raise ValueError(f"Resolution res_m must be finite and positive, got {res_m}")
    if not math.isfinite(float(belt_m)):
        raise ValueError(f"Coastal belt_m must be finite, got {belt_m}")
    if belt_m <= 0.0:
        return np.zeros(water_state.shape, dtype=bool)

    ocean = water_state == np.uint8(WaterState.WATER_OCEAN)
    if not np.any(ocean):
        return np.zeros(water_state.shape, dtype=bool)

    dist_m = ndimage.distance_transform_edt(~ocean) * float(res_m)
    is_land = water_state == np.uint8(WaterState.LAND)
    return is_land & (dist_m <= float(belt_m) + 1e-9)


def build_water_state_from_geometries(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    *,
    ocean_geoms: Sequence[BaseGeometry] | None = None,
    inland_geoms: Sequence[BaseGeometry] | None = None,
    known_coverage_geom: BaseGeometry | None = None,
    default_state: WaterState = WaterState.LAND,
) -> np.ndarray:
    """Rasterize explicit vetted ocean/inland-water geometries into a four-state WaterState grid.

    Pixels outside ``known_coverage_geom`` (when provided) are explicitly preserved as
    ``WaterState.UNKNOWN`` rather than guessed as land or sea.
    """
    ny, nx = len(y_arr), len(x_arr)
    state = np.full((ny, nx), np.uint8(default_state), dtype=np.uint8)

    if known_coverage_geom is None and not ocean_geoms and not inland_geoms:
        return state

    XX, YY = np.meshgrid(np.asarray(x_arr, dtype=np.float64), np.asarray(y_arr, dtype=np.float64))
    pts = shapely.points(XX.ravel(), YY.ravel())

    known = (
        shapely.covers(known_coverage_geom, pts).reshape(ny, nx)
        if known_coverage_geom is not None
        else None
    )

    if inland_geoms:
        inland_union = shapely.unary_union(list(inland_geoms))
        if not inland_union.is_empty:
            in_m = shapely.covers(inland_union, pts).reshape(ny, nx)
            state[in_m] = np.uint8(WaterState.WATER_INLAND)

    if ocean_geoms:
        ocean_union = shapely.unary_union(list(ocean_geoms))
        if not ocean_union.is_empty:
            oc_m = shapely.covers(ocean_union, pts).reshape(ny, nx)
            state[oc_m] = np.uint8(WaterState.WATER_OCEAN)

    # Always enforce known_coverage_geom last so out-of-coverage pixels remain UNKNOWN
    # even when supplied water polygons extend beyond the vetted coverage region.
    if known is not None:
        state[~known] = np.uint8(WaterState.UNKNOWN)

    return state


def build_water_protection_mask(
    water_state: np.ndarray,
    *,
    buffer_pixels: int = 2,
    protect_unknown: bool = True,
) -> np.ndarray:
    """Build dilated protection mask covering ocean, inland water, and (by default) unknown pixels."""
    base = (water_state == np.uint8(WaterState.WATER_OCEAN)) | (
        water_state == np.uint8(WaterState.WATER_INLAND)
    )
    if protect_unknown:
        base = base | (water_state == np.uint8(WaterState.UNKNOWN))
    if buffer_pixels <= 0 or not np.any(base):
        return base
    struct2 = ndimage.generate_binary_structure(2, 2)
    return ndimage.binary_dilation(base, structure=struct2, iterations=int(buffer_pixels))


def classify_fabdem_zero_ocean_profile(
    z_grid: np.ndarray,
    nodata_ocean_mask: np.ndarray | None = None,
    *,
    min_ocean_px: int = 1000,
    estuary_max_z_m: float = 1.5,
    inland_flat_std_m: float = 0.04,
    inland_min_px: int = 18,
) -> np.ndarray:
    """Source-specific FABDEM V1-2 water classifier (opt-in for Shenzhen/coastal FABDEM profiles ONLY).

    NEVER invoke automatically on arbitrary DTMs, polders, or flat synthetic domains.
    """
    z = np.asarray(z_grid, dtype=np.float64)
    ny, nx = z.shape
    nd_sea = (
        np.asarray(nodata_ocean_mask, dtype=bool)
        if nodata_ocean_mask is not None
        else np.zeros((ny, nx), dtype=bool)
    )

    zero_m = nd_sea | (np.abs(z) <= 1e-4)
    lbl, _ = ndimage.label(zero_m)
    bnd_lbls = np.unique(np.concatenate([lbl[0, :], lbl[-1, :], lbl[:, 0], lbl[:, -1]]))
    bnd_lbls = bnd_lbls[bnd_lbls > 0]
    sizes = np.bincount(lbl.ravel())
    ocean_lbls = [int(l) for l in bnd_lbls if int(sizes[l]) >= min_ocean_px]
    sea_true = nd_sea | np.isin(lbl, ocean_lbls)

    # Sea-connected low estuaries
    if np.any(sea_true):
        lbl_low, _ = ndimage.label(sea_true | (z <= estuary_max_z_m))
        sea_lbls = np.unique(lbl_low[sea_true])
        estuary = np.isin(lbl_low, sea_lbls[sea_lbls > 0]) & (~sea_true)
    else:
        estuary = np.zeros((ny, nx), dtype=bool)

    # Flat inland water bodies
    z_m3 = ndimage.uniform_filter(z, size=3)
    z_sq3 = ndimage.uniform_filter(z * z, size=3)
    z_std3 = np.sqrt(np.maximum(z_sq3 - z_m3 * z_m3, 0.0))
    flat_mask = (z_std3 < inland_flat_std_m) & (~sea_true) & (~estuary)
    lbl_fl, _ = ndimage.label(flat_mask)
    fl_sizes = np.bincount(lbl_fl.ravel())
    inland_lbls = np.nonzero(fl_sizes >= inland_min_px)[0]
    inland_lbls = inland_lbls[inland_lbls > 0]
    inland = np.isin(lbl_fl, inland_lbls)

    state = np.full((ny, nx), np.uint8(WaterState.LAND), dtype=np.uint8)
    state[estuary | inland] = np.uint8(WaterState.WATER_INLAND)
    state[sea_true] = np.uint8(WaterState.WATER_OCEAN)
    return state
