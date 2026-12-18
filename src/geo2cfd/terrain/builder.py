"""Terrain builders with P0 DSM guardrails, raster classification inspection, and nodata enforcement.

Design invariants:
- Three v0.1.0 modes: ``flat`` (stable default), ``dtm`` (stable bare-earth), ``dsm`` (guarded);
- Known DSM combined with explicit buildings FAILS standard preflight unless
  ``experimental_dsm_override=True`` is explicitly set (in which case ``suitability='unvalidated'``);
- Inspects actual GeoTIFF tags/metadata rather than trusting a filename like ``dtm.tif``;
- Missing terrain files or raster nodata voids NEVER silently become flat terrain or sea (``nodata_policy='error'``);
- Vertical datum mismatch check for absolute elevations.
"""
from __future__ import annotations

import pathlib
from typing import Any

import numpy as np

from geo2cfd.contracts.domain import DomainSpec, Extent2D, LocalTransform, VerticalDatumKind, VerticalReference
from geo2cfd.contracts.terrain import (
    GroundReferenceMethod,
    TerrainContract,
    TerrainMode,
    TerrainSuitability,
    WaterState,
)
from geo2cfd.terrain.surface import TerrainSurface, make_exact_affine_grid, verify_affine_roundtrip
from geo2cfd.terrain.water import classify_fabdem_zero_ocean_profile


class TerrainGuardrailError(ValueError):
    """Raised when terrain mode/classification violates P0 DSM or bare-earth preflight safety."""


class TerrainNodataError(ValueError):
    """Raised when missing terrain or raster nodata violates ``nodata_policy='error'``."""


class VerticalDatumMismatchError(ValueError):
    """Raised when incompatible absolute elevation datums are combined without an explicit transform."""


DSM_TAG_MARKERS = (
    "dsm",
    "cop-dem",
    "copernicus",
    "glo-30",
    "glo-90",
    "surface_model",
    "digital surface model",
)


def inspect_raster_surface_classification(raster_path: pathlib.Path) -> str:
    """Inspect GeoTIFF tags/descriptions to detect known DSMs regardless of filename."""
    import rasterio

    with rasterio.open(raster_path) as src:
        tags = dict(src.tags())
        for b in range(1, src.count + 1):
            tags.update({f"b{b}_{k}": v for k, v in src.tags(b).items()})
        descs = [d for d in (src.descriptions or ()) if d]

    combined = " ".join(str(v) for v in list(tags.values()) + descs).lower()
    explicit = {str(tags.get(k, "")).strip().lower() for k in ("SURFACE_TYPE", "GEO2CFD_SURFACE_TYPE")}
    if explicit & {"dtm", "bare_earth", "bare_earth_dtm"} and any(
        marker in combined for marker in DSM_TAG_MARKERS
    ):
        return "conflicting"
    explicit_type = str(tags.get("GEO2CFD_SURFACE_TYPE", tags.get("SURFACE_TYPE", ""))).strip().lower()
    if explicit_type in ("dsm", "digital_surface_model"):
        return "dsm"
    if explicit_type in ("dtm", "bare_earth", "bare_earth_dtm"):
        return "dtm"

    for marker in DSM_TAG_MARKERS:
        if marker in combined:
            return "dsm"
    return "unclassified"


def validate_vertical_datum_compatibility(
    terrain_vref: VerticalReference,
    building_heights_are_absolute: bool = False,
    building_vref: VerticalReference | None = None,
) -> None:
    """Reject incompatible absolute elevation datums unless an explicit transform is recorded."""
    if not building_heights_are_absolute:
        # Above-ground building heights (AGL) are relative to local terrain -> no geoid transform needed
        return
    if building_vref is None:
        raise VerticalDatumMismatchError(
            "Absolute building roof elevations require an explicit `building_vref` VerticalReference."
        )
    if terrain_vref.kind != building_vref.kind or terrain_vref.crs != building_vref.crs:
        if not terrain_vref.transform_pipeline and not building_vref.transform_pipeline:
            raise VerticalDatumMismatchError(
                f"Incompatible absolute vertical datums: terrain=({terrain_vref.kind.value}, {terrain_vref.crs}) "
                f"vs buildings=({building_vref.kind.value}, {building_vref.crs}). "
                f"Supply an explicit geoid transformation pipeline or convert heights to AGL."
            )


def build_flat_terrain(
    extent_local: Extent2D,
    *,
    resolution_m: float = 30.0,
    constant_elevation_m: float = 0.0,
    vertical_offset_m: float = 0.0,
    water_state: np.ndarray | None = None,
    name: str = "flat_terrain",
) -> tuple[TerrainSurface, TerrainContract]:
    """Build a stable, verified flat terrain surface (default v0.1.x quickstart mode).

    Applies the same ``z_local = z_world - vertical_offset_m`` vertical transform used by
    ``build_terrain_from_raster`` so flat and raster terrain modes obey a single datum contract.
    """
    nx, ny, _, _, x_arr, y_arr, _ = make_exact_affine_grid(extent_local, resolution_m)
    z_local = float(constant_elevation_m) - float(vertical_offset_m)
    z_grid = np.full((ny, nx), z_local, dtype=np.float32)
    surf = TerrainSurface(x_arr, y_arr, z_grid, water_state=water_state, name=name)
    contract = TerrainContract(
        mode=TerrainMode.FLAT,
        suitability=TerrainSuitability.FLAT_IDEALIZED,
        resolution_m=float(resolution_m),
        pit_repair_enabled=False,
        experimental_dsm_override=False,
        ground_reference_method=GroundReferenceMethod.CONSTANT,
        content_sha256=surf.content_sha256,
        notes=(
            f"Idealized constant-elevation terrain at z_world = {constant_elevation_m:.3f} m "
            f"(vertical_offset_m = {vertical_offset_m:.3f} m, z_local = {z_local:.3f} m)."
        ),
    )
    return surf, contract


def _read_terrain_band_meters(
    src: Any,
    *,
    unit_scale: float,
    raster_name: str,
) -> tuple[np.ndarray, dict[str, float]]:
    """Read band 1 applying internal validity masks, nodata, GDAL scale/offset, and unit conversion.

    Order of operations follows GDAL semantics:
      1. Inspect validity in raw pixel space (band mask, dataset_mask, explicit nodata, finiteness).
      2. Apply GDAL band scale and offset in float64: ``elev_units = raw * scale + offset``.
      3. Convert from declared ``elevation_units`` to meters: ``elev_m = elev_units * unit_scale``.
      4. Mask invalid pixels to ``np.nan`` before reprojection.
    """
    ma = src.read(1, masked=True)
    raw_f64 = np.asarray(ma.data, dtype=np.float64)
    valid = ~np.asarray(np.ma.getmaskarray(ma), dtype=bool)

    try:
        ds_mask = src.dataset_mask()
        if ds_mask is not None and ds_mask.shape == raw_f64.shape:
            valid &= ds_mask > 0
    except Exception:
        pass

    src_nd = src.nodata
    if src_nd is not None:
        if np.isnan(src_nd):
            valid &= np.isfinite(raw_f64)
        else:
            valid &= raw_f64 != float(src_nd)
    valid &= np.isfinite(raw_f64)

    scales = getattr(src, "scales", None)
    offsets = getattr(src, "offsets", None)
    band_scale = float(scales[0]) if (scales and len(scales) >= 1 and scales[0] is not None) else 1.0
    band_offset = float(offsets[0]) if (offsets and len(offsets) >= 1 and offsets[0] is not None) else 0.0
    if (not np.isfinite(band_scale)) or band_scale == 0.0:
        raise ValueError(f"Terrain raster '{raster_name}' has invalid band scale={band_scale!r}.")
    if not np.isfinite(band_offset):
        raise ValueError(f"Terrain raster '{raster_name}' has invalid band offset={band_offset!r}.")

    elev_m = np.where(valid, (raw_f64 * band_scale + band_offset) * float(unit_scale), np.nan)
    valid &= np.isfinite(elev_m)
    out = np.where(valid, elev_m, np.nan).astype(np.float64)

    valid_cnt = int(valid.sum())
    total_cnt = int(raw_f64.size)
    band_audit = {
        "band_scale": float(band_scale),
        "band_offset": float(band_offset),
        "elevation_unit_scale_to_m": float(unit_scale),
        "source_valid_pixels": float(valid_cnt),
        "source_total_pixels": float(total_cnt),
        "source_valid_pixel_fraction": float(valid_cnt / max(total_cnt, 1)),
    }
    return out, band_audit


def build_terrain_from_raster(
    raster_path: pathlib.Path,
    domain_spec: DomainSpec,
    *,
    mode: TerrainMode,
    resolution_m: float = 30.0,
    explicit_buildings: bool = True,
    experimental_dsm_override: bool = False,
    nodata_policy: str = "error",
    elevation_units: str = "m",
    water_state: np.ndarray | None = None,
    fabdem_water_profile: bool = False,
    ground_reference_method: GroundReferenceMethod = GroundReferenceMethod.SAMPLE_MEDIAN,
    retain_world_z: bool = False,
    name: str | None = None,
) -> tuple[TerrainSurface, TerrainContract, dict[str, Any]]:
    """Load and reproject a GeoTIFF onto the exact affine domain grid with P0 DSM & nodata guardrails."""
    import rasterio
    from rasterio.warp import Resampling, reproject

    raster_path = pathlib.Path(raster_path)
    if not raster_path.exists():
        raise TerrainNodataError(
            f"Terrain raster not found: {raster_path}. Missing terrain must NEVER silently fall back to flat terrain."
        )

    if mode == TerrainMode.FLAT:
        raise ValueError("Use build_flat_terrain() for TerrainMode.FLAT.")
    if experimental_dsm_override and mode != TerrainMode.DSM:
        raise TerrainGuardrailError(
            f"Contradictory terrain arguments: experimental_dsm_override=True is only permitted "
            f"when mode=TerrainMode.DSM (got mode={mode.value!r})."
        )

    detected = inspect_raster_surface_classification(raster_path)
    if detected == "conflicting":
        raise TerrainGuardrailError(f"Conflicting DTM and DSM metadata in {raster_path.name}.")
    if mode == TerrainMode.DTM and detected == "dsm":
        if explicit_buildings and not experimental_dsm_override:
            raise TerrainGuardrailError(
                f"Raster '{raster_path.name}' metadata indicates a DSM (surface model with buildings/canopy), "
                f"not a bare-earth DTM! Combining a DSM with explicit buildings double-counts urban morphology. "
                f"Supply a verified bare-earth DTM, switch to terrain.mode='flat', or explicitly set "
                f"mode='dsm' with experimental_dsm_override=True for unvalidated diagnostic geometry."
            )
    if mode == TerrainMode.DSM and explicit_buildings and not experimental_dsm_override:
        raise TerrainGuardrailError(
            "TerrainMode.DSM combined with explicit building extrusion fails standard CFD preflight "
            "(DSM preflight guardrail). Set experimental_dsm_override=True to generate explicitly marked "
            "unvalidated diagnostic geometry, or supply a bare-earth DTM / flat terrain."
        )

    unit_scale = {"m": 1.0, "meter": 1.0, "meters": 1.0, "ft": 0.3048, "feet": 0.3048}.get(
        elevation_units.strip().lower()
    )
    if unit_scale is None:
        raise ValueError(f"Unsupported terrain elevation_units={elevation_units!r}")

    local_tf: LocalTransform = domain_spec.local_transform
    nx, ny, dx, dy, x_local, y_local, dst_tf = make_exact_affine_grid(
        domain_spec.requested_aoi_local, resolution_m, local_transform=local_tf
    )
    rt_err = verify_affine_roundtrip(x_local, y_local, dst_tf, local_tf)

    with rasterio.open(raster_path) as src:
        if src.crs is None:
            raise ValueError(f"Terrain raster '{raster_path.name}' has no CRS metadata.")
        raw_m, band_audit = _read_terrain_band_meters(
            src, unit_scale=float(unit_scale), raster_name=raster_path.name
        )

        dst = np.full((ny, nx), np.nan, dtype=np.float64)
        reproject(
            source=raw_m,
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=np.nan,
            dst_transform=dst_tf,
            dst_crs=local_tf.horizontal_crs,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )

    # Flip from north-up raster rows to south-up local Y grid in float64 world elevation
    # before subtracting vertical_offset_m and casting to float32 (avoids float32 offset drift).
    z_world_su_f64 = np.flipud(dst)
    z_su = (z_world_su_f64 - float(local_tf.vertical_offset_m)).astype(np.float32)
    missing_mask = (~np.isfinite(z_world_su_f64)) | (~np.isfinite(z_su))
    n_missing = int(missing_mask.sum())

    if n_missing > 0:
        if nodata_policy == "error":
            raise TerrainNodataError(
                f"Terrain raster '{raster_path.name}' has {n_missing}/{z_su.size} nodata/uncovered pixels "
                f"inside the domain under nodata_policy='error'. Missing pixels are NEVER silently turned into sea."
            )
        raise ValueError(
            f"Unsupported nodata_policy={nodata_policy!r} with {n_missing} missing pixels "
            f"(only explicit 'error' is permitted in v0.1.0 to avoid silent terrain fabrication)."
        )

    if water_state is not None:
        ws = water_state
    elif fabdem_water_profile:
        ws = classify_fabdem_zero_ocean_profile(z_world_su_f64)
    else:
        ws = np.full((ny, nx), np.uint8(WaterState.LAND), dtype=np.uint8)
    surf = TerrainSurface(
        x_local,
        y_local,
        z_su.astype(np.float32),
        water_state=ws,
        world_z_f64=z_world_su_f64 if retain_world_z else None,
        name=name or raster_path.stem,
    )

    if mode == TerrainMode.DSM or detected == "dsm":
        suitability = TerrainSuitability.UNVALIDATED
        notes = (
            "Experimental DSM override active; terrain is a surface model containing canopy/structures "
            "and is NOT validated bare-earth ground."
        )
    elif detected == "dtm":
        suitability = TerrainSuitability.METADATA_SUPPORTED_DTM
        notes = f"Metadata-tagged DTM reprojected from {raster_path.name} (surface_type=dtm)."
    else:
        suitability = TerrainSuitability.USER_DECLARED_DTM
        notes = (
            f"User-declared DTM reprojected from {raster_path.name}; raster metadata is unclassified "
            f"(no DSM markers detected, bare-earth status is user-asserted rather than independently verified)."
        )

    eff_is_dsm = bool(mode == TerrainMode.DSM or detected == "dsm")
    contract = TerrainContract(
        mode=TerrainMode.DSM if eff_is_dsm else TerrainMode.DTM,
        suitability=suitability,
        resolution_m=float(resolution_m),
        pit_repair_enabled=False,
        experimental_dsm_override=bool(experimental_dsm_override and eff_is_dsm),
        ground_reference_method=ground_reference_method,
        content_sha256=surf.content_sha256,
        notes=notes,
    )
    metrics = {
        "nx": float(nx),
        "ny": float(ny),
        "dx_m": float(dx),
        "dy_m": float(dy),
        "affine_roundtrip_max_err_m": float(rt_err),
        "z_min_m": float(surf.z.min()),
        "z_max_m": float(surf.z.max()),
        "vertical_offset_m": float(local_tf.vertical_offset_m),
        "nodata_pixels": float(n_missing),
        "domain_valid_pixel_fraction": float((z_su.size - n_missing) / max(z_su.size, 1)),
        **band_audit,
    }
    return surf, contract, metrics
