"""Terrain builders with P0 DSM guardrails, raster classification inspection, and nodata enforcement.

Implements Astra audit §1.1, §1.3, §1.4:
- Three v0.1.0 modes: ``flat`` (stable default), ``dtm`` (stable bare-earth), ``dsm`` (guarded);
- Known DSM combined with explicit buildings FAILS standard preflight unless
  ``experimental_dsm_override=True`` is explicitly set (in which case ``suitability='unvalidated'``);
- Inspects actual GeoTIFF tags/metadata rather than trusting a filename like ``dtm.tif``;
- Missing terrain files or raster nodata voids NEVER silently become flat terrain or sea (``nodata_policy='error'``);
- Vertical datum mismatch check for absolute elevations.
"""
from __future__ import annotations

import pathlib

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
    """Inspect GeoTIFF tags/descriptions to detect known DSMs regardless of filename (Astra §1.1)."""
    import rasterio

    with rasterio.open(raster_path) as src:
        tags = dict(src.tags())
        for b in range(1, src.count + 1):
            tags.update({f"b{b}_{k}": v for k, v in src.tags(b).items()})
        descs = [d for d in (src.descriptions or ()) if d]

    explicit_type = str(tags.get("GEO2CFD_SURFACE_TYPE", tags.get("SURFACE_TYPE", ""))).strip().lower()
    if explicit_type in ("dsm", "digital_surface_model"):
        return "dsm"
    if explicit_type in ("dtm", "bare_earth", "bare_earth_dtm"):
        return "dtm"

    combined = " ".join(str(v) for v in list(tags.values()) + descs).lower()
    for marker in DSM_TAG_MARKERS:
        if marker in combined:
            return "dsm"
    return "unclassified"


def validate_vertical_datum_compatibility(
    terrain_vref: VerticalReference,
    building_heights_are_absolute: bool = False,
    building_vref: VerticalReference | None = None,
) -> None:
    """Reject incompatible absolute elevation datums unless an explicit transform is recorded (Astra §1.3)."""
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
    water_state: np.ndarray | None = None,
    name: str = "flat_terrain",
) -> tuple[TerrainSurface, TerrainContract]:
    """Build a stable, verified flat terrain surface (default v0.1.0 quickstart mode)."""
    nx, ny, _, _, x_arr, y_arr, _ = make_exact_affine_grid(extent_local, resolution_m)
    z_grid = np.full((ny, nx), float(constant_elevation_m), dtype=np.float32)
    surf = TerrainSurface(x_arr, y_arr, z_grid, water_state=water_state, name=name)
    contract = TerrainContract(
        mode=TerrainMode.FLAT,
        suitability=TerrainSuitability.FLAT_IDEALIZED,
        resolution_m=float(resolution_m),
        pit_repair_enabled=False,
        experimental_dsm_override=False,
        ground_reference_method=GroundReferenceMethod.CONSTANT,
        content_sha256=surf.content_sha256,
        notes=f"Idealized constant-elevation terrain at z = {constant_elevation_m:.3f} m.",
    )
    return surf, contract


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
    ground_reference_method: GroundReferenceMethod = GroundReferenceMethod.SAMPLE_MEDIAN,
    name: str | None = None,
) -> tuple[TerrainSurface, TerrainContract, dict[str, float]]:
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

    detected = inspect_raster_surface_classification(raster_path)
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
            "(Astra P0 guardrail). Set experimental_dsm_override=True to generate explicitly marked "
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
        raw = src.read(1).astype(np.float32)
        src_nd = src.nodata
        if src_nd is not None and np.isfinite(src_nd):
            raw = np.where(raw == np.float32(src_nd), np.nan, raw)
        raw = np.where(np.isfinite(raw), raw * np.float32(unit_scale), np.nan).astype(np.float32)

        dst = np.full((ny, nx), np.nan, dtype=np.float32)
        reproject(
            source=raw,
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=np.nan,
            dst_transform=dst_tf,
            dst_crs=local_tf.horizontal_crs,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )

    # Flip from north-up raster rows to south-up local Y grid
    z_su = np.flipud(dst) - np.float32(local_tf.vertical_offset_m)
    missing_mask = ~np.isfinite(z_su)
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

    ws = water_state if water_state is not None else np.full((ny, nx), np.uint8(WaterState.LAND), dtype=np.uint8)
    surf = TerrainSurface(
        x_local,
        y_local,
        z_su.astype(np.float32),
        water_state=ws,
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

    contract = TerrainContract(
        mode=TerrainMode.DSM if (mode == TerrainMode.DSM or detected == "dsm") else TerrainMode.DTM,
        suitability=suitability,
        resolution_m=float(resolution_m),
        pit_repair_enabled=False,
        experimental_dsm_override=bool(experimental_dsm_override),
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
        "nodata_pixels": float(n_missing),
    }
    return surf, contract, metrics
