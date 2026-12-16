"""Terrain surface construction, four-state water masks, DSM guardrails, and opt-in pit repair."""
from __future__ import annotations

from geo2cfd.terrain.builder import (
    TerrainGuardrailError,
    TerrainNodataError,
    VerticalDatumMismatchError,
    build_flat_terrain,
    build_terrain_from_raster,
    inspect_raster_surface_classification,
    validate_vertical_datum_compatibility,
)
from geo2cfd.terrain.pit_repair import PitRepairResult, harmonic_fill_pit_patch, repair_construction_pits_opt_in
from geo2cfd.terrain.surface import (
    PolygonTerrainStats,
    TerrainSurface,
    make_exact_affine_grid,
    verify_affine_roundtrip,
    write_terrain_stl,
)
from geo2cfd.terrain.water import (
    build_water_protection_mask,
    build_water_state_from_geometries,
    classify_fabdem_zero_ocean_profile,
    compute_coastal_belt_mask,
)

__all__ = [
    "PitRepairResult",
    "PolygonTerrainStats",
    "TerrainGuardrailError",
    "TerrainNodataError",
    "TerrainSurface",
    "VerticalDatumMismatchError",
    "build_flat_terrain",
    "build_terrain_from_raster",
    "build_water_protection_mask",
    "build_water_state_from_geometries",
    "classify_fabdem_zero_ocean_profile",
    "compute_coastal_belt_mask",
    "harmonic_fill_pit_patch",
    "inspect_raster_surface_classification",
    "make_exact_affine_grid",
    "repair_construction_pits_opt_in",
    "validate_vertical_datum_compatibility",
    "verify_affine_roundtrip",
    "write_terrain_stl",
]
