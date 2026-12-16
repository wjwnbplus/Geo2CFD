"""Decoupled remote geodata fetchers and inputs.lock.json management."""
from __future__ import annotations

from geo2cfd.fetch.copernicus import copernicus_tile_name, copernicus_tile_url, fetch_copernicus_glo30_dsm
from geo2cfd.fetch.lockfile import LOCKFILE_SCHEMA_VERSION, LockInputEntry, sha256_bytes, sha256_file, write_lockfile
from geo2cfd.fetch.orchestrator import fetch_project_inputs
from geo2cfd.fetch.overpass import (
    OverpassFetchError,
    OverpassQuerySizeError,
    OverpassRateLimitError,
    build_overpass_building_query,
    fetch_overpass_buildings,
)
from geo2cfd.fetch.overture import discover_overture_stac_assets, extract_overture_parquet_subset

__all__ = [
    "LOCKFILE_SCHEMA_VERSION",
    "LockInputEntry",
    "OverpassFetchError",
    "OverpassQuerySizeError",
    "OverpassRateLimitError",
    "build_overpass_building_query",
    "copernicus_tile_name",
    "copernicus_tile_url",
    "discover_overture_stac_assets",
    "extract_overture_parquet_subset",
    "fetch_copernicus_glo30_dsm",
    "fetch_project_inputs",
    "fetch_overpass_buildings",
    "sha256_bytes",
    "sha256_file",
    "write_lockfile",
]
