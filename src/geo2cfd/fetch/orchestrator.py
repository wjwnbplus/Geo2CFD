"""Top-level ``geo2cfd fetch`` orchestrator decoupling remote acquisition from offline build."""
from __future__ import annotations

import pathlib
from typing import Any

from geo2cfd.config import ProjectConfig
from geo2cfd.fetch.copernicus import fetch_copernicus_glo30_dsm
from geo2cfd.fetch.lockfile import LockInputEntry, write_lockfile
from geo2cfd.fetch.overpass import DEFAULT_ENDPOINTS, fetch_overpass_buildings
from geo2cfd.fetch.overture import discover_overture_stac_assets, extract_overture_parquet_subset


def fetch_project_inputs(
    cfg: ProjectConfig,
    *,
    cache_dir_override: pathlib.Path | None = None,
    lock_path_override: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Acquire configured open geodata into immutable cached files and write ``inputs.lock.json``."""
    cache_dir = (
        pathlib.Path(cache_dir_override)
        if cache_dir_override is not None
        else (cfg.resolve_path(cfg.fetch.cache_dir) or (cfg.base_dir / "cache"))
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    lock_path = (
        pathlib.Path(lock_path_override)
        if lock_path_override is not None
        else (cfg.resolve_path(cfg.inputs.lockfile) or (cfg.base_dir / "inputs.lock.json"))
    )

    aoi = (cfg.aoi.lon_min, cfg.aoi.lat_min, cfg.aoi.lon_max, cfg.aoi.lat_max)
    entries: dict[str, LockInputEntry] = {}

    if cfg.fetch.overpass_enabled:
        eps = (cfg.fetch.overpass_endpoint,) + tuple(e for e in DEFAULT_ENDPOINTS if e != cfg.fetch.overpass_endpoint)
        _, osm_entry = fetch_overpass_buildings(
            *aoi,
            cache_dir,
            padding_m=cfg.aoi.acquisition_halo_m,
            endpoints=eps,
        )
        entries["osm"] = osm_entry

    if cfg.fetch.overture_enabled:
        rel_b, assets_b = discover_overture_stac_assets("building", aoi, release=cfg.fetch.overture_release)
        if assets_b:
            _, ov_b_entry = extract_overture_parquet_subset(
                assets_b,
                aoi,
                cache_dir / "overture_buildings.parquet",
                feature_type="building",
                release=rel_b,
            )
            entries["overture_buildings"] = ov_b_entry
        if cfg.fetch.overture_fetch_parts:
            rel_p, assets_p = discover_overture_stac_assets("building_part", aoi, release=rel_b)
            if assets_p:
                _, ov_p_entry = extract_overture_parquet_subset(
                    assets_p,
                    aoi,
                    cache_dir / "overture_parts.parquet",
                    feature_type="building_part",
                    release=rel_p,
                )
                entries["overture_parts"] = ov_p_entry

    if cfg.fetch.copernicus_dsm_enabled:
        _, cop_entry = fetch_copernicus_glo30_dsm(*aoi, cache_dir)
        entries["terrain"] = cop_entry

    return write_lockfile(lock_path, project_name=cfg.name, aoi_lonlat=aoi, inputs=entries)
