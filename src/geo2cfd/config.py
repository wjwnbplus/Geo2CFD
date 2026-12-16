"""Project YAML configuration schema for Geo2CFD (expanded in R2-R6)."""
from __future__ import annotations

from dataclasses import dataclass, field
import pathlib
from typing import Any

import yaml

from geo2cfd.contracts.buildings import GeometryPolicyProfile
from geo2cfd.contracts.terrain import TerrainMode


@dataclass
class TerrainConfig:
    mode: TerrainMode = TerrainMode.FLAT
    path: str | None = None
    constant_elevation_m: float = 0.0
    resolution_m: float = 30.0
    elevation_units: str = "m"
    nodata_policy: str = "error"
    pit_repair_enabled: bool = False
    experimental_dsm_override: bool = False


@dataclass
class ProjectConfig:
    name: str = "unnamed"
    profile: GeometryPolicyProfile = GeometryPolicyProfile.URBAN_EXPLICIT
    terrain: TerrainConfig = field(default_factory=TerrainConfig)
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: pathlib.Path) -> ProjectConfig:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        t_raw = data.get("terrain") or {}
        t_cfg = TerrainConfig(
            mode=TerrainMode(t_raw.get("mode", "flat")),
            path=t_raw.get("path"),
            constant_elevation_m=float(t_raw.get("constant_elevation_m", 0.0)),
            resolution_m=float(t_raw.get("resolution_m", 30.0)),
            elevation_units=str(t_raw.get("elevation_units", "m")),
            nodata_policy=str(t_raw.get("nodata_policy", "error")),
            pit_repair_enabled=bool((t_raw.get("pit_repair") or {}).get("enabled", False)),
            experimental_dsm_override=bool(t_raw.get("experimental_dsm_override", False)),
        )
        return cls(
            name=str(data.get("name", path.stem)),
            profile=GeometryPolicyProfile(data.get("profile", "urban_explicit")),
            terrain=t_cfg,
            raw=data,
        )
