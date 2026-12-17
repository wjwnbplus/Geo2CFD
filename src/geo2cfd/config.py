"""Typed project YAML configuration schema for Geo2CFD."""
from __future__ import annotations

from dataclasses import dataclass, field
import pathlib
from typing import Any

import yaml

from geo2cfd.contracts.buildings import GeometryPolicyProfile
from geo2cfd.contracts.domain import OriginPolicy, VerticalDatumKind, VerticalReference
from geo2cfd.contracts.terrain import GroundReferenceMethod, TerrainMode


def _parse_strict_bool(raw: Any, field_name: str, default: bool = False) -> bool:
    """Strictly parse a YAML boolean; NEVER silently coerce strings like 'false' to True (P1-4)."""
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    raise ValueError(
        f"Configuration field '{field_name}' must be a native YAML boolean (true/false), "
        f"got {type(raw).__name__}: {raw!r}."
    )


@dataclass
class RegionalAnchorConfig:
    name: str
    x_local_m: float
    y_local_m: float
    radius_m: float


@dataclass
class RegionalExperimentalConfig:
    enabled: bool = False
    hard_triangle_budget: int | None = None
    soft_triangle_target: int = 1_000_000
    perimeter_clearance_m: float = 200.0
    coastal_belt_m: float = 300.0
    tile_size_m: float = 250.0
    z0_land_background_m: float = 0.03
    z0_water_background_m: float = 0.0005
    z0_policy_cap_m: float | None = None
    anchors: tuple[RegionalAnchorConfig, ...] = ()


@dataclass
class AOIConfig:
    lon_min: float = 0.0
    lat_min: float = 0.0
    lon_max: float = 0.01
    lat_max: float = 0.01
    acquisition_halo_m: float = 250.0
    horizontal_crs: str = "auto"
    origin_policy: OriginPolicy = OriginPolicy.DOMAIN_CENTER
    explicit_origin_en: tuple[float, float] | None = None
    vertical_offset_m: float = 0.0
    boundary_clip_policy: str = "preserve_intersecting_groups"


@dataclass
class TerrainConfig:
    mode: TerrainMode = TerrainMode.FLAT
    path: str | None = None
    constant_elevation_m: float = 0.0
    resolution_m: float = 30.0
    elevation_units: str = "m"
    vertical_reference: VerticalReference = field(default_factory=VerticalReference)
    nodata_policy: str = "error"
    pit_repair_enabled: bool = False
    experimental_dsm_override: bool = False
    ground_reference_method: GroundReferenceMethod = GroundReferenceMethod.SAMPLE_MEDIAN


@dataclass
class InputsConfig:
    osm_json: str | None = None
    overture_buildings: str | None = None
    overture_parts: str | None = None
    lockfile: str | None = None


@dataclass
class FetchConfig:
    overpass_enabled: bool = True
    overpass_endpoint: str = "https://overpass.openstreetmap.fr/api/interpreter"
    overture_enabled: bool = False
    overture_release: str | None = None
    overture_fetch_parts: bool = True
    copernicus_dsm_enabled: bool = False
    cache_dir: str = "cache"


@dataclass
class HeightConfig:
    unresolved_policy: str = "configured_prior"
    min_height_m: float = 3.0
    height_plausibility_max_m: float = 900.0
    floor_height_profile: str = "global_default_v01"


@dataclass
class ProjectConfig:
    name: str = "unnamed"
    profile: GeometryPolicyProfile = GeometryPolicyProfile.URBAN_EXPLICIT
    output_dir: str = "output"
    aoi: AOIConfig = field(default_factory=AOIConfig)
    terrain: TerrainConfig = field(default_factory=TerrainConfig)
    inputs: InputsConfig = field(default_factory=InputsConfig)
    fetch: FetchConfig = field(default_factory=FetchConfig)
    heights: HeightConfig = field(default_factory=HeightConfig)
    regional_experimental: RegionalExperimentalConfig = field(default_factory=RegionalExperimentalConfig)
    base_dir: pathlib.Path = field(default_factory=lambda: pathlib.Path("."))
    raw: dict[str, Any] = field(default_factory=dict)

    def resolve_path(self, rel_or_abs: str | None) -> pathlib.Path | None:
        if not rel_or_abs:
            return None
        p = pathlib.Path(rel_or_abs)
        return p if p.is_absolute() else (self.base_dir / p)

    @classmethod
    def from_yaml(cls, path: pathlib.Path) -> ProjectConfig:
        path = pathlib.Path(path).resolve()
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

        aoi_raw = data.get("aoi") or {}
        coords_raw = data.get("coordinates") or {}
        origin_raw = coords_raw.get("origin", aoi_raw.get("origin_policy", "domain_center"))
        exp_en = coords_raw.get("explicit_origin_en") or aoi_raw.get("explicit_origin_en")
        aoi_cfg = AOIConfig(
            lon_min=float(aoi_raw.get("lon_min", 0.0)),
            lat_min=float(aoi_raw.get("lat_min", 0.0)),
            lon_max=float(aoi_raw.get("lon_max", 0.01)),
            lat_max=float(aoi_raw.get("lat_max", 0.01)),
            acquisition_halo_m=float(aoi_raw.get("acquisition_halo_m", 250.0)),
            horizontal_crs=str(coords_raw.get("horizontal_crs", aoi_raw.get("horizontal_crs", "auto"))),
            origin_policy=OriginPolicy(origin_raw),
            explicit_origin_en=(float(exp_en[0]), float(exp_en[1])) if exp_en else None,
            vertical_offset_m=float(coords_raw.get("vertical_offset_m", 0.0)),
            boundary_clip_policy=str(aoi_raw.get("boundary_clip_policy", "preserve_intersecting_groups")),
        )

        t_raw = data.get("terrain") or {}
        vr_raw = t_raw.get("vertical_reference") or {}
        vref = VerticalReference(
            kind=VerticalDatumKind(vr_raw.get("kind", "local_engineering")),
            crs=vr_raw.get("crs"),
            elevation_units=str(t_raw.get("elevation_units", "m")),
            geoid_grid=vr_raw.get("geoid_grid"),
            geoid_grid_sha256=vr_raw.get("geoid_grid_sha256"),
            transform_pipeline=vr_raw.get("transform_pipeline"),
        )
        t_cfg = TerrainConfig(
            mode=TerrainMode(t_raw.get("mode", "flat")),
            path=t_raw.get("path"),
            constant_elevation_m=float(t_raw.get("constant_elevation_m", 0.0)),
            resolution_m=float(t_raw.get("resolution_m", 30.0)),
            elevation_units=str(t_raw.get("elevation_units", "m")),
            vertical_reference=vref,
            nodata_policy=str(t_raw.get("nodata_policy", "error")),
            pit_repair_enabled=_parse_strict_bool(
                (t_raw.get("pit_repair") or {}).get("enabled", False),
                "terrain.pit_repair.enabled",
                default=False,
            ),
            experimental_dsm_override=_parse_strict_bool(
                t_raw.get("experimental_dsm_override", False),
                "terrain.experimental_dsm_override",
                default=False,
            ),
            ground_reference_method=GroundReferenceMethod(
                t_raw.get("ground_reference_method", "sample_median")
            ),
        )

        in_raw = data.get("inputs") or {}
        in_cfg = InputsConfig(
            osm_json=in_raw.get("osm_json"),
            overture_buildings=in_raw.get("overture_buildings"),
            overture_parts=in_raw.get("overture_parts"),
            lockfile=in_raw.get("lockfile"),
        )

        f_raw = data.get("fetch") or {}
        f_cfg = FetchConfig(
            overpass_enabled=_parse_strict_bool(f_raw.get("overpass_enabled", True), "fetch.overpass_enabled", True),
            overpass_endpoint=str(f_raw.get("overpass_endpoint", "https://overpass.openstreetmap.fr/api/interpreter")),
            overture_enabled=_parse_strict_bool(f_raw.get("overture_enabled", False), "fetch.overture_enabled", False),
            overture_release=f_raw.get("overture_release"),
            overture_fetch_parts=_parse_strict_bool(
                f_raw.get("overture_fetch_parts", True), "fetch.overture_fetch_parts", True
            ),
            copernicus_dsm_enabled=_parse_strict_bool(
                f_raw.get("copernicus_dsm_enabled", False), "fetch.copernicus_dsm_enabled", False
            ),
            cache_dir=str(f_raw.get("cache_dir", "cache")),
        )

        h_raw = data.get("heights") or {}
        h_cfg = HeightConfig(
            unresolved_policy=str(h_raw.get("unresolved_policy", "configured_prior")),
            min_height_m=float(h_raw.get("min_height_m", 3.0)),
            height_plausibility_max_m=float(h_raw.get("height_plausibility_max_m", 900.0)),
            floor_height_profile=str(h_raw.get("floor_height_profile", "global_default_v01")),
        )

        reg_raw = data.get("regional_experimental") or {}
        reg_anchors: list[RegionalAnchorConfig] = []
        for anc in reg_raw.get("anchors") or []:
            if isinstance(anc, dict):
                reg_anchors.append(
                    RegionalAnchorConfig(
                        name=str(anc.get("name", "anchor")),
                        x_local_m=float(anc.get("x_local_m", 0.0)),
                        y_local_m=float(anc.get("y_local_m", 0.0)),
                        radius_m=float(anc.get("radius_m", 2000.0)),
                    )
                )
        reg_cfg = RegionalExperimentalConfig(
            enabled=_parse_strict_bool(
                reg_raw.get("enabled", False), "regional_experimental.enabled", default=False
            ),
            hard_triangle_budget=(
                int(reg_raw["hard_triangle_budget"])
                if reg_raw.get("hard_triangle_budget") is not None
                else None
            ),
            soft_triangle_target=int(reg_raw.get("soft_triangle_target", 1_000_000)),
            perimeter_clearance_m=float(reg_raw.get("perimeter_clearance_m", 200.0)),
            coastal_belt_m=float(reg_raw.get("coastal_belt_m", 300.0)),
            tile_size_m=float(reg_raw.get("tile_size_m", 250.0)),
            z0_land_background_m=float(reg_raw.get("z0_land_background_m", 0.03)),
            z0_water_background_m=float(reg_raw.get("z0_water_background_m", 0.0005)),
            z0_policy_cap_m=(
                float(reg_raw["z0_policy_cap_m"]) if reg_raw.get("z0_policy_cap_m") is not None else None
            ),
            anchors=tuple(reg_anchors),
        )

        return cls(
            name=str(data.get("name", path.stem)),
            profile=GeometryPolicyProfile(data.get("profile", "urban_explicit")),
            output_dir=str(data.get("output_dir", "output")),
            aoi=aoi_cfg,
            terrain=t_cfg,
            inputs=in_cfg,
            fetch=f_cfg,
            heights=h_cfg,
            regional_experimental=reg_cfg,
            base_dir=path.parent,
            raw=data,
        )
