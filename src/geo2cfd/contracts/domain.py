"""Domain, CRS, vertical datum, and coordinate precision contracts."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class VerticalDatumKind(str, Enum):
    ORTHOMETRIC = "orthometric"
    ELLIPSOIDAL = "ellipsoidal"
    LOCAL_ENGINEERING = "local_engineering"
    RELATIVE_AGL = "relative_agl"


class OriginPolicy(str, Enum):
    DOMAIN_CENTER = "domain_center"
    SOUTHWEST_CORNER = "southwest_corner"
    EXPLICIT = "explicit"


@dataclass(frozen=True)
class Extent2D:
    """Axis-aligned 2D bounding box in projected or local coordinates."""

    xmin: float
    ymin: float
    xmax: float
    ymax: float

    def __post_init__(self) -> None:
        if self.xmax <= self.xmin or self.ymax <= self.ymin:
            raise ValueError(
                f"Invalid Extent2D: xmin={self.xmin}, xmax={self.xmax}, "
                f"ymin={self.ymin}, ymax={self.ymax}"
            )

    @property
    def width(self) -> float:
        return self.xmax - self.xmin

    @property
    def height(self) -> float:
        return self.ymax - self.ymin

    @property
    def center(self) -> tuple[float, float]:
        return (0.5 * (self.xmin + self.xmax), 0.5 * (self.ymin + self.ymax))

    def to_dict(self) -> dict[str, float]:
        return {
            "xmin": float(self.xmin),
            "ymin": float(self.ymin),
            "xmax": float(self.xmax),
            "ymax": float(self.ymax),
        }


@dataclass(frozen=True)
class VerticalReference:
    """First-class vertical datum contract (Astra audit §1.3)."""

    kind: VerticalDatumKind = VerticalDatumKind.LOCAL_ENGINEERING
    crs: str | None = None
    elevation_units: str = "m"
    geoid_grid: str | None = None
    geoid_grid_sha256: str | None = None
    transform_pipeline: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "crs": self.crs,
            "elevation_units": self.elevation_units,
            "geoid_grid": self.geoid_grid,
            "geoid_grid_sha256": self.geoid_grid_sha256,
            "transform_pipeline": self.transform_pipeline,
        }


@dataclass(frozen=True)
class LocalTransform:
    """Invertible world-projected to local-Cartesian metric translation contract."""

    horizontal_crs: str
    origin_policy: OriginPolicy
    origin_easting_m: float
    origin_northing_m: float
    vertical_offset_m: float = 0.0
    meridian_convergence_deg: float = 0.0
    convergence_variation_deg: float = 0.0
    horizontal_unit_name: str = "metre"
    horizontal_unit_to_m: float = 1.0

    def world_to_local(self, easting: float, northing: float, z: float = 0.0) -> tuple[float, float, float]:
        """Convert native projected CRS coordinates ``(easting, northing)`` to local meters."""
        s = float(self.horizontal_unit_to_m)
        return (
            easting * s - self.origin_easting_m,
            northing * s - self.origin_northing_m,
            z - self.vertical_offset_m,
        )

    def local_to_world(self, x: float, y: float, z: float = 0.0) -> tuple[float, float, float]:
        """Convert local meters back to native projected CRS coordinates."""
        s = float(self.horizontal_unit_to_m)
        return (
            (x + self.origin_easting_m) / s,
            (y + self.origin_northing_m) / s,
            z + self.vertical_offset_m,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "horizontal_crs": self.horizontal_crs,
            "horizontal_unit_name": self.horizontal_unit_name,
            "horizontal_unit_to_m": float(self.horizontal_unit_to_m),
            "origin_policy": self.origin_policy.value,
            "origin_easting_m": float(self.origin_easting_m),
            "origin_northing_m": float(self.origin_northing_m),
            "vertical_offset_m": float(self.vertical_offset_m),
            "meridian_convergence_deg": float(self.meridian_convergence_deg),
            "convergence_variation_deg": float(self.convergence_variation_deg),
        }


@dataclass(frozen=True)
class PrecisionPolicy:
    """Coordinate quantization and float32 serialization safety policy."""

    xy_grid_m: float = 1.0 / 64.0
    max_float32_ulp_m: float = 1.0 / 128.0
    check_roundtrip_collisions: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "xy_grid_m": float(self.xy_grid_m),
            "max_float32_ulp_m": float(self.max_float32_ulp_m),
            "check_roundtrip_collisions": bool(self.check_roundtrip_collisions),
        }


@dataclass(frozen=True)
class DomainSpec:
    """Complete spatial domain specification distinguishing all three extents (§5.2)."""

    requested_aoi_local: Extent2D
    acquisition_halo_local: Extent2D
    delivered_domain_local: Extent2D
    local_transform: LocalTransform
    vertical_reference: VerticalReference = field(default_factory=VerticalReference)
    precision_policy: PrecisionPolicy = field(default_factory=PrecisionPolicy)
    boundary_clip_policy: str = "preserve_intersecting_groups"

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested_aoi_local": self.requested_aoi_local.to_dict(),
            "acquisition_halo_local": self.acquisition_halo_local.to_dict(),
            "delivered_domain_local": self.delivered_domain_local.to_dict(),
            "local_transform": self.local_transform.to_dict(),
            "vertical_reference": self.vertical_reference.to_dict(),
            "precision_policy": self.precision_policy.to_dict(),
            "boundary_clip_policy": self.boundary_clip_policy,
        }
