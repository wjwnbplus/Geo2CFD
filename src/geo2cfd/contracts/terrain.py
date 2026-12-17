"""Terrain mode, water classification, and suitability contracts."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import Any


class TerrainMode(str, Enum):
    """v0.1.0 supported terrain modes (dsm_reconstructed deferred to v0.2+)."""

    FLAT = "flat"
    DTM = "dtm"
    DSM = "dsm"


class TerrainSuitability(str, Enum):
    """Explicit scientific suitability label for terrain+building combinations."""

    VALIDATED_BARE_EARTH = "validated_bare_earth"
    METADATA_SUPPORTED_DTM = "metadata_supported_dtm"
    USER_DECLARED_DTM = "user_declared_dtm"
    FLAT_IDEALIZED = "flat_idealized"
    UNVALIDATED = "unvalidated"
    REJECTED = "rejected"


class WaterState(IntEnum):
    """Four-state spatial water classification (Astra audit §1.4)."""

    LAND = 0
    WATER_INLAND = 1
    WATER_OCEAN = 2
    UNKNOWN = 3


class GroundReferenceMethod(str, Enum):
    """Method used to compute nominal ground reference elevation T_ref."""

    SAMPLE_MEDIAN = "sample_median"
    AREA_WEIGHTED_MEAN = "area_weighted_mean"
    CENTROID = "centroid"
    CONSTANT = "constant"


@dataclass(frozen=True)
class TerrainContract:
    """Serialized terrain surface metadata and provenance contract."""

    mode: TerrainMode
    suitability: TerrainSuitability
    resolution_m: float
    closed: bool = False
    boundary_loops: int = 1
    normal_direction: str = "up"
    pit_repair_enabled: bool = False
    experimental_dsm_override: bool = False
    ground_reference_method: GroundReferenceMethod = GroundReferenceMethod.SAMPLE_MEDIAN
    content_sha256: str | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "suitability": self.suitability.value,
            "resolution_m": float(self.resolution_m),
            "closed": bool(self.closed),
            "boundary_loops": int(self.boundary_loops),
            "normal_direction": self.normal_direction,
            "pit_repair_enabled": bool(self.pit_repair_enabled),
            "experimental_dsm_override": bool(self.experimental_dsm_override),
            "ground_reference_method": self.ground_reference_method.value,
            "content_sha256": self.content_sha256,
            "notes": self.notes,
        }
