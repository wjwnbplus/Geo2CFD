"""Building normalization, fusion, policy profile, and geometry-change ledger contracts."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class UndergroundState(str, Enum):
    """Three-state underground classification (never resurrect confirmed tombstones)."""

    ABOVE_GROUND = "above_ground"
    UNDERGROUND_TOMBSTONE = "underground_tombstone"
    UNCERTAIN = "uncertain"


class GeometryPolicyProfile(str, Enum):
    """v0.1.0 geometry repair policy profiles (Astra audit §3.4)."""

    URBAN_EXPLICIT = "urban_explicit"
    REGIONAL = "regional"


@dataclass(frozen=True)
class GeometryChangeRecord:
    """Single auditable entry in ``geometry_changes.parquet`` (§3.4)."""

    group_id: str
    operation: str
    reason: str
    threshold: str
    affected_source_ids: tuple[str, ...]
    area_before_m2: float
    area_after_m2: float
    volume_before_m3: float
    volume_after_m3: float
    holes_before: int
    holes_after: int
    elevation_delta_m: float
    changes_physical_connectivity: bool
    original_wkb: bytes = b""
    resulting_wkb: bytes = b""

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_id": self.group_id,
            "operation": self.operation,
            "reason": self.reason,
            "threshold": self.threshold,
            "affected_source_ids": list(self.affected_source_ids),
            "area_before_m2": float(self.area_before_m2),
            "area_after_m2": float(self.area_after_m2),
            "volume_before_m3": float(self.volume_before_m3),
            "volume_after_m3": float(self.volume_after_m3),
            "holes_before": int(self.holes_before),
            "holes_after": int(self.holes_after),
            "elevation_delta_m": float(self.elevation_delta_m),
            "changes_physical_connectivity": bool(self.changes_physical_connectivity),
        }


GEOMETRY_CHANGES_REQUIRED_COLUMNS: tuple[str, ...] = (
    "group_id",
    "operation",
    "reason",
    "threshold",
    "affected_source_ids",
    "area_before_m2",
    "area_after_m2",
    "volume_before_m3",
    "volume_after_m3",
    "holes_before",
    "holes_after",
    "elevation_delta_m",
    "changes_physical_connectivity",
)
