"""Mesh artifact, group catalog, and embedded_solids geometry contracts."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from geo2cfd.constants import GEOMETRY_CONTRACT_EMBEDDED_SOLIDS


class GeometryContractKind(str, Enum):
    """Geometry contract kinds (only ``embedded_solids`` is shipped in v0.1.0)."""

    EMBEDDED_SOLIDS = GEOMETRY_CONTRACT_EMBEDDED_SOLIDS


REQUIRED_CATALOG_COLUMNS: tuple[str, ...] = (
    "group_id",
    "triangle_start",
    "triangle_count",
    "triangle_sha256",
    "role_start",
    "role_count",
    "member_count",
    "expected_volume_m3",
    "ground_reference_m",
    "embedding_target_m",
    "geometry_policy",
    "signed_volume_m3",
    "z_bot_m",
    "z_top_m",
    "has_elevated_soffit",
    "tall_height_supported",
    "n_bad_quality_tris",
    "max_ar",
    "min_angle_deg",
    "footprint_wkb",
)


@dataclass(frozen=True)
class GroupCatalogRecord:
    """Authoritative per-group catalog row linking STL bytes, roles, and planar evidence."""

    group_id: str
    triangle_start: int
    triangle_count: int
    triangle_sha256: str
    role_start: int
    role_count: int
    member_count: int
    expected_volume_m3: float
    ground_reference_m: float
    embedding_target_m: float
    geometry_policy: str
    z_bot_m: float | None = None
    z_top_m: float | None = None
    has_elevated_soffit: bool = False
    n_bad_quality_tris: int = 0
    footprint_wkb: bytes = b""
    planar_evidence_json: str = ""


@dataclass(frozen=True)
class EmbeddedSolidsContract:
    """Machine-readable ``embedded_solids`` manifest block."""

    geometry_contract: str = GEOMETRY_CONTRACT_EMBEDDED_SOLIDS
    length_unit: str = "m"
    buildings_closed: bool = True
    buildings_oriented: bool = True
    terrain_closed: bool = False
    terrain_boundary_loops: int = 1
    terrain_normal_direction: str = "up"
    intentional_intersections: bool = True
    conformal: bool = False
    closed_fluid_domain: bool = False
    requested_embedding_depth_m: float = 4.0
    min_acceptable_embedding_depth_m: float = 2.5
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "geometry_contract": self.geometry_contract,
            "length_unit": self.length_unit,
            "buildings": {
                "closed": bool(self.buildings_closed),
                "oriented": bool(self.buildings_oriented),
            },
            "terrain": {
                "closed": bool(self.terrain_closed),
                "boundary_loops": int(self.terrain_boundary_loops),
                "normal_direction": self.terrain_normal_direction,
            },
            "assembly": {
                "intentional_intersections": bool(self.intentional_intersections),
                "conformal": bool(self.conformal),
                "closed_fluid_domain": bool(self.closed_fluid_domain),
            },
            "embedding": {
                "requested_depth_m": float(self.requested_embedding_depth_m),
                "min_acceptable_depth_m": float(self.min_acceptable_embedding_depth_m),
            },
        }
        if self.extra:
            payload["extra"] = dict(self.extra)
        return payload
