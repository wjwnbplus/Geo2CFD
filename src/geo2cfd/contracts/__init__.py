"""Typed contracts shared across Geo2CFD modules."""
from __future__ import annotations

from geo2cfd.contracts.audit import (
    AssessmentCategory,
    CheckResult,
    CoverageInfo,
    VerificationLevel,
    VerificationReport,
    VerificationStatus,
)
from geo2cfd.contracts.buildings import (
    GEOMETRY_CHANGES_REQUIRED_COLUMNS,
    GeometryChangeRecord,
    GeometryPolicyProfile,
    UndergroundState,
)
from geo2cfd.contracts.domain import (
    DomainSpec,
    Extent2D,
    LocalTransform,
    OriginPolicy,
    PrecisionPolicy,
    VerticalDatumKind,
    VerticalReference,
)
from geo2cfd.contracts.mesh import (
    REQUIRED_CATALOG_COLUMNS,
    EmbeddedSolidsContract,
    GeometryContractKind,
    GroupCatalogRecord,
)
from geo2cfd.contracts.terrain import (
    GroundReferenceMethod,
    TerrainContract,
    TerrainMode,
    TerrainSuitability,
    WaterState,
)

__all__ = [
    "AssessmentCategory",
    "CheckResult",
    "CoverageInfo",
    "DomainSpec",
    "EmbeddedSolidsContract",
    "Extent2D",
    "GEOMETRY_CHANGES_REQUIRED_COLUMNS",
    "GeometryChangeRecord",
    "GeometryContractKind",
    "GeometryPolicyProfile",
    "GroundReferenceMethod",
    "GroupCatalogRecord",
    "LocalTransform",
    "OriginPolicy",
    "PrecisionPolicy",
    "REQUIRED_CATALOG_COLUMNS",
    "TerrainContract",
    "TerrainMode",
    "TerrainSuitability",
    "UndergroundState",
    "VerificationLevel",
    "VerificationReport",
    "VerificationStatus",
    "VerticalDatumKind",
    "VerticalReference",
    "WaterState",
]
