"""Multi-source deduplication, underground tombstones, adaptive height fusion, and grouping."""
from __future__ import annotations

from geo2cfd.fusion.dedup import (
    DeduplicationResult,
    deduplicate_sources_with_tombstones,
    suppress_outlines_covered_by_parts,
)
from geo2cfd.fusion.grouping import GroupPlan, build_group_plans
from geo2cfd.fusion.heights import (
    HeightFusionResult,
    ResolvedBuildingRecord,
    area_bin_label,
    fuse_building_heights,
    run_adaptive_spatial_cv,
    weighted_quantiles,
)

__all__ = [
    "DeduplicationResult",
    "GroupPlan",
    "HeightFusionResult",
    "ResolvedBuildingRecord",
    "area_bin_label",
    "build_group_plans",
    "deduplicate_sources_with_tombstones",
    "fuse_building_heights",
    "run_adaptive_spatial_cv",
    "suppress_outlines_covered_by_parts",
    "weighted_quantiles",
]
