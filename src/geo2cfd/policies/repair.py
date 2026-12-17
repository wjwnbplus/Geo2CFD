"""Geometry repair policy profiles (`urban_explicit` vs `regional`).

Explicitly separates scientific modeling tolerances from geometry primitives so that
silent passage filling, hole deletion, or aggressive simplification never happen without
policy authorization and auditable ``geometry_changes.parquet`` logging.
"""
from __future__ import annotations

from dataclasses import dataclass

from geo2cfd.constants import (
    DEFAULT_AR_LIMIT,
    DEFAULT_EMBED_TARGET_M,
    DEFAULT_MIN_ACCEPTABLE_EMBED_M,
    DEFAULT_MIN_ANGLE_DEG,
    XY_GRID_DEFAULT_M,
)
from geo2cfd.contracts.buildings import GeometryPolicyProfile


@dataclass(frozen=True)
class GeometryRepairPolicy:
    """Parameterized repair and fidelity policy consumed by ``geo2cfd.geometry``."""

    profile: GeometryPolicyProfile
    xy_grid_m: float = XY_GRID_DEFAULT_M
    embed_target_m: float = DEFAULT_EMBED_TARGET_M
    min_acceptable_embed_m: float = DEFAULT_MIN_ACCEPTABLE_EMBED_M

    # Footprint / hole / edge tolerances
    min_member_area_m2: float = 0.25
    min_edge_len_m: float = 0.25
    min_hole_area_m2: float = 4.0
    max_simplify_area_drift_frac: float = 0.01

    # Quality governance & Z-clustering
    z_snap_tol_m: float = 0.05
    ar_limit: float = DEFAULT_AR_LIMIT
    min_angle_deg: float = DEFAULT_MIN_ANGLE_DEG
    max_wall_ar: float = 20.0
    max_wall_subdiv: int = 48

    # Physical-connectivity-modifying repair permissions (strictly gated in urban_explicit!)
    min_soffit_thickness_m: float = 0.5
    allow_thin_soffit_grounding: bool = False
    allow_ghost_skirt_suppression: bool = True
    ghost_skirt_min_area_m2: float = 16.0
    ghost_skirt_min_area_perim_ratio_m: float = 0.50
    ghost_skirt_opening_radius_m: float = 0.75
    ghost_skirt_min_retained_frac: float = 0.25

    allow_enclosed_void_fill: bool = False
    allow_edge_pinch_lowering: bool = False
    edge_pinch_lower_m: float = 0.25
    allow_quality_simplify: bool = False
    quality_simplify_tol_m: float = 0.25
    allow_degenerate_recovery_simplify: bool = False
    recovery_simplify_tols_m: tuple[float, ...] = ()
    allow_pinch_relief_cuts: bool = False
    pinch_cut_schedule: tuple[tuple[float, bool, float], ...] = ()

    # Regional-only capabilities
    allow_thinning: bool = False
    perimeter_clearance_m: float = 0.0

    @classmethod
    def urban_explicit(cls) -> GeometryRepairPolicy:
        """Strict neighborhood / pedestrian-CFD fidelity profile (default v0.1.0)."""
        return cls(
            profile=GeometryPolicyProfile.URBAN_EXPLICIT,
            min_edge_len_m=0.25,
            min_hole_area_m2=4.0,
            max_simplify_area_drift_frac=0.005,
            min_soffit_thickness_m=0.5,
            allow_thin_soffit_grounding=False,
            allow_ghost_skirt_suppression=True,
            allow_enclosed_void_fill=False,
            allow_edge_pinch_lowering=False,
            allow_quality_simplify=False,
            allow_degenerate_recovery_simplify=False,
            recovery_simplify_tols_m=(),
            allow_pinch_relief_cuts=False,
            pinch_cut_schedule=(),
            allow_thinning=False,
            perimeter_clearance_m=0.0,
        )

    @classmethod
    def regional(cls, *, perimeter_clearance_m: float = 200.0) -> GeometryRepairPolicy:
        """Resolution-aware regional CFD profile with logged recovery ladder."""
        return cls(
            profile=GeometryPolicyProfile.REGIONAL,
            min_edge_len_m=0.50,
            min_hole_area_m2=12.0,
            max_simplify_area_drift_frac=0.02,
            min_soffit_thickness_m=0.5,
            allow_thin_soffit_grounding=True,
            allow_ghost_skirt_suppression=True,
            allow_enclosed_void_fill=True,
            allow_edge_pinch_lowering=True,
            edge_pinch_lower_m=0.25,
            allow_quality_simplify=True,
            quality_simplify_tol_m=0.25,
            allow_degenerate_recovery_simplify=True,
            recovery_simplify_tols_m=(0.25, 0.45),
            allow_pinch_relief_cuts=True,
            pinch_cut_schedule=(
                (0.25, True, 0.0),
                (0.25, False, 0.0),
                (0.45, False, 0.0),
                (0.55, False, 0.25),
            ),
            allow_thinning=True,
            perimeter_clearance_m=perimeter_clearance_m,
        )

    @classmethod
    def from_profile(cls, profile: GeometryPolicyProfile) -> GeometryRepairPolicy:
        if profile == GeometryPolicyProfile.URBAN_EXPLICIT:
            return cls.urban_explicit()
        if profile == GeometryPolicyProfile.REGIONAL:
            return cls.regional()
        raise ValueError(f"Unknown GeometryPolicyProfile: {profile!r}")
