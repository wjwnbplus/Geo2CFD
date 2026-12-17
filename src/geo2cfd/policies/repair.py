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


# Single source of truth for vertical-interval & elevated-soffit thresholds
DEFAULT_MIN_ELEVATED_MIN_HEIGHT_M: float = 1.5
DEFAULT_MIN_SOFFIT_THICKNESS_M: float = 0.5
DEFAULT_MIN_GROUNDED_THICKNESS_M: float = 1.5
DEFAULT_MIN_SOFFIT_TERRAIN_CLEARANCE_M: float = 0.5
DEFAULT_ATOMIC_SOFFIT_CLEARANCE_M: float = 0.25


@dataclass(frozen=True)
class VerticalIntervalDecision:
    """Result of resolving one member's [z_bot, z_top] against terrain and repair policy."""

    ok: bool
    z_bot: float = 0.0
    z_top: float = 0.0
    is_elevated: bool = False
    error: str | None = None
    clamp_operation: str | None = None
    clamp_reason: str | None = None
    clamp_threshold: str = ""
    declared_z_bot: float | None = None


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
    min_elevated_min_height_m: float = DEFAULT_MIN_ELEVATED_MIN_HEIGHT_M
    min_soffit_thickness_m: float = DEFAULT_MIN_SOFFIT_THICKNESS_M
    min_grounded_thickness_m: float = DEFAULT_MIN_GROUNDED_THICKNESS_M
    min_soffit_terrain_clearance_m: float = DEFAULT_MIN_SOFFIT_TERRAIN_CLEARANCE_M
    atomic_soffit_clearance_m: float = DEFAULT_ATOMIC_SOFFIT_CLEARANCE_M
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
            min_elevated_min_height_m=DEFAULT_MIN_ELEVATED_MIN_HEIGHT_M,
            min_soffit_thickness_m=DEFAULT_MIN_SOFFIT_THICKNESS_M,
            min_grounded_thickness_m=DEFAULT_MIN_GROUNDED_THICKNESS_M,
            min_soffit_terrain_clearance_m=DEFAULT_MIN_SOFFIT_TERRAIN_CLEARANCE_M,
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
            min_elevated_min_height_m=DEFAULT_MIN_ELEVATED_MIN_HEIGHT_M,
            min_soffit_thickness_m=DEFAULT_MIN_SOFFIT_THICKNESS_M,
            min_grounded_thickness_m=DEFAULT_MIN_GROUNDED_THICKNESS_M,
            min_soffit_terrain_clearance_m=DEFAULT_MIN_SOFFIT_TERRAIN_CLEARANCE_M,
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


def vertical_intervals_overlap(
    a_bot: float,
    a_top: float | None,
    b_bot: float,
    b_top: float | None,
    *,
    tol_m: float = 0.25,
) -> bool:
    """Single source of truth for 3D vertical-interval overlap checks (shared by dedup and face arbitration).

    Returns ``False`` when two intervals ``[a_bot, a_top]`` and ``[b_bot, b_top]`` are provably
    vertically disjoint (e.g. a ground-level building [0, 10] beneath an elevated bridge [20, 30]).
    """
    if a_top is not None and float(a_top) <= float(b_bot) + tol_m:
        return False
    if b_top is not None and float(b_top) <= float(a_bot) + tol_m:
        return False
    return True


def normalize_declared_min_height(
    raw_min_height_m: float,
    estimated_height_m: float | None = None,
    *,
    min_elevated_min_height_m: float = DEFAULT_MIN_ELEVATED_MIN_HEIGHT_M,
    min_soffit_thickness_m: float = DEFAULT_MIN_SOFFIT_THICKNESS_M,
) -> float:
    """Single source of truth for accepting or suppressing a declared ``min_height`` across ingest/fusion.

    Note: callers MUST still preserve ``raw_min_height_m`` separately so geometry extrusion can
    audit or quarantine ultra-thin elevated soffits consistently across OSM and Overture inputs.
    """
    mh = float(raw_min_height_m) if raw_min_height_m > 0.0 else 0.0
    if mh < min_elevated_min_height_m:
        return 0.0
    if estimated_height_m is not None and (float(estimated_height_m) - mh) < min_soffit_thickness_m:
        return 0.0
    return mh


def enforce_min_interval_thickness(
    z_bot: float,
    z_top: float,
    *,
    is_elevated: bool,
    policy: GeometryRepairPolicy,
    fallback_height_m: float | None = None,
) -> float:
    """Single source of truth for enforcing minimum physical slab/solid thickness after Z assignment or clustering."""
    min_span = float(policy.min_soffit_thickness_m) if is_elevated else float(policy.min_grounded_thickness_m)
    if z_top < z_bot + min_span:
        if (not is_elevated) and fallback_height_m is not None:
            return float(z_bot + max(2.0, float(fallback_height_m), min_span))
        return float(z_bot + min_span)
    return float(z_top)


def resolve_member_vertical_interval(
    height_m: float,
    min_height_m: float,
    raw_min_height_m: float,
    *,
    t_ref: float,
    t_min: float,
    t_max: float,
    policy: GeometryRepairPolicy,
    grounded_z_bot_override: float | None = None,
) -> VerticalIntervalDecision:
    """Single source of truth resolving a member's [z_bot, z_top] and soffit/grounding decision."""
    h_m = float(height_m)
    min_h = float(min_height_m)
    raw_min_h = float(raw_min_height_m) if raw_min_height_m > 0.0 else min_h
    decl_mh = max(raw_min_h, min_h)

    min_elev = float(policy.min_elevated_min_height_m)
    min_thick = float(policy.min_soffit_thickness_m)
    min_clr = float(policy.min_soffit_terrain_clearance_m)

    z_top = float(t_ref + h_m)
    grounded_bot = (
        float(grounded_z_bot_override)
        if grounded_z_bot_override is not None
        else float(t_min - policy.embed_target_m)
    )

    eff_mh = normalize_declared_min_height(
        decl_mh,
        h_m,
        min_elevated_min_height_m=min_elev,
        min_soffit_thickness_m=min_thick,
    )
    if eff_mh > 0.0:
        z_bot_cand = float(t_ref + eff_mh)
        if z_bot_cand > t_max + min_clr:
            z_top = enforce_min_interval_thickness(z_bot_cand, z_top, is_elevated=True, policy=policy)
            return VerticalIntervalDecision(
                ok=True,
                z_bot=z_bot_cand,
                z_top=z_top,
                is_elevated=True,
            )
        z_top = enforce_min_interval_thickness(
            grounded_bot, z_top, is_elevated=False, policy=policy, fallback_height_m=h_m
        )
        return VerticalIntervalDecision(
            ok=True,
            z_bot=grounded_bot,
            z_top=z_top,
            is_elevated=False,
            clamp_operation="elevated_bottom_grounded",
            clamp_reason="soffit_too_close_to_or_below_terrain",
            clamp_threshold=f"z_bot_cand <= t_max + {min_clr:.2f}m",
            declared_z_bot=z_bot_cand,
        )

    if decl_mh >= min_elev and (h_m - decl_mh) < min_thick and not policy.allow_thin_soffit_grounding:
        return VerticalIntervalDecision(
            ok=False,
            error=(
                f"thin_elevated_soffit_below_min_thickness("
                f"h={h_m:.2f},min_h={decl_mh:.2f},min_thick={min_thick:.2f})"
            ),
        )

    z_top = enforce_min_interval_thickness(
        grounded_bot, z_top, is_elevated=False, policy=policy, fallback_height_m=h_m
    )
    if decl_mh > 0.0:
        return VerticalIntervalDecision(
            ok=True,
            z_bot=grounded_bot,
            z_top=z_top,
            is_elevated=False,
            clamp_operation="min_height_clamped_to_ground",
            clamp_reason="declared_min_height_below_soffit_clearance_threshold",
            clamp_threshold=f"min_height_m >= {min_elev:.2f}m and (height_m - min_height_m) >= {min_thick:.2f}m",
            declared_z_bot=float(t_ref + decl_mh),
        )

    return VerticalIntervalDecision(
        ok=True,
        z_bot=grounded_bot,
        z_top=z_top,
        is_elevated=False,
    )
