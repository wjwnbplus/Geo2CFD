"""Geometry repair policy profiles (`urban_explicit` vs `regional`).

Explicitly separates scientific modeling tolerances from geometry primitives so that
silent passage filling, hole deletion, or aggressive simplification never happen without
policy authorization and auditable ``geometry_changes.parquet`` logging.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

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
VERTICAL_TOL_M: float = 1e-9


class VerticalRelation(str, Enum):
    """3D vertical occupancy relationship between two building/part intervals."""

    DISJOINT = "disjoint"
    TOUCHING = "touching"
    OVERLAP = "overlap"
    UNKNOWN = "unknown"
    INVALID = "invalid"


@dataclass(frozen=True)
class VerticalEvidence:
    """Unified vertical occupancy evidence shared across deduplication and atomic-face arbitration."""

    bottom_m: float
    top_m: float | None
    bottom_origin: str = "ground"
    top_origin: str = "missing"
    reference_frame: str = "agl"  # "agl" or "local_z"
    is_elevated: bool = False
    is_explicit: bool = False
    is_valid: bool = True


class DeclaredIntervalStatus(str, Enum):
    """Canonical classification of raw declared [min_height, height] before height inference."""

    EXPLICIT_GROUNDED = "explicit_grounded"
    EXPLICIT_ELEVATED = "explicit_elevated"
    HEIGHT_MISSING = "height_missing"
    TOO_LOW_GROUNDED = "too_low_grounded"
    TOO_THIN_ELEVATED = "too_thin_elevated"
    INVALID_INTERVAL = "invalid_interval"
    INVALID_NUMERIC = "invalid_numeric"


# Terminal declared vertical statuses that MUST NOT be overwritten by cross-source height/levels enrichment.
NON_ENRICHABLE_VERTICAL_STATUSES: frozenset[str] = frozenset(
    {
        DeclaredIntervalStatus.TOO_LOW_GROUNDED.value,
        DeclaredIntervalStatus.TOO_THIN_ELEVATED.value,
        DeclaredIntervalStatus.INVALID_INTERVAL.value,
        DeclaredIntervalStatus.INVALID_NUMERIC.value,
    }
)


@dataclass(frozen=True)
class DeclaredIntervalDecision:
    """Single-source-of-truth classification of raw declared vertical interval."""

    status: DeclaredIntervalStatus
    accepted_top_m: float | None
    accepted_min_height_m: float
    raw_top_m: float | None
    raw_min_height_m: float
    top_origin: str
    bottom_origin: str
    reason: str = ""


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


def classify_vertical_relation(
    a: VerticalEvidence,
    b: VerticalEvidence,
    *,
    tol_m: float = 0.25,
) -> VerticalRelation:
    """Single source of truth for classifying 3D vertical occupancy overlap between two records.

    Distinguishes provable separation (DISJOINT), pure contact (TOUCHING), genuine vertical
    competition (OVERLAP), insufficient/cross-frame evidence (UNKNOWN), and invalid intervals (INVALID).
    Note: ``tol_m`` is ONLY for competition classification; solid interval merging uses mm-scale tolerances.
    """
    if (not a.is_valid) or (not b.is_valid):
        return VerticalRelation.INVALID
    if not math.isfinite(a.bottom_m) or not math.isfinite(b.bottom_m):
        return VerticalRelation.INVALID
    if a.top_m is not None and (not math.isfinite(a.top_m) or a.top_m <= a.bottom_m):
        return VerticalRelation.INVALID
    if b.top_m is not None and (not math.isfinite(b.top_m) or b.top_m <= b.bottom_m):
        return VerticalRelation.INVALID
    if a.reference_frame != b.reference_frame:
        return VerticalRelation.UNKNOWN

    # One-sided provable disjointness even when the other record's top_m is unknown
    if a.top_m is not None and (a.top_m - b.bottom_m) < -tol_m:
        return VerticalRelation.DISJOINT
    if b.top_m is not None and (b.top_m - a.bottom_m) < -tol_m:
        return VerticalRelation.DISJOINT

    if a.top_m is not None and b.top_m is not None:
        overlap = min(a.top_m, b.top_m) - max(a.bottom_m, b.bottom_m)
        if overlap < -tol_m:
            return VerticalRelation.DISJOINT
        if abs(overlap) <= tol_m:
            return VerticalRelation.TOUCHING
        return VerticalRelation.OVERLAP

    # At least one top is unknown; check touching if one top sits at the other's bottom
    if a.top_m is not None and abs(a.top_m - b.bottom_m) <= tol_m:
        return VerticalRelation.TOUCHING
    if b.top_m is not None and abs(b.top_m - a.bottom_m) <= tol_m:
        return VerticalRelation.TOUCHING

    # Ground-based records (both starting at 0 in AGL) with unknown top still compete at ground level
    if a.reference_frame == "agl" and (not a.is_elevated) and (not b.is_elevated):
        return VerticalRelation.OVERLAP

    return VerticalRelation.UNKNOWN


def vertical_intervals_overlap(
    a_bot: float,
    a_top: float | None,
    b_bot: float,
    b_top: float | None,
    *,
    tol_m: float = 0.25,
) -> bool:
    """Boolean convenience wrapper over ``classify_vertical_relation`` (True only when competing)."""
    rel = classify_vertical_relation(
        VerticalEvidence(bottom_m=float(a_bot), top_m=None if a_top is None else float(a_top), is_elevated=float(a_bot) > 0.0),
        VerticalEvidence(bottom_m=float(b_bot), top_m=None if b_top is None else float(b_top), is_elevated=float(b_bot) > 0.0),
        tol_m=tol_m,
    )
    return rel == VerticalRelation.OVERLAP


def classify_declared_interval(
    *,
    raw_top_m: float | None,
    raw_bottom_m: float | None,
    top_origin: str = "missing",
    bottom_origin: str = "ground",
    min_ground_building_height_m: float = 3.0,
    min_elevated_min_height_m: float = DEFAULT_MIN_ELEVATED_MIN_HEIGHT_M,
    min_soffit_thickness_m: float = DEFAULT_MIN_SOFFIT_THICKNESS_M,
) -> DeclaredIntervalDecision:
    """Single source of truth decoupling ground min-height (3 m), explicit elevated top, and soffit thickness (0.5 m).

    Prevents low elevated slabs (e.g. [2.4, 2.9] or [2.6, 2.9]) from having their explicit top discarded
    and replaced by a tall neighbor donor during height fusion.
    """
    if raw_top_m is not None and (not math.isfinite(float(raw_top_m)) or float(raw_top_m) <= 0.0):
        raw_bot_safe = (
            float(raw_bottom_m)
            if (raw_bottom_m is not None and math.isfinite(float(raw_bottom_m)))
            else 0.0
        )
        return DeclaredIntervalDecision(
            status=DeclaredIntervalStatus.INVALID_NUMERIC,
            accepted_top_m=None,
            accepted_min_height_m=0.0,
            raw_top_m=float(raw_top_m),
            raw_min_height_m=raw_bot_safe,
            top_origin=top_origin,
            bottom_origin=bottom_origin,
            reason="non_positive_or_non_finite_top_height",
        )
    if raw_bottom_m is not None and (not math.isfinite(float(raw_bottom_m)) or float(raw_bottom_m) < 0.0):
        raw_bot_safe = float(raw_bottom_m) if math.isfinite(float(raw_bottom_m)) else 0.0
        return DeclaredIntervalDecision(
            status=DeclaredIntervalStatus.INVALID_NUMERIC,
            accepted_top_m=None,
            accepted_min_height_m=0.0,
            raw_top_m=float(raw_top_m) if raw_top_m is not None else None,
            raw_min_height_m=raw_bot_safe,
            top_origin=top_origin,
            bottom_origin=bottom_origin,
            reason="negative_or_non_finite_min_height",
        )

    top_v = float(raw_top_m) if raw_top_m is not None else None
    bot_v = float(raw_bottom_m) if (raw_bottom_m is not None and float(raw_bottom_m) > 0.0) else 0.0

    # Any declared positive bottom vs explicit top MUST first satisfy top > bottom
    if top_v is not None and bot_v > 0.0 and top_v <= bot_v + VERTICAL_TOL_M:
        return DeclaredIntervalDecision(
            status=DeclaredIntervalStatus.INVALID_INTERVAL,
            accepted_top_m=None,
            accepted_min_height_m=0.0,
            raw_top_m=top_v,
            raw_min_height_m=bot_v,
            top_origin=top_origin,
            bottom_origin=bottom_origin,
            reason=f"top_le_bottom(top={top_v:.3f},bottom={bot_v:.3f})",
        )

    # Explicit elevated candidate (bottom >= min_elevated_min_height_m)
    if bot_v >= float(min_elevated_min_height_m) - VERTICAL_TOL_M:
        if top_v is None:
            return DeclaredIntervalDecision(
                status=DeclaredIntervalStatus.HEIGHT_MISSING,
                accepted_top_m=None,
                accepted_min_height_m=bot_v,
                raw_top_m=None,
                raw_min_height_m=bot_v,
                top_origin=top_origin,
                bottom_origin=bottom_origin,
                reason="elevated_missing_top_height",
            )
        thick = top_v - bot_v
        if thick < float(min_soffit_thickness_m) - VERTICAL_TOL_M:
            return DeclaredIntervalDecision(
                status=DeclaredIntervalStatus.TOO_THIN_ELEVATED,
                accepted_top_m=top_v,
                accepted_min_height_m=0.0,
                raw_top_m=top_v,
                raw_min_height_m=bot_v,
                top_origin=top_origin,
                bottom_origin=bottom_origin,
                reason=f"thin_elevated_soffit(top={top_v:.3f},bottom={bot_v:.3f},thick={thick:.3f})",
            )
        return DeclaredIntervalDecision(
            status=DeclaredIntervalStatus.EXPLICIT_ELEVATED,
            accepted_top_m=top_v,
            accepted_min_height_m=bot_v,
            raw_top_m=top_v,
            raw_min_height_m=bot_v,
            top_origin=top_origin,
            bottom_origin=bottom_origin,
            reason="valid_explicit_elevated_interval",
        )

    # Ground-based candidate (bottom == 0 or 0 < bottom < min_elevated_min_height_m)
    if top_v is None:
        return DeclaredIntervalDecision(
            status=DeclaredIntervalStatus.HEIGHT_MISSING,
            accepted_top_m=None,
            accepted_min_height_m=0.0,
            raw_top_m=None,
            raw_min_height_m=bot_v,
            top_origin=top_origin,
            bottom_origin=bottom_origin,
            reason="missing_top_height",
        )
    if top_v < float(min_ground_building_height_m) - VERTICAL_TOL_M:
        return DeclaredIntervalDecision(
            status=DeclaredIntervalStatus.TOO_LOW_GROUNDED,
            accepted_top_m=None,
            accepted_min_height_m=0.0,
            raw_top_m=top_v,
            raw_min_height_m=bot_v,
            top_origin=top_origin,
            bottom_origin=bottom_origin,
            reason=f"grounded_height_below_min({top_v:.3f}<{min_ground_building_height_m:.3f})",
        )
    return DeclaredIntervalDecision(
        status=DeclaredIntervalStatus.EXPLICIT_GROUNDED,
        accepted_top_m=top_v,
        accepted_min_height_m=0.0,
        raw_top_m=top_v,
        raw_min_height_m=bot_v,
        top_origin=top_origin,
        bottom_origin=bottom_origin,
        reason="valid_explicit_grounded_interval",
    )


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
    mh_raw = float(raw_min_height_m)
    if not math.isfinite(mh_raw) or mh_raw <= 0.0:
        return 0.0
    if mh_raw < float(min_elevated_min_height_m) - VERTICAL_TOL_M:
        return 0.0
    if estimated_height_m is not None:
        est_f = float(estimated_height_m)
        if not math.isfinite(est_f) or (est_f - mh_raw) < float(min_soffit_thickness_m) - VERTICAL_TOL_M:
            return 0.0
    return mh_raw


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
    raw_min_in = float(raw_min_height_m)
    if (
        (not math.isfinite(h_m))
        or h_m <= 0.0
        or (not math.isfinite(min_h))
        or min_h < 0.0
        or (not math.isfinite(raw_min_in))
        or raw_min_in < 0.0
    ):
        return VerticalIntervalDecision(
            ok=False,
            error=f"invalid_numeric_vertical_interval(h={h_m},min_h={min_h},raw_min_h={raw_min_in})",
        )
    raw_min_h = raw_min_in if raw_min_in > 0.0 else min_h
    decl_mh = max(raw_min_h, min_h)

    min_elev = float(policy.min_elevated_min_height_m)
    min_thick = float(policy.min_soffit_thickness_m)
    min_clr = float(policy.min_soffit_terrain_clearance_m)

    # Reject inverted or zero-thickness declared intervals (top <= bottom) under ALL profiles
    if decl_mh > 0.0 and h_m <= decl_mh + VERTICAL_TOL_M:
        return VerticalIntervalDecision(
            ok=False,
            error=f"invalid_vertical_interval_top_le_bottom(h={h_m:.3f},min_h={decl_mh:.3f})",
        )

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

    if (
        decl_mh >= min_elev - VERTICAL_TOL_M
        and (h_m - decl_mh) < min_thick - VERTICAL_TOL_M
        and not policy.allow_thin_soffit_grounding
    ):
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
