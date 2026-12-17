"""Source-trust arbitration policy evaluated AFTER planar partitioning.

Keeps all source-name and trust-rank knowledge strictly inside ``geo2cfd.policies``,
completely decoupled from ``geo2cfd.geometry`` primitives, while preserving the exact
post-planar-partition arbitration stage needed for ghost-skirt suppression and conflict resolution.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from shapely.geometry import Polygon

from geo2cfd.policies.repair import (
    DEFAULT_MIN_ELEVATED_MIN_HEIGHT_M,
    VERTICAL_TOL_M,
    GeometryRepairPolicy,
    VerticalEvidence,
    VerticalRelation,
    classify_vertical_relation,
)


DEFAULT_TRUST_RANKS: dict[str, int] = {
    "osm_part": 3,
    "osm": 3,
    "osm_cache": 3,
    "OSM_part": 3,
    "OSM_cache": 3,
    "municipal": 3,
    "overture_osm": 2,
    "Overture_OSM": 2,
    "overture_ml": 1,
    "Overture_ML": 1,
    "overture": 1,
    "gba_gapfill": 0,
    "GBA_gapfill": 0,
    "fallback": 0,
}


def record_osm_keys(rec: Any) -> frozenset[str]:
    """Return the full order-independent set of canonical OSM identity keys on a record."""
    keys: set[str] = set()
    primary = getattr(rec, "osm_key", None)
    if primary:
        keys.add(str(primary))
    for k in getattr(rec, "osm_candidate_keys", ()) or ():
        if k:
            keys.add(str(k))
    return frozenset(keys)


@dataclass(frozen=True)
class SuppressionDecision:
    """Auditable outcome of evaluating whether a negative tombstone suppresses a candidate record."""

    suppress: bool
    decision: str  # "SUPPRESS" | "KEEP" | "REVIEW"
    reason: str
    identity_match: bool = False
    above_ground_evidence: str = "none"


@dataclass(frozen=True)
class FaceArbitrationDecision:
    """Result of evaluating source trust & ghost-skirt policy on one planar atomic face."""

    keep: bool
    winner_indices: tuple[int, ...]
    loser_indices: tuple[int, ...]
    max_rank: int
    suppressed_reason: str | None = None
    contest_record: dict[str, Any] | None = None


@dataclass(frozen=True)
class SourceTrustPolicy:
    """Configurable source trust ranking and post-planar-partition face arbitration."""

    trust_ranks: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_TRUST_RANKS))
    high_trust_min_rank: int = 2
    low_trust_max_rank: int = 1

    def rank_of(self, source_name: str) -> int:
        if source_name in self.trust_ranks:
            return int(self.trust_ranks[source_name])
        lower = source_name.lower()
        for k, v in self.trust_ranks.items():
            if k.lower() == lower:
                return int(v)
        return 0

    def group_has_high_trust(self, sources: list[str]) -> bool:
        return any(self.rank_of(s) >= self.high_trust_min_rank for s in sources)

    def tombstone_decision(
        self,
        tombstone: Any,
        candidate: Any,
        *,
        iou: float,
        tombstone_iou_threshold: float = 0.50,
    ) -> SuppressionDecision:
        """Identity-first, source-directional tombstone anti-resurrection rule.

        Preserves anti-resurrection against duplicate-ID Overture records and unattributed ML
        footprints while preventing an underground parking garage (`location=underground`) from
        deleting a distinct-ID above-ground building sitting above it.
        """
        t_rank = self.rank_of(str(getattr(tombstone, "source", "")))
        c_rank = self.rank_of(str(getattr(candidate, "source", "")))
        t_keys = record_osm_keys(tombstone)
        c_keys = record_osm_keys(candidate)
        id_match = bool(t_keys & c_keys)

        c_src = str(getattr(candidate, "source", "")).strip().lower()
        c_h = getattr(candidate, "h_exact_m", None)
        c_lv = getattr(candidate, "levels", None)
        c_mh = float(getattr(candidate, "min_height_m", 0.0) or 0.0)
        c_plaus = bool(getattr(candidate, "plausibility_flagged", False))
        is_direct_osm = c_src in ("osm", "osm_part", "osm_cache", "municipal")
        is_ov_osm = c_src == "overture_osm"

        above_evid = "none"
        if not c_plaus:
            if c_mh >= DEFAULT_MIN_ELEVATED_MIN_HEIGHT_M - VERTICAL_TOL_M and c_h is not None and c_h > c_mh:
                above_evid = "explicit_elevated_interval"
            elif c_h is not None and c_h > 0.0:
                above_evid = "explicit_height"
            elif c_lv is not None and c_lv >= 1.0:
                above_evid = "explicit_levels"

        # 1. Exact OSM identity match: same object marked underground/demolished
        if id_match:
            t_ver = getattr(tombstone, "version", None)
            c_ver = getattr(candidate, "version", None)
            if (
                is_direct_osm
                and t_ver is not None
                and c_ver is not None
                and int(c_ver) > int(t_ver)
                and above_evid != "none"
            ):
                return SuppressionDecision(
                    suppress=False,
                    decision="KEEP",
                    reason="newer_above_ground_osm_version_supersedes_tombstone",
                    identity_match=True,
                    above_ground_evidence=above_evid,
                )
            if t_rank >= c_rank:
                return SuppressionDecision(
                    suppress=True,
                    decision="SUPPRESS",
                    reason="tombstone_osm_key_match",
                    identity_match=True,
                    above_ground_evidence=above_evid,
                )
            return SuppressionDecision(
                suppress=False,
                decision="KEEP",
                reason="lower_trust_tombstone_cannot_suppress_higher_trust_same_key",
                identity_match=True,
                above_ground_evidence=above_evid,
            )

        # 2. Spatial IoU match (distinct identity or unattributed ML)
        if iou < tombstone_iou_threshold:
            return SuppressionDecision(
                suppress=False,
                decision="KEEP",
                reason="below_tombstone_iou_threshold",
                identity_match=False,
                above_ground_evidence=above_evid,
            )

        # Low-trust tombstone never suppresses a higher-trust independent above-ground record
        if t_rank < c_rank:
            return SuppressionDecision(
                suppress=False,
                decision="KEEP",
                reason="lower_trust_tombstone_cannot_suppress_higher_trust_candidate",
                identity_match=False,
                above_ground_evidence=above_evid,
            )

        # Distinct-identity direct OSM above-ground building/part is NEVER deleted by another
        # OSM underground feature merely sharing 2D footprint (e.g. underground garage under a building)
        if is_direct_osm:
            return SuppressionDecision(
                suppress=False,
                decision="KEEP",
                reason="distinct_osm_identity_coexists_above_underground_feature",
                identity_match=False,
                above_ground_evidence=above_evid,
            )

        # Distinct-identity Overture-OSM with credible above-ground evidence also coexists
        if is_ov_osm and c_keys and t_keys and not (c_keys & t_keys) and above_evid != "none":
            return SuppressionDecision(
                suppress=False,
                decision="KEEP",
                reason="distinct_overture_osm_identity_with_above_ground_evidence",
                identity_match=False,
                above_ground_evidence=above_evid,
            )

        # Credible elevated skybridge/overpass from high-trust source coexists over underground feature
        if c_rank >= self.high_trust_min_rank and above_evid == "explicit_elevated_interval":
            return SuppressionDecision(
                suppress=False,
                decision="KEEP",
                reason="high_trust_elevated_interval_above_underground_feature",
                identity_match=False,
                above_ground_evidence=above_evid,
            )

        # Unattributed ML or lower-trust secondary record overlapping a high-trust underground tombstone
        # (anti-resurrection of underground malls / subway stations)
        return SuppressionDecision(
            suppress=True,
            decision="SUPPRESS",
            reason=f"tombstone_spatial_iou_ge_{tombstone_iou_threshold:.2f}",
            identity_match=False,
            above_ground_evidence=above_evid,
        )

    def evaluate_atomic_face(
        self,
        face_poly: Polygon,
        covering_indices: list[int],
        members: list[dict[str, Any]],
        *,
        group_has_high_trust: bool,
        group_member_count: int,
        repair_policy: GeometryRepairPolicy,
        resolved_intervals: Sequence[tuple[float, float, bool, float, float]] | None = None,
        competing_low_trust_indices: set[int] | None = None,
    ) -> FaceArbitrationDecision:
        """Evaluate trust-ordered occupancy winners and ghost-skirt suppression for one atomic face."""
        if not covering_indices:
            return FaceArbitrationDecision(
                keep=False,
                winner_indices=(),
                loser_indices=(),
                max_rank=-1,
                suppressed_reason="uncovered",
            )

        ranks = [self.rank_of(str(members[k].get("source", "fallback"))) for k in covering_indices]
        max_rank = max(ranks)

        # Rank-ordered vertical-interval-aware arbitration using resolved local_z intervals when provided
        # (comparing above-ground occupancy [t_max_or_ref, z_top] for grounded members so pure foundation
        # burial overlap never falsely suppresses an independent elevated structure).
        def _member_vertical_evidence(idx: int) -> VerticalEvidence:
            if resolved_intervals is not None and idx < len(resolved_intervals):
                zb, zt, is_elev, t_min_m, t_max_m = resolved_intervals[idx]
                eff_bot = float(zb) if is_elev else float(t_min_m)
                return VerticalEvidence(
                    bottom_m=eff_bot,
                    top_m=float(zt),
                    reference_frame="local_z",
                    is_elevated=bool(is_elev),
                    is_explicit=True,
                    is_valid=float(zt) > eff_bot,
                )
            mm = members[idx]
            z0 = float(mm.get("min_height_m") or 0.0)
            z1 = float(mm.get("height_m") or 0.0)
            return VerticalEvidence(
                bottom_m=z0 if z0 > 0.0 else 0.0,
                top_m=z1,
                reference_frame="agl",
                is_elevated=z0 > 0.0,
                is_explicit=True,
                is_valid=z1 > (z0 if z0 > 0.0 else 0.0),
            )

        selected: list[int] = [k for k, rk in zip(covering_indices, ranks) if rk == max_rank]
        losers_list: list[int] = []
        lower_candidates = sorted(
            [(rk, k) for k, rk in zip(covering_indices, ranks) if rk < max_rank],
            key=lambda x: (-x[0], x[1]),
        )
        for _rk, k in lower_candidates:
            ke = _member_vertical_evidence(k)
            conflicts = any(
                classify_vertical_relation(ke, _member_vertical_evidence(w)) == VerticalRelation.OVERLAP
                for w in selected
            )
            if conflicts:
                losers_list.append(k)
            else:
                selected.append(k)
        winners = tuple(selected)
        losers = tuple(losers_list)

        contest: dict[str, Any] | None = None
        if losers and max_rank >= self.high_trust_min_rank:
            contest = {
                "area_m2": float(face_poly.area),
                "winner_sources": sorted({str(members[k].get("source", "")) for k in winners}),
                "winner_ids": sorted({str(members[k].get("src_id", "")) for k in winners})[:3],
                "loser_sources": sorted({str(members[k].get("source", "")) for k in losers}),
                "loser_ids": sorted({str(members[k].get("src_id", "")) for k in losers})[:3],
                "loser_max_h": max(float(members[k].get("height_m", 0.0)) for k in losers),
                "winner_max_h": max(float(members[k].get("height_m", 0.0)) for k in winners),
            }

        # Morphological ghost-skirt suppression on residual low-trust slivers alongside high-trust sources:
        # when ``competing_low_trust_indices`` is supplied, only suppress low-trust members that actually
        # contested a higher-trust member on another face of this group (protects independent small buildings).
        has_real_competition = (
            True
            if competing_low_trust_indices is None
            else any(k in competing_low_trust_indices for k in winners)
        )
        if (
            repair_policy.allow_ghost_skirt_suppression
            and max_rank <= self.low_trust_max_rank
            and group_member_count > 1
            and group_has_high_trust
            and has_real_competition
        ):
            area = float(face_poly.area)
            perim = float(face_poly.length)
            if area < repair_policy.ghost_skirt_min_area_m2:
                return FaceArbitrationDecision(
                    keep=False,
                    winner_indices=winners,
                    loser_indices=losers,
                    max_rank=max_rank,
                    suppressed_reason="ghost_skirt_small_area",
                    contest_record=contest,
                )
            if perim > 0.0 and (area / perim) < repair_policy.ghost_skirt_min_area_perim_ratio_m:
                return FaceArbitrationDecision(
                    keep=False,
                    winner_indices=winners,
                    loser_indices=losers,
                    max_rank=max_rank,
                    suppressed_reason="ghost_skirt_thin_ratio",
                    contest_record=contest,
                )
            r = float(repair_policy.ghost_skirt_opening_radius_m)
            eroded = face_poly.buffer(-r, join_style=2)
            if eroded.is_empty:
                return FaceArbitrationDecision(
                    keep=False,
                    winner_indices=winners,
                    loser_indices=losers,
                    max_rank=max_rank,
                    suppressed_reason="ghost_skirt_morphological_eroded_empty",
                    contest_record=contest,
                )
            opened = eroded.buffer(r, join_style=2)
            if opened.area / max(area, 1e-6) < repair_policy.ghost_skirt_min_retained_frac:
                return FaceArbitrationDecision(
                    keep=False,
                    winner_indices=winners,
                    loser_indices=losers,
                    max_rank=max_rank,
                    suppressed_reason="ghost_skirt_morphological_opening_ratio",
                    contest_record=contest,
                )

        return FaceArbitrationDecision(
            keep=True,
            winner_indices=winners,
            loser_indices=losers,
            max_rank=max_rank,
            suppressed_reason=None,
            contest_record=contest,
        )
