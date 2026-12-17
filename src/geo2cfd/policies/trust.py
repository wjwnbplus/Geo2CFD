"""Source-trust arbitration policy evaluated AFTER planar partitioning.

Keeps all source-name and trust-rank knowledge strictly inside ``geo2cfd.policies``,
completely decoupled from ``geo2cfd.geometry`` primitives, while preserving the exact
post-planar-partition arbitration stage needed for ghost-skirt suppression and conflict resolution.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from shapely.geometry import Polygon

from geo2cfd.policies.repair import GeometryRepairPolicy, vertical_intervals_overlap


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

    def evaluate_atomic_face(
        self,
        face_poly: Polygon,
        covering_indices: list[int],
        members: list[dict[str, Any]],
        *,
        group_has_high_trust: bool,
        group_member_count: int,
        repair_policy: GeometryRepairPolicy,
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
        # Rank-ordered vertical-interval-aware arbitration: higher-trust sources suppress lower-trust
        # sources ONLY when their vertical occupancy intervals actually overlap (so a lower-trust
        # elevated skybridge [20, 30] above a higher-trust podium [0, 10] is preserved).
        def _member_z_bounds(idx: int) -> tuple[float, float]:
            mm = members[idx]
            z0 = float(mm.get("min_height_m") or 0.0)
            z1 = float(mm.get("height_m") or 0.0)
            return (z0 if z0 > 0.0 else 0.0, z1)

        selected: list[int] = [k for k, rk in zip(covering_indices, ranks) if rk == max_rank]
        losers_list: list[int] = []
        lower_candidates = sorted(
            [(rk, k) for k, rk in zip(covering_indices, ranks) if rk < max_rank],
            key=lambda x: (-x[0], x[1]),
        )
        for _rk, k in lower_candidates:
            kb, kt = _member_z_bounds(k)
            conflicts = any(
                vertical_intervals_overlap(kb, kt, *_member_z_bounds(w))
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

        # Morphological ghost-skirt suppression on residual low-trust slivers alongside high-trust sources
        if (
            repair_policy.allow_ghost_skirt_suppression
            and max_rank <= self.low_trust_max_rank
            and group_member_count > 1
            and group_has_high_trust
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
