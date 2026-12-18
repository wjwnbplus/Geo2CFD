"""Trust-ordered multi-source deduplication and identity-first underground tombstone filter.

Design invariants:
- Identity-first, source-directional tombstone anti-resurrection (`SourceTrustPolicy.tombstone_decision`):
  suppresses duplicate-ID Overture records and unattributed ML footprints while allowing distinct-ID
  above-ground buildings to coexist above underground parking garages;
- Unified 3D vertical-relation classification (`policies.repair.classify_vertical_relation`) shared
  across pairwise building, 1:N/N:1 aggregate, part-part, and part-outline suppression;
- Multi-component `osm_key` preservation (no dict overwrite of sibling components);
- Order-independent, non-mutating attribute enrichment (frozen inputs, deterministic donor ranking,
  immutable copy via `dataclasses.replace`);
- Explicitly separates representative geometry source from height source and preserves full donor lineage.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
import math
from typing import Any, Sequence

import numpy as np
import shapely
from shapely import area as shp_area
from shapely.ops import unary_union
from shapely.strtree import STRtree

from geo2cfd.ingest.schema import NormalizedBuildingRecord
from geo2cfd.ingest.units import FloorHeightModel
from geo2cfd.policies.repair import (
    DEFAULT_MIN_ELEVATED_MIN_HEIGHT_M,
    NON_ENRICHABLE_VERTICAL_STATUSES,
    VERTICAL_TOL_M,
    DeclaredIntervalStatus,
    VerticalEvidence,
    VerticalRelation,
    classify_vertical_relation,
)
from geo2cfd.policies.trust import SourceTrustPolicy, record_osm_keys


@dataclass
class DeduplicationResult:
    kept_buildings: list[NormalizedBuildingRecord] = field(default_factory=list)
    kept_parts: list[NormalizedBuildingRecord] = field(default_factory=list)
    suppressed_by_tombstone: list[dict[str, Any]] = field(default_factory=list)
    rejected_height_enrichments: list[dict[str, Any]] = field(default_factory=list)
    suppressed_outlines: list[dict[str, Any]] = field(default_factory=list)
    stats: dict[str, int] = field(default_factory=dict)


def _record_vertical_evidence(
    rec: NormalizedBuildingRecord,
    fhm: FloorHeightModel,
    *,
    resolved_interval: tuple[float, float] | None = None,
) -> VerticalEvidence:
    """Build unified AGL VerticalEvidence using the configured FloorHeightModel (no hardcoded 3.2m)."""
    if resolved_interval is not None:
        rb, rt = float(resolved_interval[0]), float(resolved_interval[1])
        is_ok = math.isfinite(rb) and math.isfinite(rt) and rb >= 0.0 and rt > rb
        return VerticalEvidence(
            bottom_m=max(0.0, rb) if math.isfinite(rb) else 0.0,
            top_m=rt if math.isfinite(rt) else None,
            bottom_origin=rec.bottom_origin if rb > 0.0 else "ground",
            top_origin="resolved_height",
            reference_frame="agl",
            is_elevated=rb >= DEFAULT_MIN_ELEVATED_MIN_HEIGHT_M - VERTICAL_TOL_M,
            is_explicit=True,
            is_valid=is_ok,
        )

    if rec.vertical_evidence_status in (
        DeclaredIntervalStatus.INVALID_INTERVAL.value,
        DeclaredIntervalStatus.INVALID_NUMERIC.value,
    ):
        return VerticalEvidence(bottom_m=0.0, top_m=None, is_valid=False)

    if (not math.isfinite(float(rec.min_height_m))) or (not math.isfinite(float(rec.raw_min_height_m))):
        return VerticalEvidence(bottom_m=0.0, top_m=None, is_valid=False)
    if float(rec.min_height_m) < 0.0 or float(rec.raw_min_height_m) < 0.0:
        return VerticalEvidence(bottom_m=0.0, top_m=None, is_valid=False)
    if rec.raw_top_height_m is not None and (
        (not math.isfinite(float(rec.raw_top_height_m))) or float(rec.raw_top_height_m) <= 0.0
    ):
        return VerticalEvidence(bottom_m=0.0, top_m=None, is_valid=False)

    z_bot = (
        float(rec.min_height_m)
        if rec.min_height_m > 0.0
        else (
            float(rec.raw_min_height_m)
            if rec.raw_min_height_m >= DEFAULT_MIN_ELEVATED_MIN_HEIGHT_M - VERTICAL_TOL_M
            else 0.0
        )
    )
    top_origin = "missing"
    z_top: float | None = None
    if rec.h_exact_m is not None:
        z_top = float(rec.h_exact_m)
        top_origin = "explicit_height"
    elif rec.raw_top_height_m is not None and rec.raw_top_height_m > 0.0:
        z_top = float(rec.raw_top_height_m)
        top_origin = "raw_explicit_height"
    elif rec.levels is not None and rec.levels >= 1.0:
        z_top = float(rec.levels) * fhm.floor_height_m(rec.func_cls)
        top_origin = "explicit_levels"

    is_valid = True
    if z_top is not None and ((not math.isfinite(z_top)) or z_top <= z_bot):
        is_valid = False
    return VerticalEvidence(
        bottom_m=z_bot,
        top_m=z_top,
        bottom_origin=rec.bottom_origin if z_bot > 0.0 else "ground",
        top_origin=top_origin,
        reference_frame="agl",
        is_elevated=z_bot > 0.0,
        is_explicit=(rec.h_exact_m is not None or rec.raw_top_height_m is not None),
        is_valid=is_valid,
    )


def _records_vertically_compete(
    a: NormalizedBuildingRecord,
    b: NormalizedBuildingRecord,
    fhm: FloorHeightModel,
    *,
    tol_m: float = 0.25,
    a_interval: tuple[float, float] | None = None,
    b_interval: tuple[float, float] | None = None,
) -> bool:
    """Return True only when two records have OVERLAP vertical competition (never deletes DISJOINT/TOUCHING)."""
    rel = classify_vertical_relation(
        _record_vertical_evidence(a, fhm, resolved_interval=a_interval),
        _record_vertical_evidence(b, fhm, resolved_interval=b_interval),
        tol_m=tol_m,
    )
    return rel == VerticalRelation.OVERLAP


def _all_osm_keys(rec: NormalizedBuildingRecord) -> frozenset[str]:
    return record_osm_keys(rec)


def _is_part_valid_for_outline_replacement(
    part: NormalizedBuildingRecord,
    *,
    allow_thin_soffit_grounding: bool = False,
) -> bool:
    """Return False if a part has known invalid/quarantined declared vertical evidence."""
    st = str(part.vertical_evidence_status or "")
    if st in (
        DeclaredIntervalStatus.INVALID_INTERVAL.value,
        DeclaredIntervalStatus.INVALID_NUMERIC.value,
        DeclaredIntervalStatus.TOO_LOW_GROUNDED.value,
    ):
        return False
    if st == DeclaredIntervalStatus.TOO_THIN_ELEVATED.value and not allow_thin_soffit_grounding:
        return False
    bot_v = float(part.min_height_m) if part.min_height_m != 0.0 else float(part.raw_min_height_m)
    if (not math.isfinite(bot_v)) or bot_v < 0.0:
        return False
    if part.raw_min_height_m < 0.0 or (not math.isfinite(float(part.raw_min_height_m))):
        return False
    top_v = part.h_exact_m if part.h_exact_m is not None else part.raw_top_height_m
    if top_v is not None:
        tf = float(top_v)
        if (not math.isfinite(tf)) or tf <= 0.0:
            return False
        if bot_v > 0.0 and tf <= bot_v + VERTICAL_TOL_M:
            return False
    return True


def suppress_outlines_covered_by_parts(
    buildings: Sequence[NormalizedBuildingRecord],
    parts: Sequence[NormalizedBuildingRecord],
    *,
    trust_policy: SourceTrustPolicy | None = None,
    floor_height_model: FloorHeightModel | None = None,
    part_outline_cover_threshold: float = 0.70,
    explicit_only: bool = False,
    allow_thin_soffit_grounding: bool = False,
    resolved_intervals_by_src_id: dict[str, tuple[float, float]] | None = None,
) -> tuple[list[NormalizedBuildingRecord], int, list[dict[str, Any]]]:
    """Suppress parent building outlines covered by surviving valid building parts.

    Enforces three single-source invariants:
    1. Only parts with valid declared vertical intervals (and surviving height fusion when
       invoked post-fusion) may supersede an outline.
    2. Explicit parent-child identity and spatial ``part_outline_cover`` both require
       ``trust_rank(part.source) >= trust_rank(building.source)``.
    3. Without explicit parent-child identity, only vertically-competing parts contribute
       to the coverage union (preserving ground buildings beneath elevated skybridges/parts).
    """
    if not buildings or not parts:
        return list(buildings), 0, []

    tp = trust_policy or SourceTrustPolicy()
    fhm = floor_height_model or FloorHeightModel()
    valid_parts = [
        p
        for p in parts
        if _is_part_valid_for_outline_replacement(p, allow_thin_soffit_grounding=allow_thin_soffit_grounding)
    ]
    if not valid_parts:
        return list(buildings), 0, []

    parts_by_parent: dict[str, list[NormalizedBuildingRecord]] = defaultdict(list)
    for p in valid_parts:
        if p.parent_id:
            parts_by_parent[p.parent_id].append(p)

    part_geoms = np.array([p.geom for p in valid_parts], dtype=object)
    part_tree = STRtree(part_geoms)
    iv_map = resolved_intervals_by_src_id or {}

    kept_bldgs: list[NormalizedBuildingRecord] = []
    suppressed_log: list[dict[str, Any]] = []
    n_suppressed = 0

    for b in buildings:
        b_rank = tp.rank_of(b.source)
        b_keys: set[str] = set(_all_osm_keys(b))
        for k in (b.src_id, b.source_object_id, b.tags.get("relation_parent_id")):
            if k:
                b_keys.add(str(k))
        matched_children = [
            p
            for pk in sorted(b_keys)
            for p in parts_by_parent.get(pk, ())
            if tp.rank_of(p.source) >= b_rank
        ]
        if matched_children:
            n_suppressed += 1
            suppressed_log.append(
                {
                    "outline_src_id": b.src_id,
                    "outline_source": b.source,
                    "reason": "explicit_parent_id_parts",
                    "coverage": round(b.geom.intersection(unary_union([p.geom for p in matched_children])).area / max(float(b.geom.area), 1e-9), 4),
                    "replacing_part_ids": sorted({p.src_id for p in matched_children})[:10],
                }
            )
            continue

        if explicit_only:
            kept_bldgs.append(b)
            continue
        hits = part_tree.query(b.geom, predicate="intersects")
        if len(hits) > 0:
            eligible_geoms = []
            eligible_ids: list[str] = []
            b_iv = iv_map.get(b.src_id)
            for h_i in hits:
                part_rec = valid_parts[int(h_i)]
                if tp.rank_of(part_rec.source) < b_rank:
                    continue
                if not _records_vertically_compete(
                    b, part_rec, fhm, a_interval=b_iv, b_interval=iv_map.get(part_rec.src_id)
                ):
                    continue
                eligible_geoms.append(part_geoms[int(h_i)])
                eligible_ids.append(part_rec.src_id)
            if eligible_geoms:
                u_p = eligible_geoms[0] if len(eligible_geoms) == 1 else unary_union(eligible_geoms)
                cov = float(b.geom.intersection(u_p).area) / max(float(b.geom.area), 1.0)
                if cov >= part_outline_cover_threshold:
                    n_suppressed += 1
                    suppressed_log.append(
                        {
                            "outline_src_id": b.src_id,
                            "outline_source": b.source,
                            "reason": "spatial_part_outline_cover",
                            "coverage": round(cov, 4),
                            "replacing_part_ids": sorted(set(eligible_ids))[:10],
                        }
                    )
                    continue
        kept_bldgs.append(b)

    return kept_bldgs, n_suppressed, suppressed_log


def _clone_record(rec: NormalizedBuildingRecord) -> NormalizedBuildingRecord:
    return replace(
        rec,
        source_lineage=[dict(x) for x in rec.source_lineage if isinstance(x, dict)],
        tags=dict(rec.tags),
    )


def deduplicate_sources_with_tombstones(
    primary_buildings: Sequence[NormalizedBuildingRecord],
    primary_parts: Sequence[NormalizedBuildingRecord],
    secondary_buildings: Sequence[NormalizedBuildingRecord],
    secondary_parts: Sequence[NormalizedBuildingRecord],
    tombstones: Sequence[NormalizedBuildingRecord],
    *,
    trust_policy: SourceTrustPolicy | None = None,
    floor_height_model: FloorHeightModel | None = None,
    tombstone_iou_threshold: float = 0.50,
    pairwise_iou_threshold: float = 0.55,
    agg_cover_candidate_threshold: float = 0.85,
    agg_cover_symmetric_threshold: float = 0.80,
    part_outline_cover_threshold: float = 0.70,
    suppress_outlines_by_parts: bool = True,
    allow_thin_soffit_grounding: bool = False,
) -> DeduplicationResult:
    """Suppress tombstones via identity-first directional policy, deduplicate 3D-competing records, and enrich immutably."""
    tp = trust_policy or SourceTrustPolicy()
    fhm = floor_height_model or FloorHeightModel()
    res = DeduplicationResult()

    # 1. Build tombstone index (all osm_keys -> list[tombstone_idx] + spatial STRtree)
    tomb_by_key: dict[str, list[int]] = defaultdict(list)
    for ti, t in enumerate(tombstones):
        for tk in _all_osm_keys(t):
            tomb_by_key[tk].append(ti)
    tomb_geoms = np.array([t.geom for t in tombstones], dtype=object) if tombstones else np.empty(0, dtype=object)
    tomb_areas = shp_area(tomb_geoms) if len(tomb_geoms) > 0 else np.empty(0, dtype=np.float64)
    tomb_tree = STRtree(tomb_geoms) if len(tomb_geoms) > 0 else None

    def _filter_tombstones(
        records: Sequence[NormalizedBuildingRecord],
    ) -> list[NormalizedBuildingRecord]:
        if not records or not tombstones:
            return [_clone_record(r) for r in records]

        survivors: list[NormalizedBuildingRecord] = []
        # Pre-index spatial intersections in bulk for speed
        rec_geoms = np.array([r.geom for r in records], dtype=object)
        rec_areas = shp_area(rec_geoms)
        spatial_hits_by_rec: dict[int, list[tuple[int, float]]] = defaultdict(list)
        if tomb_tree is not None:
            pairs = tomb_tree.query(rec_geoms, predicate="intersects")
            if pairs.shape[1] > 0:
                ri, ti = pairs[0], pairs[1]
                ia = shp_area(shapely.intersection(rec_geoms[ri], tomb_geoms[ti]))
                ious = ia / np.maximum(rec_areas[ri] + tomb_areas[ti] - ia, 1.0)
                for k in range(len(ri)):
                    spatial_hits_by_rec[int(ri[k])].append((int(ti[k]), float(ious[k])))

        for idx, r in enumerate(records):
            suppressed = False
            supp_entry: dict[str, Any] | None = None

            # Check identity matches first, then highest-IoU spatial hits
            cand_tomb_pairs: dict[int, float] = {}
            for rk in _all_osm_keys(r):
                for ti in tomb_by_key.get(rk, ()):
                    cand_tomb_pairs[ti] = 0.0
            for ti, iou_val in spatial_hits_by_rec.get(idx, ()):
                cand_tomb_pairs[ti] = max(cand_tomb_pairs.get(ti, 0.0), iou_val)

            # Evaluate in deterministic order: identity matches first, then descending IoU, then src_id
            ordered_cands = sorted(
                cand_tomb_pairs.items(),
                key=lambda kv: (
                    0 if bool(_all_osm_keys(r) & _all_osm_keys(tombstones[kv[0]])) else 1,
                    -kv[1],
                    tombstones[kv[0]].src_id,
                ),
            )
            for ti, iou_val in ordered_cands:
                tb = tombstones[ti]
                dec = tp.tombstone_decision(
                    tb,
                    r,
                    iou=iou_val,
                    tombstone_iou_threshold=tombstone_iou_threshold,
                )
                if dec.suppress:
                    suppressed = True
                    v_rel = classify_vertical_relation(
                        _record_vertical_evidence(tb, fhm),
                        _record_vertical_evidence(r, fhm),
                    )
                    supp_entry = {
                        "src_id": r.src_id,
                        "candidate_src_id": r.src_id,
                        "osm_key": r.osm_key,
                        "candidate_osm_key": r.osm_key,
                        "source": r.source,
                        "candidate_source": r.source,
                        "tombstone_src_id": tb.src_id,
                        "tombstone_osm_key": tb.osm_key,
                        "negative_kind": tb.negative_kind,
                        "identity_match": dec.identity_match,
                        "iou": round(float(iou_val), 4),
                        "above_ground_evidence": dec.above_ground_evidence,
                        "vertical_relation": v_rel.value,
                        "decision": dec.decision,
                        "reason": dec.reason,
                        "area_m2": round(float(r.geom.area), 2),
                    }
                    break

            if suppressed and supp_entry is not None:
                res.suppressed_by_tombstone.append(supp_entry)
            else:
                survivors.append(_clone_record(r))
        return survivors

    pri_b = _filter_tombstones(primary_buildings)
    pri_p = _filter_tombstones(primary_parts)
    sec_b = _filter_tombstones(secondary_buildings)
    sec_p = _filter_tombstones(secondary_parts)
    sec_b_count = Counter(r.source_object_id or r.src_id for r in secondary_buildings)
    sec_p_count = Counter(r.source_object_id or r.src_id for r in secondary_parts)

    # 2. Freeze primary evidence; collect enrichment donors without mutating records in-place during matching!
    n_id_dedup = 0
    n_iou_dedup = 0
    n_agg_dedup = 0
    n_sec_parts_dedup = 0

    sec_sup = np.zeros(len(sec_b), dtype=bool)
    # Map osm_key -> ALL primary building indices (preserving multi-component polygons!)
    pri_by_key: dict[str, list[int]] = defaultdict(list)
    for i, b in enumerate(pri_b):
        for bk in _all_osm_keys(b):
            pri_by_key[bk].append(i)

    # donor_matches[p_idx] = list of (identity_match: bool, iou: float, sec_record)
    donor_matches: dict[int, list[tuple[bool, float, NormalizedBuildingRecord]]] = defaultdict(list)

    # 2a. Identity-based dedup (component-aware: match spatially overlapping component with same osm_key)
    for s_idx, sb in enumerate(sec_b):
        s_keys = _all_osm_keys(sb)
        if not s_keys:
            continue
        cand_p_idxs: list[int] = []
        seen_p: set[int] = set()
        for sk in sorted(s_keys):
            for pi in pri_by_key.get(sk, ()):
                if pi not in seen_p:
                    seen_p.add(pi)
                    cand_p_idxs.append(pi)
        if not cand_p_idxs:
            continue

        best_pi: int | None = None
        best_iou = -1.0
        for pi in cand_p_idxs:
            pb = pri_b[pi]
            if tp.rank_of(pb.source) < tp.rank_of(sb.source):
                continue
            if not _records_vertically_compete(pb, sb, fhm):
                continue
            ia = float(pb.geom.intersection(sb.geom).area)
            iou_v = ia / max(float(pb.geom.area) + float(sb.geom.area) - ia, 1.0)
            single = len(cand_p_idxs) == 1 and sec_b_count[sb.source_object_id or sb.src_id] == 1
            if single or iou_v > 0.0:
                if iou_v > best_iou:
                    best_iou = iou_v
                    best_pi = pi
        if best_pi is not None:
            sec_sup[s_idx] = True
            n_id_dedup += 1
            donor_matches[best_pi].append((True, max(0.0, best_iou), sb))

    # 2b. Pairwise spatial IoU dedup (requires vertical competition)
    if pri_b and sec_b:
        p_geoms = np.array([r.geom for r in pri_b], dtype=object)
        p_areas = shp_area(p_geoms)
        s_geoms = np.array([r.geom for r in sec_b], dtype=object)
        s_areas = shp_area(s_geoms)
        s_tree = STRtree(s_geoms)
        pairs = s_tree.query(p_geoms, predicate="intersects")
        if pairs.shape[1] > 0:
            pi_arr, si_arr = pairs[0], pairs[1]
            ia = shp_area(shapely.intersection(p_geoms[pi_arr], s_geoms[si_arr]))
            iou = ia / np.maximum(p_areas[pi_arr] + s_areas[si_arr] - ia, 1.0)
            # Sort candidate pairs deterministically by (-iou, pri.src_id, sec.src_id)
            hit_ks = [int(k) for k in np.nonzero(iou >= pairwise_iou_threshold)[0]]
            hit_ks.sort(key=lambda k: (-float(iou[k]), pri_b[int(pi_arr[k])].src_id, sec_b[int(si_arr[k])].src_id))
            for k in hit_ks:
                p_idx, s_idx = int(pi_arr[k]), int(si_arr[k])
                if sec_sup[s_idx]:
                    continue
                if not _records_vertically_compete(pri_b[p_idx], sec_b[s_idx], fhm):
                    continue
                if tp.rank_of(pri_b[p_idx].source) >= tp.rank_of(sec_b[s_idx].source):
                    sec_sup[s_idx] = True
                    n_iou_dedup += 1
                    donor_matches[p_idx].append((False, float(iou[k]), sec_b[s_idx]))

    # Apply deterministic order-independent enrichment to cloned primary records
    def _append_donor_lineage(pb: NormalizedBuildingRecord, sb: NormalizedBuildingRecord, role: str, origin: str) -> None:
        if any(
            isinstance(e, dict) and e.get("role") == role and e.get("src_id") == sb.src_id
            for e in pb.source_lineage
        ):
            return
        entry: dict[str, Any] = {
            "role": role,
            "dataset": origin,
            "source": sb.source,
            "src_id": sb.src_id,
        }
        if sb.osm_key:
            entry["osm_key"] = sb.osm_key
        if sb.source_lineage:
            entry["upstream_lineage"] = [dict(x) for x in sb.source_lineage if isinstance(x, dict)]
        pb.source_lineage.append(entry)

    enriched_pri_b: list[NormalizedBuildingRecord] = []
    for p_idx, orig_pb in enumerate(pri_b):
        pb = _clone_record(orig_pb)
        donors = donor_matches.get(p_idx, [])
        if donors:
            # Deterministic donor priority: identity_match -> source trust -> non-flagged height -> IoU -> src_id
            donors_sorted = sorted(
                donors,
                key=lambda item: (
                    0 if item[0] else 1,
                    -tp.rank_of(item[2].source),
                    0 if (item[2].h_exact_m is not None and not item[2].plausibility_flagged) else 1,
                    -item[1],
                    item[2].src_id,
                ),
            )
            pb_has_terminal_vertical_evidence = (
                pb.vertical_evidence_status in NON_ENRICHABLE_VERTICAL_STATUSES
                or (pb.h_exact_m is None and pb.raw_top_height_m is not None)
                or (not math.isfinite(float(pb.raw_min_height_m)))
                or float(pb.raw_min_height_m) < 0.0
            )
            for _id_m, _iou_v, sb in donors_sorted:
                attr_donated = False
                if pb.h_exact_m is None and sb.h_exact_m is not None:
                    sb_origin = sb.height_origin_source or sb.source
                    if pb_has_terminal_vertical_evidence:
                        res.rejected_height_enrichments.append(
                            {
                                "primary_src_id": pb.src_id,
                                "secondary_src_id": sb.src_id,
                                "secondary_source": sb_origin,
                                "rejected_height_m": float(sb.h_exact_m),
                                "reason": f"primary_vertical_evidence_immutable:{pb.vertical_evidence_status}",
                            }
                        )
                    elif sb.plausibility_flagged:
                        res.rejected_height_enrichments.append(
                            {
                                "primary_src_id": pb.src_id,
                                "secondary_src_id": sb.src_id,
                                "secondary_source": sb_origin,
                                "rejected_height_m": float(sb.h_exact_m),
                                "reason": sb.plausibility_reason or "secondary_height_plausibility_flagged",
                            }
                        )
                    else:
                        # Keep primary raw_top_height_m immutable; store donated height in h_exact_m + height_origin_source
                        pb.h_exact_m = sb.h_exact_m
                        pb.h_raw = sb.h_raw
                        pb.h_unit = sb.h_unit
                        pb.h_parse_status = sb.h_parse_status
                        pb.height_origin_source = sb_origin
                        pb.plausibility_flagged = sb.plausibility_flagged
                        pb.plausibility_reason = sb.plausibility_reason
                        pb.tags["height_enriched_from"] = sb.src_id
                        pb.tags["height_enriched_source"] = sb_origin
                        _append_donor_lineage(pb, sb, "height_donor", sb_origin)
                        attr_donated = True
                if pb.levels is None and sb.levels is not None:
                    if pb_has_terminal_vertical_evidence:
                        lv_origin = sb.levels_origin_source or sb.source
                        res.rejected_height_enrichments.append(
                            {
                                "primary_src_id": pb.src_id,
                                "secondary_src_id": sb.src_id,
                                "secondary_source": lv_origin,
                                "rejected_levels": float(sb.levels),
                                "reason": f"primary_vertical_evidence_immutable:{pb.vertical_evidence_status}",
                            }
                        )
                    else:
                        lv_origin = sb.levels_origin_source or sb.source
                        pb.levels = sb.levels
                        pb.levels_origin_source = lv_origin
                        pb.tags["levels_enriched_from"] = sb.src_id
                        pb.tags["levels_enriched_source"] = lv_origin
                        if not attr_donated:
                            _append_donor_lineage(pb, sb, "levels_donor", lv_origin)
                            attr_donated = True
                if pb.func_cls == "unknown" and sb.func_cls != "unknown":
                    pb.func_cls = sb.func_cls
                    if not attr_donated:
                        _append_donor_lineage(pb, sb, "attribute_donor", sb.source)
                        attr_donated = True
                if not pb.name and sb.name:
                    pb.name = sb.name
                    if not attr_donated:
                        _append_donor_lineage(pb, sb, "attribute_donor", sb.source)
        enriched_pri_b.append(pb)
    pri_b = enriched_pri_b

    # 3. 1:N / N:1 aggregate coverage deduplication (vertically-competing high-trust union only!)
    high_trust_recs = (
        list(pri_b)
        + list(pri_p)
        + [b for i, b in enumerate(sec_b) if (not sec_sup[i]) and tp.rank_of(b.source) >= tp.high_trust_min_rank]
    )
    high_trust_geoms = [r.geom for r in high_trust_recs]
    rem_low_idx = [
        i
        for i, b in enumerate(sec_b)
        if (not sec_sup[i]) and tp.rank_of(b.source) <= tp.low_trust_max_rank
    ]
    if high_trust_geoms and rem_low_idx:
        ht_arr = np.array(high_trust_geoms, dtype=object)
        ht_tree = STRtree(ht_arr)
        low_geoms = np.array([sec_b[i].geom for i in rem_low_idx], dtype=object)
        mpairs = ht_tree.query(low_geoms, predicate="intersects")
        if mpairs.shape[1] > 0:
            low_to_ht: dict[int, list[int]] = defaultdict(list)
            for k in range(mpairs.shape[1]):
                low_to_ht[int(mpairs[0, k])].append(int(mpairs[1, k]))
            for loc_i, h_idxs in low_to_ht.items():
                s_idx = rem_low_idx[loc_i]
                sb_rec = sec_b[s_idx]
                vert_h_idxs = [j for j in h_idxs if _records_vertically_compete(sb_rec, high_trust_recs[j], fhm)]
                if not vert_h_idxs:
                    continue
                c_geom = sb_rec.geom
                c_area = float(c_geom.area)
                u_geom = ht_arr[vert_h_idxs[0]] if len(vert_h_idxs) == 1 else unary_union([ht_arr[j] for j in vert_h_idxs])
                inter = float(c_geom.intersection(u_geom).area)
                c_cand = inter / max(c_area, 1.0)
                c_union = inter / max(float(u_geom.area), 1.0)
                if c_cand >= agg_cover_candidate_threshold or min(c_cand, c_union) >= agg_cover_symmetric_threshold:
                    sec_sup[s_idx] = True
                    n_agg_dedup += 1

    # 3b. Deduplicate secondary parts against primary parts (component- & vertical-competition-aware)
    pri_p_by_key: dict[str, list[int]] = defaultdict(list)
    for pi, p in enumerate(pri_p):
        for pk in _all_osm_keys(p):
            pri_p_by_key[pk].append(pi)

    kept_sec_p: list[NormalizedBuildingRecord] = []
    if sec_p:
        pri_p_geoms = np.array([p.geom for p in pri_p], dtype=object) if pri_p else np.empty(0, dtype=object)
        pri_p_areas = shp_area(pri_p_geoms) if len(pri_p_geoms) > 0 else np.empty(0, dtype=np.float64)
        pri_p_tree = STRtree(pri_p_geoms) if len(pri_p_geoms) > 0 else None
        for sp in sec_p:
            dup = False
            # Identity match: require vertical competition and (single component or spatial overlap)
            s_keys = _all_osm_keys(sp)
            id_cands = sorted({pi for sk in sorted(s_keys) for pi in pri_p_by_key.get(sk, ())})
            for pi in id_cands:
                pp = pri_p[pi]
                if tp.rank_of(pp.source) < tp.rank_of(sp.source):
                    continue
                if not _records_vertically_compete(pp, sp, fhm):
                    continue
                single = len(id_cands) == 1 and sec_p_count[sp.source_object_id or sp.src_id] == 1
                if single or float(pp.geom.intersection(sp.geom).area) > 0.0:
                    dup = True
                    break

            if not dup and pri_p_tree is not None:
                hits = pri_p_tree.query(sp.geom, predicate="intersects")
                sa = float(sp.geom.area)
                for h_i in hits:
                    hi = int(h_i)
                    if tp.rank_of(pri_p[hi].source) < tp.rank_of(sp.source):
                        continue
                    if not _records_vertically_compete(sp, pri_p[hi], fhm):
                        continue
                    ia = float(sp.geom.intersection(pri_p_geoms[hi]).area)
                    iou_v = ia / max(sa + float(pri_p_areas[hi]) - ia, 1.0)
                    if iou_v >= pairwise_iou_threshold:
                        dup = True
                        break
            if dup:
                n_sec_parts_dedup += 1
            else:
                kept_sec_p.append(sp)

    all_parts = list(pri_p) + kept_sec_p
    all_bldgs_raw = list(pri_b) + [b for i, b in enumerate(sec_b) if not sec_sup[i]]

    # 4. Suppress parent outlines covered by valid building parts (optional here; pipeline.py
    #    passes suppress_outlines_by_parts=False and executes this pass AFTER fuse_building_heights
    #    so quarantined parts never delete valid parent outlines).
    if suppress_outlines_by_parts:
        kept_bldgs, n_outlines_covered_by_parts, res.suppressed_outlines = suppress_outlines_covered_by_parts(
            all_bldgs_raw,
            all_parts,
            trust_policy=tp,
            floor_height_model=fhm,
            part_outline_cover_threshold=part_outline_cover_threshold,
            allow_thin_soffit_grounding=allow_thin_soffit_grounding,
        )
    else:
        kept_bldgs = all_bldgs_raw
        n_outlines_covered_by_parts = 0

    res.kept_buildings = kept_bldgs
    res.kept_parts = all_parts
    res.stats = {
        "tombstone_suppressed_count": len(res.suppressed_by_tombstone),
        "rejected_height_enrichment_anomalies": len(res.rejected_height_enrichments),
        "secondary_id_dedup": n_id_dedup,
        "secondary_iou_dedup": n_iou_dedup,
        "secondary_1n_n1_agg_dedup": n_agg_dedup,
        "secondary_parts_dedup": n_sec_parts_dedup,
        "outlines_superseded_by_parts": n_outlines_covered_by_parts,
        "final_buildings": len(kept_bldgs),
        "final_parts": len(all_parts),
    }
    return res
