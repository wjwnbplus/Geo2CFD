"""Trust-ordered multi-source deduplication and anti-resurrection underground tombstone filter.

Design invariants:
- Negative-identity tombstone suppression by exact ``osm_key`` AND spatial ``IoU >= 0.50``
  (prevents Overture or secondary sources from resurrecting underground stations/malls!);
- Trust-ordered pairwise dedup (exact ``osm_key`` + symmetric ``IoU >= 0.55``);
- 1:N / N:1 aggregate-coverage dedup (low-trust candidate covered >= 85% by high-trust union
  or symmetric min coverage >= 80% is superseded);
- Never lets a taller low-trust candidate overwrite a higher-trust measured height;
- Explicitly separates representative geometry source from height source.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import shapely
from shapely import area as shp_area
from shapely.ops import unary_union
from shapely.strtree import STRtree

from geo2cfd.ingest.schema import NormalizedBuildingRecord
from geo2cfd.policies.repair import vertical_intervals_overlap
from geo2cfd.policies.trust import SourceTrustPolicy


@dataclass
class DeduplicationResult:
    kept_buildings: list[NormalizedBuildingRecord] = field(default_factory=list)
    kept_parts: list[NormalizedBuildingRecord] = field(default_factory=list)
    suppressed_by_tombstone: list[dict[str, Any]] = field(default_factory=list)
    rejected_height_enrichments: list[dict[str, Any]] = field(default_factory=list)
    stats: dict[str, int] = field(default_factory=dict)


def _record_vertical_bounds(rec: NormalizedBuildingRecord) -> tuple[float, float | None]:
    """Return estimated (z_bottom_rel_m, z_top_rel_m | None) for 3D overlap checks."""
    z_bot = float(rec.min_height_m) if rec.min_height_m > 0.0 else 0.0
    if rec.h_exact_m is not None:
        z_top: float | None = float(rec.h_exact_m)
    elif rec.levels is not None and rec.levels >= 1.0:
        z_top = float(rec.levels) * 3.2
    else:
        z_top = None
    return z_bot, z_top


def _vertical_intervals_overlap(
    a: NormalizedBuildingRecord,
    b: NormalizedBuildingRecord,
    *,
    tol_m: float = 0.25,
) -> bool:
    """Return False when two records are provably vertically disjoint (delegates to policies.repair)."""
    a0, a1 = _record_vertical_bounds(a)
    b0, b1 = _record_vertical_bounds(b)
    return vertical_intervals_overlap(a0, a1, b0, b1, tol_m=tol_m)


def deduplicate_sources_with_tombstones(
    primary_buildings: Sequence[NormalizedBuildingRecord],
    primary_parts: Sequence[NormalizedBuildingRecord],
    secondary_buildings: Sequence[NormalizedBuildingRecord],
    secondary_parts: Sequence[NormalizedBuildingRecord],
    tombstones: Sequence[NormalizedBuildingRecord],
    *,
    trust_policy: SourceTrustPolicy | None = None,
    tombstone_iou_threshold: float = 0.50,
    pairwise_iou_threshold: float = 0.55,
    agg_cover_candidate_threshold: float = 0.85,
    agg_cover_symmetric_threshold: float = 0.80,
    part_outline_cover_threshold: float = 0.70,
) -> DeduplicationResult:
    """Suppress tombstones across all sources, deduplicate secondary against primary, and resolve 1:N/N:1."""
    tp = trust_policy or SourceTrustPolicy()
    res = DeduplicationResult()

    # 1. Build negative-identity tombstone index (osm_key set + STRtree)
    tomb_keys = {t.osm_key for t in tombstones if t.osm_key}
    tomb_geoms = np.array([t.geom for t in tombstones], dtype=object) if tombstones else np.empty(0, dtype=object)
    tomb_areas = shp_area(tomb_geoms) if len(tomb_geoms) > 0 else np.empty(0, dtype=np.float64)
    tomb_tree = STRtree(tomb_geoms) if len(tomb_geoms) > 0 else None

    def _filter_tombstones(
        records: Sequence[NormalizedBuildingRecord],
    ) -> list[NormalizedBuildingRecord]:
        if not records or not tombstones:
            return list(records)
        # First pass: exact osm_key suppression
        survivors: list[NormalizedBuildingRecord] = []
        for r in records:
            if r.osm_key and r.osm_key in tomb_keys:
                res.suppressed_by_tombstone.append(
                    {
                        "src_id": r.src_id,
                        "osm_key": r.osm_key,
                        "source": r.source,
                        "reason": "tombstone_osm_key_match",
                        "area_m2": round(float(r.geom.area), 2),
                    }
                )
            else:
                survivors.append(r)

        if not survivors or tomb_tree is None:
            return survivors

        # Second pass: spatial IoU >= threshold suppression
        s_geoms = np.array([r.geom for r in survivors], dtype=object)
        s_areas = shp_area(s_geoms)
        pairs = tomb_tree.query(s_geoms, predicate="intersects")
        drop = np.zeros(len(survivors), dtype=bool)
        if pairs.shape[1] > 0:
            si, ti = pairs[0], pairs[1]
            ia = shp_area(shapely.intersection(s_geoms[si], tomb_geoms[ti]))
            iou = ia / np.maximum(s_areas[si] + tomb_areas[ti] - ia, 1.0)
            for k in np.nonzero(iou >= tombstone_iou_threshold)[0]:
                drop[int(si[k])] = True

        kept: list[NormalizedBuildingRecord] = []
        for idx, r in enumerate(survivors):
            if drop[idx]:
                res.suppressed_by_tombstone.append(
                    {
                        "src_id": r.src_id,
                        "osm_key": r.osm_key,
                        "source": r.source,
                        "reason": f"tombstone_spatial_iou_ge_{tombstone_iou_threshold:.2f}",
                        "area_m2": round(float(r.geom.area), 2),
                    }
                )
            else:
                kept.append(r)
        return kept

    pri_b = _filter_tombstones(primary_buildings)
    pri_p = _filter_tombstones(primary_parts)
    sec_b = _filter_tombstones(secondary_buildings)
    sec_p = _filter_tombstones(secondary_parts)

    # 2. Deduplicate secondary buildings against primary buildings (osm_key + pairwise IoU + 1:N / N:1 aggregate)
    n_id_dedup = 0
    n_iou_dedup = 0
    n_agg_dedup = 0
    n_sec_parts_dedup = 0

    sec_sup = np.zeros(len(sec_b), dtype=bool)
    pri_by_key = {b.osm_key: i for i, b in enumerate(pri_b) if b.osm_key}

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

    def _safe_enrich_primary(pb: NormalizedBuildingRecord, sb: NormalizedBuildingRecord) -> None:
        # Transfer missing attributes from matched secondary record ONLY when primary lacks them,
        # NEVER promoting an anomaly-flagged low-trust height and ALWAYS preserving height_origin_source & donor lineage.
        attr_donated = False
        if pb.h_exact_m is None and sb.h_exact_m is not None:
            sb_origin = sb.height_origin_source or sb.source
            if sb.plausibility_flagged:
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
            pb.levels = sb.levels
            if not attr_donated:
                _append_donor_lineage(pb, sb, "attribute_donor", sb.source)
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

    for s_idx, sb in enumerate(sec_b):
        if sb.osm_key and sb.osm_key in pri_by_key:
            p_idx = pri_by_key[sb.osm_key]
            if tp.rank_of(pri_b[p_idx].source) >= tp.rank_of(sb.source):
                sec_sup[s_idx] = True
                n_id_dedup += 1
                _safe_enrich_primary(pri_b[p_idx], sb)

    if pri_b and sec_b:
        p_geoms = np.array([r.geom for r in pri_b], dtype=object)
        p_areas = shp_area(p_geoms)
        s_geoms = np.array([r.geom for r in sec_b], dtype=object)
        s_areas = shp_area(s_geoms)
        s_tree = STRtree(s_geoms)
        pairs = s_tree.query(p_geoms, predicate="intersects")
        if pairs.shape[1] > 0:
            pi, si = pairs[0], pairs[1]
            ia = shp_area(shapely.intersection(p_geoms[pi], s_geoms[si]))
            iou = ia / np.maximum(p_areas[pi] + s_areas[si] - ia, 1.0)
            for k in np.nonzero(iou >= pairwise_iou_threshold)[0]:
                p_idx, s_idx = int(pi[k]), int(si[k])
                if sec_sup[s_idx]:
                    continue
                if not _vertical_intervals_overlap(pri_b[p_idx], sec_b[s_idx]):
                    continue
                if tp.rank_of(pri_b[p_idx].source) >= tp.rank_of(sec_b[s_idx].source):
                    sec_sup[s_idx] = True
                    n_iou_dedup += 1
                    _safe_enrich_primary(pri_b[p_idx], sec_b[s_idx])

    # 3. 1:N / N:1 aggregate coverage deduplication (vertically-overlapping high-trust union only):
    #    - 1 low-trust polygon covering N high-trust polygons (c_C >= 0.85 or min(c_C, c_U) >= 0.80)
    #    - N low-trust polygons each covered >= 85% by high-trust union U!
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
                vert_h_idxs = [j for j in h_idxs if _vertical_intervals_overlap(sb_rec, high_trust_recs[j])]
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

    # Also deduplicate secondary parts against primary parts by osm_key or (IoU >= 0.55 AND vertical overlap)
    pri_part_keys = {p.osm_key for p in pri_p if p.osm_key}
    kept_sec_p: list[NormalizedBuildingRecord] = []
    if sec_p:
        pri_p_geoms = np.array([p.geom for p in pri_p], dtype=object) if pri_p else np.empty(0, dtype=object)
        pri_p_areas = shp_area(pri_p_geoms) if len(pri_p_geoms) > 0 else np.empty(0, dtype=np.float64)
        pri_p_tree = STRtree(pri_p_geoms) if len(pri_p_geoms) > 0 else None
        for sp in sec_p:
            if sp.osm_key and sp.osm_key in pri_part_keys:
                n_sec_parts_dedup += 1
                continue
            dup = False
            if pri_p_tree is not None:
                hits = pri_p_tree.query(sp.geom, predicate="intersects")
                sa = float(sp.geom.area)
                for h_i in hits:
                    hi = int(h_i)
                    if not _vertical_intervals_overlap(sp, pri_p[hi]):
                        continue
                    ia = float(sp.geom.intersection(pri_p_geoms[hi]).area)
                    iou = ia / max(sa + float(pri_p_areas[hi]) - ia, 1.0)
                    if iou >= pairwise_iou_threshold:
                        dup = True
                        break
            if dup:
                n_sec_parts_dedup += 1
            else:
                kept_sec_p.append(sp)

    all_parts = list(pri_p) + kept_sec_p
    all_bldgs_raw = list(pri_b) + [b for i, b in enumerate(sec_b) if not sec_sup[i]]

    # 4. Suppress parent outlines heavily covered by explicit building parts (prevent double podium extrusion!)
    n_outlines_covered_by_parts = 0
    if all_parts and all_bldgs_raw:
        part_parent_ids = {p.parent_id for p in all_parts if p.parent_id}
        part_geoms = np.array([p.geom for p in all_parts], dtype=object)
        part_tree = STRtree(part_geoms)
        kept_bldgs: list[NormalizedBuildingRecord] = []
        for b in all_bldgs_raw:
            if (b.osm_key and b.osm_key in part_parent_ids) or (b.src_id in part_parent_ids):
                n_outlines_covered_by_parts += 1
                continue
            hits = part_tree.query(b.geom, predicate="intersects")
            if len(hits) > 0:
                u_p = part_geoms[int(hits[0])] if len(hits) == 1 else unary_union([part_geoms[int(j)] for j in hits])
                cov = float(b.geom.intersection(u_p).area) / max(float(b.geom.area), 1.0)
                if cov >= part_outline_cover_threshold:
                    n_outlines_covered_by_parts += 1
                    continue
            kept_bldgs.append(b)
    else:
        kept_bldgs = all_bldgs_raw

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
