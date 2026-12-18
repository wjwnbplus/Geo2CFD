"""Global source-aware height fusion and adaptive spatial CV.

Fixes all height-fusion generalization blockers:
- Zero-donor, single-donor, sparse-donor, empty-fold, and all-part dataset graceful degradation
  (handles sparse donor sets clustered inside a single spatial block without raising ``ValueError``);
- Tuple-valued spatial block keys ``(bx, by)`` instead of colliding ``block_x * 10 + block_y``;
- Scale-aware adaptive spatial CV folds;
- Preserves all v3.1 anti-fake-skyscraper safeguards:
    * Excludes ``is_part`` records from donor pool;
    * Deduplicates donors by independent ``parent_id``;
    * Preserves explicit ``rejected_donor_ids`` exclusions;
    * Separates representative geometry source from ``height_source_tier``;
    * Caps uncorroborated neighbor-weighted Tier 5 estimates (< 50 m) so Tier 5 never invents skyscrapers;
- Supports explicit ``unresolved_policy``: ``"configured_prior"`` vs ``"quarantine"``.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
from typing import Any, Sequence

import numpy as np
from scipy.spatial import cKDTree

from geo2cfd.ingest.schema import NormalizedBuildingRecord
from geo2cfd.ingest.units import FloorHeightModel
from geo2cfd.policies.repair import (
    DeclaredIntervalStatus,
    classify_declared_interval,
    normalize_declared_min_height,
)
from geo2cfd.policies.trust import SourceTrustPolicy


@dataclass
class ResolvedBuildingRecord:
    """Height-resolved building/part record ready for spatial grouping and shell extrusion."""

    record: NormalizedBuildingRecord
    height_m: float
    min_height_m: float
    height_source_tier: str
    height_source_detail: str
    height_supported: bool
    height_origin_source: str = ""
    donor_q10_m: float | None = None
    donor_q90_m: float | None = None
    donor_count_effective: float = 0.0
    quarantined_unresolved: bool = False


@dataclass
class HeightFusionResult:
    resolved: list[ResolvedBuildingRecord] = field(default_factory=list)
    quarantined_unresolved: list[ResolvedBuildingRecord] = field(default_factory=list)
    cv_audit: dict[str, Any] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=dict)


def area_bin_label(a: float) -> int:
    if a < 60.0:
        return 0
    if a < 150.0:
        return 1
    if a < 400.0:
        return 2
    if a < 1200.0:
        return 3
    if a < 4000.0:
        return 4
    return 5


def weighted_quantiles(
    vals: np.ndarray,
    weights: np.ndarray,
    qs: tuple[float, float, float] = (0.10, 0.50, 0.90),
) -> tuple[float, float, float]:
    order = np.argsort(vals)
    v = vals[order]
    w = weights[order]
    tot = float(np.sum(w))
    if tot <= 0.0:
        m = float(np.median(v))
        return m, m, m
    cdf = (np.cumsum(w) - 0.5 * w) / tot
    out = np.interp(qs, cdf, v)
    return float(out[0]), float(out[1]), float(out[2])


def _dedup_donors_by_parent(
    n_m: np.ndarray,
    w: np.ndarray,
    parent_keys: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    if len(n_m) <= 1:
        return n_m, w
    best_by_p: dict[str, tuple[float, int]] = {}
    for pos in range(len(n_m)):
        pid = parent_keys[int(n_m[pos])]
        wp = float(w[pos])
        prev = best_by_p.get(pid)
        if prev is None or wp > prev[0]:
            best_by_p[pid] = (wp, pos)
    keep_pos = np.array([v[1] for v in best_by_p.values()], dtype=np.int64)
    return n_m[keep_pos], w[keep_pos]


def _compute_spatial_block_key(x: float, y: float, block_size_m: float) -> tuple[int, int]:
    return (int(math.floor(x / block_size_m)), int(math.floor(y / block_size_m)))


def _fit_priors(
    pts: np.ndarray,
    hs: np.ndarray,
    areas: np.ndarray,
    cls_arr: Sequence[str],
    block_size_m: float,
) -> tuple[dict[tuple[tuple[int, int], str, int], tuple[float, float, float]], dict[tuple[str, int], tuple[float, float, float]]]:
    by_city: dict[tuple[str, int], list[float]] = defaultdict(list)
    by_blk: dict[tuple[tuple[int, int], str, int], list[float]] = defaultdict(list)
    for i in range(len(hs)):
        fc = str(cls_arr[i])
        ab = area_bin_label(float(areas[i]))
        h = float(hs[i])
        bk = _compute_spatial_block_key(float(pts[i, 0]), float(pts[i, 1]), block_size_m)
        by_city[(fc, ab)].append(h)
        by_blk[(bk, fc, ab)].append(h)

    priors_city = {
        k: tuple(float(x) for x in np.quantile(v, [0.10, 0.50, 0.90]))
        for k, v in by_city.items()
    }
    priors_blk = {
        k: tuple(float(x) for x in np.quantile(v, [0.10, 0.50, 0.90]))
        for k, v in by_blk.items()
        if len(v) >= 15
    }
    return priors_blk, priors_city


def _estimate_from_donors(
    target_xy: tuple[float, float],
    target_area: float,
    target_cls: str,
    tree: cKDTree | None,
    donor_hs: np.ndarray,
    donor_areas: np.ndarray,
    donor_cls: Sequence[str],
    donor_q: np.ndarray,
    donor_parents: Sequence[str],
    priors_blk: dict[tuple[tuple[int, int], str, int], tuple[float, float, float]],
    priors_city: dict[tuple[str, int], tuple[float, float, float]],
    *,
    block_size_m: float,
    search_radius_m: float,
    min_eff_donors: float,
    neighbor_cap_m: float,
    configured_prior_by_class: dict[str, tuple[float, float, float]],
) -> tuple[float, float, float, str, float]:
    """Return (h_est, q10, q90, branch, n_eff)."""
    ab = area_bin_label(target_area)
    bk = _compute_spatial_block_key(target_xy[0], target_xy[1], block_size_m)

    if tree is not None and len(donor_hs) >= 1:
        k_req = min(60, len(donor_hs))
        d_raw, n_raw = tree.query([target_xy[0], target_xy[1]], k=k_req, distance_upper_bound=search_radius_m)
        d_arr = np.atleast_1d(np.asarray(d_raw, dtype=np.float64))
        n_arr = np.atleast_1d(np.asarray(n_raw, dtype=np.int64))
        valid = np.isfinite(d_arr) & (n_arr < len(donor_hs))
        if np.any(valid):
            n_v = n_arr[valid]
            d_v = d_arr[valid]
            a_v = donor_areas[n_v]
            ratio = a_v / max(target_area, 1.0)
            amask = (ratio >= (1.0 / 3.0)) & (ratio <= 3.0)
            if int(np.sum(amask)) >= int(math.ceil(min_eff_donors)):
                n_m = n_v[amask]
                d_m = d_v[amask]
                r_m = ratio[amask]
                cls_boost = np.array([1.5 if donor_cls[int(j)] == target_cls else 1.0 for j in n_m], dtype=np.float64)
                w = (
                    donor_q[n_m]
                    * np.exp(-d_m / 250.0)
                    * np.exp(-np.abs(np.log(r_m)) / math.log(2.0))
                    * cls_boost
                )
                n_m, w = _dedup_donors_by_parent(n_m, w, donor_parents)
                if len(n_m) >= int(math.ceil(min_eff_donors)):
                    wsum = float(np.sum(w))
                    n_eff = (wsum * wsum) / max(float(np.sum(w * w)), 1e-12)
                    if n_eff >= min_eff_donors:
                        q10, q50, q90 = weighted_quantiles(donor_hs[n_m], w)
                        if q50 < neighbor_cap_m:
                            return (
                                float(np.clip(q50, 3.0, neighbor_cap_m)),
                                float(np.clip(q10, 3.0, neighbor_cap_m)),
                                float(np.clip(q90, 3.0, 150.0)),
                                "neighbor_weighted",
                                float(n_eff),
                            )

    # Prior fallback hierarchy: local block prior -> city class-area prior -> configured prior
    p_tup = priors_blk.get((bk, target_cls, ab)) or priors_city.get((target_cls, ab))
    if p_tup is not None and p_tup[1] < neighbor_cap_m:
        return float(p_tup[1]), float(p_tup[0]), float(p_tup[2]), "donor_prior_fallback", 0.0

    cfg = configured_prior_by_class.get(target_cls) or configured_prior_by_class.get("unknown", (6.0, 10.0, 18.0))
    return float(cfg[1]), float(cfg[0]), float(cfg[2]), "configured_prior", 0.0


def run_adaptive_spatial_cv(
    donor_pts: np.ndarray,
    donor_hs: np.ndarray,
    donor_areas: np.ndarray,
    donor_cls: Sequence[str],
    donor_q: np.ndarray,
    donor_parents: Sequence[str],
    *,
    configured_prior_by_class: dict[str, tuple[float, float, float]] | None = None,
    min_donors_for_cv: int = 20,
    min_train_per_fold: int = 10,
    max_eval: int = 5000,
    neighbor_cap_m: float = 50.0,
) -> dict[str, Any]:
    """Scale-aware adaptive spatial CV that NEVER crashes on small/sparse/single-fold domains (§3.1 & §3.3)."""
    n_records = len(donor_hs)
    # One label per parent. Use the largest footprint, breaking ties spatially.
    reps: dict[str, int] = {}
    for i, parent in enumerate(donor_parents):
        j = reps.get(parent)
        if j is None or (-donor_areas[i], *donor_pts[i], donor_hs[i], donor_cls[i], -donor_q[i]) < (
            -donor_areas[j], *donor_pts[j], donor_hs[j], donor_cls[j], -donor_q[j]
        ):
            reps[parent] = i
    indices = np.asarray(list(reps.values()), dtype=int)
    donor_pts, donor_hs = donor_pts[indices], donor_hs[indices]
    donor_areas, donor_q = donor_areas[indices], donor_q[indices]
    donor_cls = [donor_cls[i] for i in indices]
    donor_parents = list(reps)
    n_tot = len(reps)
    counts = {"n_donors": n_records, "n_unique_parents": n_tot}
    cfg_prior = configured_prior_by_class or {
        "residential": (6.0, 10.5, 22.0),
        "commercial": (6.0, 14.0, 30.0),
        "unknown": (6.0, 10.0, 18.0),
    }

    if n_tot == 0:
        return {
            "status": "insufficient_data",
            "reason": "zero_donors",
            **counts,
            "note": "No independent non-part height donors available; spatial CV skipped cleanly.",
        }
    if n_tot == 1:
        return {
            "status": "insufficient_data",
            "reason": "single_donor",
            **counts,
            "note": "Only 1 independent donor available; spatial CV requires multiple spatial blocks.",
        }
    if n_tot < min_donors_for_cv:
        return {
            "status": "insufficient_data",
            "reason": "sparse_donors",
            **counts,
            "min_donors_for_cv": min_donors_for_cv,
            "note": f"Only {n_tot} independent donors (< {min_donors_for_cv}); spatial CV skipped cleanly.",
        }

    x_span = float(donor_pts[:, 0].max() - donor_pts[:, 0].min())
    y_span = float(donor_pts[:, 1].max() - donor_pts[:, 1].min())
    max_span = max(x_span, y_span)
    if max_span < 50.0:
        return {
            "status": "insufficient_data",
            "reason": "degenerate_spatial_extent",
            **counts,
            "spatial_span_m": round(max_span, 2),
        }

    # Adaptive block size: scales cleanly from 250 m neighborhood domains up to 10 km regional domains!
    n_strips = min(5, max(2, n_tot // max(min_train_per_fold, 5)))
    strip_axis = 0 if x_span >= y_span else 1
    axis_vals = donor_pts[:, strip_axis]
    edges = np.quantile(axis_vals, np.linspace(0.0, 1.0, n_strips + 1))
    # Collapse duplicate quantile edges cleanly
    uniq_edges = np.unique(edges)
    if len(uniq_edges) < 3:
        return {
            "status": "insufficient_data",
            "reason": "single_spatial_cluster",
            **counts,
            "note": "Donors collapse into a single spatial quantile fold; CV skipped cleanly.",
        }

    fold_ids = np.clip(np.searchsorted(uniq_edges[1:-1], axis_vals, side="right"), 0, len(uniq_edges) - 2)
    n_folds = int(len(uniq_edges) - 1)
    block_size_m = max(250.0, min(10_000.0, max_span / 4.0))

    rng = np.random.default_rng(20261216)
    sub_idx = rng.choice(n_tot, size=min(max_eval, n_tot), replace=False)
    sub_folds = fold_ids[sub_idx]

    preds = np.full(len(sub_idx), np.nan, dtype=np.float64)
    q10s = np.full(len(sub_idx), np.nan, dtype=np.float64)
    q90s = np.full(len(sub_idx), np.nan, dtype=np.float64)
    branches: list[str] = ["skipped"] * len(sub_idx)
    evaluated_folds = 0
    skipped_folds = 0

    for f_id in range(n_folds):
        te_local = np.nonzero(sub_folds == f_id)[0]
        tr_idx = np.nonzero(fold_ids != f_id)[0]
        if len(te_local) == 0 or len(tr_idx) < min_train_per_fold:
            skipped_folds += 1
            continue

        evaluated_folds += 1
        tr_pts = donor_pts[tr_idx]
        tr_hs = donor_hs[tr_idx]
        tr_as = donor_areas[tr_idx]
        tr_cls = [donor_cls[int(j)] for j in tr_idx]
        tr_q = donor_q[tr_idx]
        tr_par = [donor_parents[int(j)] for j in tr_idx]
        p_blk, p_city = _fit_priors(tr_pts, tr_hs, tr_as, tr_cls, block_size_m=block_size_m)
        tree = cKDTree(tr_pts)

        for loc_o in te_local:
            g_i = int(sub_idx[int(loc_o)])
            h_est, q10, q90, br, _ = _estimate_from_donors(
                (float(donor_pts[g_i, 0]), float(donor_pts[g_i, 1])),
                float(donor_areas[g_i]),
                str(donor_cls[g_i]),
                tree,
                tr_hs,
                tr_as,
                tr_cls,
                tr_q,
                tr_par,
                p_blk,
                p_city,
                block_size_m=block_size_m,
                search_radius_m=600.0,
                min_eff_donors=5.0,
                neighbor_cap_m=neighbor_cap_m,
                configured_prior_by_class=cfg_prior,
            )
            preds[loc_o] = h_est
            q10s[loc_o] = q10
            q90s[loc_o] = q90
            branches[int(loc_o)] = br

    valid_eval = np.isfinite(preds)
    if not np.any(valid_eval):
        return {
            "status": "insufficient_data",
            "reason": "all_folds_below_min_train_support",
            **counts,
            "n_folds_attempted": n_folds,
            "skipped_folds": skipped_folds,
        }

    y_true = donor_hs[sub_idx[valid_eval]]
    y_pred = preds[valid_eval]
    cov80 = float(np.mean((y_true >= q10s[valid_eval]) & (y_true <= q90s[valid_eval])) * 100.0)
    branch_counts: dict[str, int] = defaultdict(int)
    for ok_b, b_name in zip(valid_eval, branches):
        if ok_b:
            branch_counts[b_name] += 1

    return {
        "status": "completed",
        "scheme": f"adaptive_quantile_strips_{n_folds}fold",
        "note": (
            "Cross-validation against available height labels (NOT independent ground-truth validation); "
            "donor quantiles are empirical spread summaries rather than calibrated prediction intervals."
        ),
        **counts,
        "n_evaluated": int(np.sum(valid_eval)),
        "evaluated_folds": evaluated_folds,
        "skipped_folds": skipped_folds,
        "block_size_m": round(block_size_m, 1),
        "label_cv_mae_m": round(float(np.mean(np.abs(y_pred - y_true))), 3),
        "label_cv_rmse_m": round(float(np.sqrt(np.mean((y_pred - y_true) ** 2))), 3),
        "donor_quantile_interval_80_coverage_pct": round(cov80, 2),
        "branch_counts": dict(branch_counts),
    }


def fuse_building_heights(
    buildings: Sequence[NormalizedBuildingRecord],
    parts: Sequence[NormalizedBuildingRecord],
    *,
    floor_height_model: FloorHeightModel | None = None,
    trust_policy: SourceTrustPolicy | None = None,
    rejected_donor_ids: set[str] | None = None,
    configured_prior_by_class: dict[str, tuple[float, float, float]] | None = None,
    unresolved_policy: str = "configured_prior",
    min_height_m: float = 3.0,
    neighbor_cap_m: float = 50.0,
    min_eff_donors: float = 5.0,
    search_radius_m: float = 600.0,
    run_cv: bool = True,
) -> HeightFusionResult:
    """Resolve heights across buildings & parts using the 6-level source-aware fallback hierarchy."""
    fhm = floor_height_model or FloorHeightModel()
    tp = trust_policy or SourceTrustPolicy()
    rejected = rejected_donor_ids or set()
    cfg_prior = configured_prior_by_class or {
        "residential": (6.0, 10.5, 22.0),
        "commercial": (6.0, 14.0, 30.0),
        "unknown": (6.0, 10.0, 18.0),
    }

    all_records = list(parts) + list(buildings)
    res = HeightFusionResult()
    if not all_records:
        res.cv_audit = {"status": "insufficient_data", "reason": "empty_dataset", "n_donors": 0, "n_unique_parents": 0}
        res.stats = {"total_records": 0, "tier_counts": {}}
        return res

    # Pass 1: Assign Tier 1-3 (explicit measured heights & levels * floor_height_model)
    # Build independent non-part donor pool (strictly EXCLUDING is_part & rejected_donor_ids!)
    prelim: list[ResolvedBuildingRecord | None] = [None] * len(all_records)
    donor_pts_l: list[tuple[float, float]] = []
    donor_hs_l: list[float] = []
    donor_as_l: list[float] = []
    donor_cls_l: list[str] = []
    donor_q_l: list[float] = []
    donor_par_l: list[str] = []

    for idx, rec in enumerate(all_records):
        h_origin = rec.height_origin_source or rec.source
        origin_is_low_trust = tp.rank_of(h_origin) <= tp.low_trust_max_rank
        raw_top_cand = rec.raw_top_height_m if rec.raw_top_height_m is not None else rec.h_exact_m
        raw_bot_cand = rec.raw_min_height_m if rec.raw_min_height_m != 0.0 else rec.min_height_m
        # Reject flagged low-trust height anomalies from explicit Tier 1/2 (fall back to levels/donor/prior)
        if rec.plausibility_flagged and origin_is_low_trust:
            raw_top_eff: float | None = None
        else:
            raw_top_eff = raw_top_cand

        iv_decl = classify_declared_interval(
            raw_top_m=raw_top_eff,
            raw_bottom_m=raw_bot_cand,
            top_origin=rec.top_origin,
            bottom_origin=rec.bottom_origin,
            min_ground_building_height_m=min_height_m,
        )

        ingest_terminal_invalid = rec.vertical_evidence_status in (
            DeclaredIntervalStatus.INVALID_INTERVAL.value,
            DeclaredIntervalStatus.INVALID_NUMERIC.value,
        )
        if ingest_terminal_invalid or iv_decl.status in (
            DeclaredIntervalStatus.INVALID_INTERVAL,
            DeclaredIntervalStatus.INVALID_NUMERIC,
        ):
            is_inv_num = (
                iv_decl.status == DeclaredIntervalStatus.INVALID_NUMERIC
                or rec.vertical_evidence_status == DeclaredIntervalStatus.INVALID_NUMERIC.value
            )
            q_h_safe = (
                max(0.0, float(iv_decl.raw_top_m))
                if (iv_decl.raw_top_m is not None and math.isfinite(float(iv_decl.raw_top_m)))
                else 0.0
            )
            q_mh_safe = (
                max(0.0, float(iv_decl.raw_min_height_m))
                if math.isfinite(float(iv_decl.raw_min_height_m))
                else 0.0
            )
            q_reason = (
                iv_decl.reason
                if iv_decl.status in (DeclaredIntervalStatus.INVALID_INTERVAL, DeclaredIntervalStatus.INVALID_NUMERIC)
                else f"ingest_{rec.vertical_evidence_status}_vertical_interval"
            )
            prelim[idx] = ResolvedBuildingRecord(
                record=rec,
                height_m=q_h_safe,
                min_height_m=q_mh_safe,
                height_source_tier="Invalid_numeric_quarantined" if is_inv_num else "Invalid_interval_quarantined",
                height_source_detail=f"invalid_declared_vertical_interval:{q_reason}",
                height_supported=False,
                height_origin_source=h_origin,
                quarantined_unresolved=True,
            )
        elif iv_decl.status in (DeclaredIntervalStatus.EXPLICIT_GROUNDED, DeclaredIntervalStatus.EXPLICIT_ELEVATED):
            assert iv_decl.accepted_top_m is not None
            tier = "Tier1_explicit_part" if rec.is_part else "Tier2_explicit_height"
            h_val = float(iv_decl.accepted_top_m)
            mh = float(iv_decl.accepted_min_height_m)
            detail_prefix = "enriched" if h_origin != rec.source else "explicit"
            prelim[idx] = ResolvedBuildingRecord(
                record=rec,
                height_m=h_val,
                min_height_m=mh,
                height_source_tier=tier,
                height_source_detail=f"{detail_prefix}:{h_origin}",
                height_supported=(not rec.plausibility_flagged) and (not origin_is_low_trust),
                height_origin_source=h_origin,
            )
            if (
                iv_decl.status == DeclaredIntervalStatus.EXPLICIT_GROUNDED
                and (not rec.is_part)
                and (rec.src_id not in rejected)
                and (not rec.plausibility_flagged)
                and (not origin_is_low_trust)
            ):
                c = rec.geom.centroid
                donor_pts_l.append((float(c.x), float(c.y)))
                donor_hs_l.append(h_val)
                donor_as_l.append(float(rec.geom.area))
                donor_cls_l.append(rec.func_cls)
                donor_q_l.append(1.0)
                donor_par_l.append(rec.parent_id or rec.osm_key or rec.source_object_id or rec.src_id)
        elif iv_decl.status == DeclaredIntervalStatus.TOO_THIN_ELEVATED:
            # Preserve explicit thin elevated top/bottom so geometry policy explicitly quarantines
            # (urban_explicit) or grounds with audit (regional) instead of donor-inflating height.
            assert iv_decl.raw_top_m is not None
            tier = "Tier1_explicit_part" if rec.is_part else "Tier2_explicit_height"
            prelim[idx] = ResolvedBuildingRecord(
                record=rec,
                height_m=float(iv_decl.raw_top_m),
                min_height_m=0.0,
                height_source_tier=tier,
                height_source_detail=f"thin_elevated_explicit:{h_origin}",
                height_supported=(not rec.plausibility_flagged) and (not origin_is_low_trust),
                height_origin_source=h_origin,
            )
        elif iv_decl.status == DeclaredIntervalStatus.TOO_LOW_GROUNDED:
            # Explicit grounded height below min_height_m with or without levels: quarantine instead of
            # silently fabricating a tall building from neighboring donors.
            q_low_safe = (
                max(0.0, float(iv_decl.raw_top_m))
                if (iv_decl.raw_top_m is not None and math.isfinite(float(iv_decl.raw_top_m)))
                else 0.0
            )
            prelim[idx] = ResolvedBuildingRecord(
                record=rec,
                height_m=q_low_safe,
                min_height_m=0.0,
                height_source_tier="Low_height_quarantined",
                height_source_detail=(
                    f"explicit_grounded_height_below_min:{iv_decl.reason}"
                    + (f":levels_conflict={rec.levels}" if rec.levels is not None else "")
                ),
                height_supported=False,
                height_origin_source=h_origin,
                quarantined_unresolved=True,
            )
        elif rec.levels is not None and rec.levels >= 1.0:
            lv_origin = rec.levels_origin_source or rec.source
            lv_origin_is_low_trust = tp.rank_of(lv_origin) <= tp.low_trust_max_rank
            h_val = max(min_height_m, float(rec.levels) * fhm.floor_height_m(rec.func_cls))
            mh = normalize_declared_min_height(raw_bot_cand, h_val)
            detail_prefix = (
                f"enriched_levels({rec.levels:.1f}:{lv_origin})"
                if lv_origin != rec.source
                else f"levels({rec.levels:.1f})"
            )
            prelim[idx] = ResolvedBuildingRecord(
                record=rec,
                height_m=h_val,
                min_height_m=mh,
                height_source_tier="Tier3_levels_model",
                height_source_detail=f"{detail_prefix}*{fhm.name}",
                height_supported=(not lv_origin_is_low_trust),
                height_origin_source=lv_origin,
            )
            if (not rec.is_part) and (rec.src_id not in rejected) and (not lv_origin_is_low_trust):
                c = rec.geom.centroid
                donor_pts_l.append((float(c.x), float(c.y)))
                donor_hs_l.append(h_val)
                donor_as_l.append(float(rec.geom.area))
                donor_cls_l.append(rec.func_cls)
                donor_q_l.append(0.85)
                donor_par_l.append(rec.parent_id or rec.osm_key or rec.source_object_id or rec.src_id)

    donor_pts = np.asarray(donor_pts_l, dtype=np.float64) if donor_pts_l else np.empty((0, 2), dtype=np.float64)
    donor_hs = np.asarray(donor_hs_l, dtype=np.float64)
    donor_as = np.asarray(donor_as_l, dtype=np.float64)
    donor_q = np.asarray(donor_q_l, dtype=np.float64)

    if len(donor_pts) > 0:
        span_m = max(
            float(donor_pts[:, 0].max() - donor_pts[:, 0].min()),
            float(donor_pts[:, 1].max() - donor_pts[:, 1].min()),
            1000.0,
        )
        block_size_m = max(250.0, min(10_000.0, span_m / 4.0))
        priors_blk, priors_city = _fit_priors(donor_pts, donor_hs, donor_as, donor_cls_l, block_size_m=block_size_m)
        donor_tree: cKDTree | None = cKDTree(donor_pts)
    else:
        block_size_m = 1000.0
        priors_blk, priors_city = {}, {}
        donor_tree = None

    # Adaptive spatial CV (never crashes on zero/single/sparse/all-part datasets!)
    if run_cv:
        if len(donor_hs) == 0 and len(parts) > 0 and len(buildings) == 0:
            res.cv_audit = {
                "status": "insufficient_data",
                "reason": "all_part_dataset_zero_independent_donors",
                "n_donors": 0,
                "n_unique_parents": 0,
            }
        else:
            res.cv_audit = run_adaptive_spatial_cv(
                donor_pts,
                donor_hs,
                donor_as,
                donor_cls_l,
                donor_q,
                donor_par_l,
                configured_prior_by_class=cfg_prior,
                neighbor_cap_m=neighbor_cap_m,
            )

    # Pass 2: Resolve remaining heightless records via Tier 5 donor / prior / quarantine
    tier_counts: dict[str, int] = defaultdict(int)
    for idx, rec in enumerate(all_records):
        item = prelim[idx]
        if item is not None:
            if item.quarantined_unresolved:
                res.quarantined_unresolved.append(item)
            else:
                res.resolved.append(item)
            tier_counts[item.height_source_tier] += 1
            continue

        c = rec.geom.centroid
        h_est, q10, q90, branch, n_eff = _estimate_from_donors(
            (float(c.x), float(c.y)),
            float(rec.geom.area),
            rec.func_cls,
            donor_tree,
            donor_hs,
            donor_as,
            donor_cls_l,
            donor_q,
            donor_par_l,
            priors_blk,
            priors_city,
            block_size_m=block_size_m,
            search_radius_m=search_radius_m,
            min_eff_donors=min_eff_donors,
            neighbor_cap_m=neighbor_cap_m,
            configured_prior_by_class=cfg_prior,
        )

        if branch == "configured_prior" and unresolved_policy == "quarantine":
            q_rec = ResolvedBuildingRecord(
                record=rec,
                height_m=h_est,
                min_height_m=0.0,
                height_source_tier="Unresolved_quarantined",
                height_source_detail="quarantined_no_height_or_donor_evidence",
                height_supported=False,
                donor_q10_m=q10,
                donor_q90_m=q90,
                donor_count_effective=0.0,
                quarantined_unresolved=True,
            )
            res.quarantined_unresolved.append(q_rec)
            tier_counts[q_rec.height_source_tier] += 1
            continue

        tier_name = f"Tier5_{branch}"
        h_val = max(min_height_m, h_est)
        mh = normalize_declared_min_height(rec.min_height_m, h_val)
        r_rec = ResolvedBuildingRecord(
            record=rec,
            height_m=h_val,
            min_height_m=mh,
            height_source_tier=tier_name,
            height_source_detail=f"{branch}:neff={n_eff:.1f}",
            height_supported=False,
            height_origin_source=branch,
            donor_q10_m=q10,
            donor_q90_m=q90,
            donor_count_effective=n_eff,
        )
        res.resolved.append(r_rec)
        tier_counts[tier_name] += 1

    res.stats = {
        "total_input_records": len(all_records),
        "resolved_count": len(res.resolved),
        "quarantined_unresolved_count": len(res.quarantined_unresolved),
        "independent_donor_pool_size": int(len(donor_hs)),
        "floor_height_model": {"name": fhm.name, "provenance": fhm.provenance},
        "tier_counts": dict(tier_counts),
    }
    return res
