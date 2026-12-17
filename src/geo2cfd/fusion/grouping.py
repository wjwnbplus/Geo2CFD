"""Deterministic spatial connected-component grouping into GroupPlan objects."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Any, Sequence

import numpy as np
from shapely import make_valid
from shapely.geometry import Polygon, box
from shapely.ops import unary_union
from shapely.strtree import STRtree

from geo2cfd.contracts.buildings import GeometryChangeRecord
from geo2cfd.contracts.domain import DomainSpec
from geo2cfd.fusion.heights import ResolvedBuildingRecord
from geo2cfd.geometry.primitives import extract_polygons


@dataclass(frozen=True)
class GroupPlan:
    """Deterministic building group ready for prism fast-path or 2.5D stepped-shell extrusion."""

    group_id: str
    members: tuple[ResolvedBuildingRecord, ...]
    use_isolated_prism_fastpath: bool
    clip_changes: tuple[GeometryChangeRecord, ...] = ()


def build_group_plans(
    resolved: Sequence[ResolvedBuildingRecord],
    domain_spec: DomainSpec,
    *,
    slit_merge_distance_m: float = 0.12,
    clip_inset_m: float = 0.25,
    dropped_clip_slivers: list[dict[str, Any]] | None = None,
) -> list[GroupPlan]:
    """Cluster touching / near-touching / same-parent records into deterministic GroupPlans.

    Preserves all valid MultiPolygon parts after boundary clipping without mutating original
    input records in place, and records every clip delta as a GeometryChangeRecord.
    """
    deliv = domain_spec.delivered_domain_local
    req = domain_spec.requested_aoi_local
    req_box = box(req.xmin, req.ymin, req.xmax, req.ymax)
    clip_box = box(
        deliv.xmin + clip_inset_m,
        deliv.ymin + clip_inset_m,
        deliv.xmax - clip_inset_m,
        deliv.ymax - clip_inset_m,
    )

    filtered: list[ResolvedBuildingRecord] = []
    clip_changes_by_idx: dict[int, GeometryChangeRecord] = {}

    def _emit_clipped(item: ResolvedBuildingRecord, orig_g: Polygon) -> None:
        gc = orig_g.intersection(clip_box)
        if not gc.is_valid:
            gc = make_valid(gc)
        ps_all = extract_polygons(gc, min_area=1e-6)
        ps = extract_polygons(gc, min_area=4.0)
        if not ps:
            if dropped_clip_slivers is not None:
                dropped_clip_slivers.append(
                    {
                        "src_id": item.record.src_id,
                        "source": item.record.source,
                        "reason": "boundary_clip_residual_below_min_area_4m2",
                        "area_before_m2": round(float(orig_g.area), 3),
                        "area_after_clip_m2": round(float(gc.area), 4),
                    }
                )
            return
        if len(ps_all) > len(ps) and dropped_clip_slivers is not None:
            dropped_sliver_area = sum(float(p.area) for p in ps_all if float(p.area) < 4.0)
            dropped_clip_slivers.append(
                {
                    "src_id": item.record.src_id,
                    "source": item.record.source,
                    "reason": "boundary_clip_partial_sliver_dropped_below_min_area_4m2",
                    "area_before_m2": round(float(orig_g.area), 3),
                    "area_after_clip_m2": round(float(sum(p.area for p in ps)), 4),
                    "dropped_sliver_count": len(ps_all) - len(ps),
                    "dropped_sliver_area_m2": round(dropped_sliver_area, 4),
                }
            )
        res_union = ps[0] if len(ps) == 1 else unary_union(ps)
        a_before = float(orig_g.area)
        a_after = float(res_union.area)
        h_eff = max(float(item.height_m) - float(item.min_height_m), 0.0)
        change = GeometryChangeRecord(
            group_id="",
            operation="domain_boundary_clip",
            reason=f"boundary_clip_policy={domain_spec.boundary_clip_policy}",
            threshold=f"clip_inset_m={clip_inset_m}",
            affected_source_ids=(item.record.src_id,),
            area_before_m2=a_before,
            area_after_m2=a_after,
            volume_before_m3=a_before * h_eff,
            volume_after_m3=a_after * h_eff,
            holes_before=len(orig_g.interiors),
            holes_after=sum(len(p.interiors) for p in ps),
            elevation_delta_m=0.0,
            changes_physical_connectivity=False,
            original_wkb=orig_g.wkb,
            resulting_wkb=res_union.wkb,
        )
        for p_idx, poly in enumerate(ps):
            new_src_id = item.record.src_id if len(ps) == 1 else f"{item.record.src_id}@clip{p_idx}"
            rec_copy = replace(item.record, src_id=new_src_id, geom=poly)
            item_copy = replace(item, record=rec_copy)
            idx_pos = len(filtered)
            filtered.append(item_copy)
            if p_idx == 0:
                clip_changes_by_idx[idx_pos] = change

    for item in resolved:
        g = item.record.geom
        if not g.intersects(req_box):
            continue
        if domain_spec.boundary_clip_policy == "clip_to_delivered_inset":
            bx0, by0, bx1, by1 = g.bounds
            if (
                bx0 >= deliv.xmin + clip_inset_m
                and by0 >= deliv.ymin + clip_inset_m
                and bx1 <= deliv.xmax - clip_inset_m
                and by1 <= deliv.ymax - clip_inset_m
            ):
                filtered.append(item)
            else:
                _emit_clipped(item, g)
        else:
            # preserve_intersecting_groups: require containment inside delivered terrain extent
            bx0, by0, bx1, by1 = g.bounds
            if bx0 >= deliv.xmin + 1e-2 and by0 >= deliv.ymin + 1e-2 and bx1 <= deliv.xmax - 1e-2 and by1 <= deliv.ymax - 1e-2:
                filtered.append(item)
            else:
                # Clip only if overhanging outside delivered terrain boundary
                _emit_clipped(item, g)

    n = len(filtered)
    if n == 0:
        return []

    # Disjoint-set union by spatial proximity (<= slit_merge_distance_m) AND shared parent_id
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    by_parent: dict[str, list[int]] = defaultdict(list)
    for i, item in enumerate(filtered):
        pid = item.record.parent_id
        if pid:
            by_parent[pid].append(i)
    for idxs in by_parent.values():
        for j in idxs[1:]:
            _union(idxs[0], j)

    geoms = np.array([item.record.geom for item in filtered], dtype=object)
    tree = STRtree(geoms)
    pairs = tree.query(geoms, predicate="dwithin", distance=slit_merge_distance_m)
    if pairs.shape[1] > 0:
        for k in range(pairs.shape[1]):
            i, j = int(pairs[0, k]), int(pairs[1, k])
            if i < j:
                _union(i, j)

    comps: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        comps[_find(i)].append(i)

    # Sort deterministically by (min_x, min_y, first_src_id)
    ordered_comp_idxs = sorted(
        comps.values(),
        key=lambda idxs: (
            round(min(filtered[i].record.geom.bounds[0] for i in idxs), 2),
            round(min(filtered[i].record.geom.bounds[1] for i in idxs), 2),
            min(filtered[i].record.src_id for i in idxs),
        ),
    )

    plans: list[GroupPlan] = []
    for idx, idxs in enumerate(ordered_comp_idxs, start=1):
        ms_sorted = tuple(sorted((filtered[i] for i in idxs), key=lambda m: m.record.src_id))
        gid = f"G{idx:06d}"
        c_changes = tuple(
            replace(clip_changes_by_idx[i], group_id=gid)
            for i in idxs
            if i in clip_changes_by_idx
        )
        use_fast = len(ms_sorted) == 1 and (not ms_sorted[0].record.is_part)
        plans.append(
            GroupPlan(
                group_id=gid,
                members=ms_sorted,
                use_isolated_prism_fastpath=use_fast,
                clip_changes=c_changes,
            )
        )
    return plans
