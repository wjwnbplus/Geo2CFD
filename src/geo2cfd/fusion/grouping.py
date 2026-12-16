"""Deterministic spatial connected-component grouping into GroupPlan objects."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from shapely import make_valid
from shapely.geometry import Polygon, box
from shapely.strtree import STRtree

from geo2cfd.contracts.domain import DomainSpec
from geo2cfd.fusion.heights import ResolvedBuildingRecord
from geo2cfd.geometry.primitives import extract_polygons


@dataclass(frozen=True)
class GroupPlan:
    """Deterministic building group ready for prism fast-path or 2.5D stepped-shell extrusion."""

    group_id: str
    members: tuple[ResolvedBuildingRecord, ...]
    use_isolated_prism_fastpath: bool


def build_group_plans(
    resolved: Sequence[ResolvedBuildingRecord],
    domain_spec: DomainSpec,
    *,
    slit_merge_distance_m: float = 0.12,
    clip_inset_m: float = 0.25,
) -> list[GroupPlan]:
    """Cluster touching / near-touching / same-parent records into deterministic GroupPlans.

    Explicitly enforces ``domain_spec.boundary_clip_policy``:
      - ``"preserve_intersecting_groups"``: keep full groups intersecting ``requested_aoi_local``
        provided all group vertices stay within ``delivered_domain_local``;
      - ``"clip_to_delivered_inset"``: clip footprints to ``delivered_domain_local`` inset by ``clip_inset_m``.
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
    for item in resolved:
        g = item.record.geom
        if not g.intersects(req_box):
            continue
        if domain_spec.boundary_clip_policy == "clip_to_delivered_inset":
            gc = g.intersection(clip_box)
            if not gc.is_valid:
                gc = make_valid(gc)
            ps = extract_polygons(gc, min_area=4.0)
            if not ps:
                continue
            item.record.geom = max(ps, key=lambda p: p.area)
            filtered.append(item)
        else:
            # preserve_intersecting_groups: require containment inside delivered terrain extent
            bx0, by0, bx1, by1 = g.bounds
            if bx0 >= deliv.xmin + 1e-2 and by0 >= deliv.ymin + 1e-2 and bx1 <= deliv.xmax - 1e-2 and by1 <= deliv.ymax - 1e-2:
                filtered.append(item)
            else:
                # Clip only if overhanging outside delivered terrain boundary
                gc = g.intersection(clip_box)
                if not gc.is_valid:
                    gc = make_valid(gc)
                ps = extract_polygons(gc, min_area=4.0)
                if ps:
                    item.record.geom = max(ps, key=lambda p: p.area)
                    filtered.append(item)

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

    comps: dict[int, list[ResolvedBuildingRecord]] = defaultdict(list)
    for i, item in enumerate(filtered):
        comps[_find(i)].append(item)

    # Sort deterministically by (min_x, min_y, first_src_id)
    ordered_comps = sorted(
        comps.values(),
        key=lambda ms: (
            round(min(m.record.geom.bounds[0] for m in ms), 2),
            round(min(m.record.geom.bounds[1] for m in ms), 2),
            min(m.record.src_id for m in ms),
        ),
    )

    plans: list[GroupPlan] = []
    for idx, ms in enumerate(ordered_comps, start=1):
        ms_sorted = tuple(sorted(ms, key=lambda m: m.record.src_id))
        gid = f"G{idx:06d}"
        use_fast = len(ms_sorted) == 1 and (not ms_sorted[0].record.is_part)
        plans.append(GroupPlan(group_id=gid, members=ms_sorted, use_isolated_prism_fastpath=use_fast))
    return plans
