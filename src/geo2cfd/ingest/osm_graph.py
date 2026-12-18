"""Full OSM object-graph parser: Node -> Way -> Multipolygon Ring Assembly -> type=building Relation.

Key invariants:
- Open ways are never auto-closed into synthetic polygons;
- Fragmented open member ways are stitched into closed outer/inner rings by shared node identity
  (handling reversed way orientations and nested outer-inside-inner islands);
- ``type=building`` relations preserve ``outline`` and ``part`` roles, including parts extending
  outside their parent outline (OSM Simple 3D Buildings);
- Duplicate snapshots resolve by highest ``version`` and non-destructive metadata merging so
  skeleton records never strip tags from full records;
- Partial missing relation members (missing parts, outer rings, or inner courtyards) are detected,
  audited, and never silently superseded or courtyard-filled;
- ``height`` is treated as top relative to ground and ``min_height`` as bottom relative to ground.
"""
from __future__ import annotations

from collections import defaultdict
import json
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pyproj
from shapely import make_valid
from shapely.geometry import Polygon
from shapely.ops import unary_union

from geo2cfd.contracts.buildings import UndergroundState
from geo2cfd.contracts.domain import DomainSpec
from geo2cfd.geometry.primitives import extract_polygons
from geo2cfd.ingest.schema import NormalizedBuildingRecord, classify_underground_osm, infer_negative_kind
from geo2cfd.ingest.units import FloorHeightModel, classify_function, parse_height_m, parse_numeric_scalar
from geo2cfd.policies.repair import DeclaredIntervalStatus, classify_declared_interval


@dataclass
class OSMParseResult:
    buildings: list[NormalizedBuildingRecord] = field(default_factory=list)
    parts: list[NormalizedBuildingRecord] = field(default_factory=list)
    deferred_outlines: list[NormalizedBuildingRecord] = field(default_factory=list)
    tombstones: list[NormalizedBuildingRecord] = field(default_factory=list)
    uncertain: list[NormalizedBuildingRecord] = field(default_factory=list)
    incomplete_relations: list[dict[str, Any]] = field(default_factory=list)
    dropped_records: list[dict[str, Any]] = field(default_factory=list)
    stats: dict[str, int] = field(default_factory=dict)


def _node_key_from_lonlat(lon: float, lat: float) -> tuple[int, int]:
    """Quantized 1e-7 deg coordinate key (~1 cm) for Overpass `out geom;` fallback."""
    return (int(round(lon * 1e7)), int(round(lat * 1e7)))


def _stitch_open_chains_into_rings(
    chains: list[list[tuple[Any, tuple[float, float]]]],
) -> list[list[tuple[float, float]]]:
    rings, _ = _stitch_open_chains_with_stats(chains)
    return rings


def _stitch_open_chains_with_stats(
    chains: list[list[tuple[Any, tuple[float, float]]]],
) -> tuple[list[list[tuple[float, float]]], int]:
    """Assemble closed rings from fragmented open or closed chains by matching endpoint node keys.

    Handles arbitrary chain ordering and reversed way orientations. Open chains that cannot
    form a closed ring are discarded rather than auto-closed, and counted in ``unstitched``.
    """
    closed_rings: list[list[tuple[float, float]]] = []
    open_chains: list[list[tuple[Any, tuple[float, float]]]] = []
    unstitched = 0

    for ch in chains:
        if len(ch) < 2:
            unstitched += 1
            continue
        if ch[0][0] == ch[-1][0]:
            if len(ch) >= 4:
                closed_rings.append([pt for _, pt in ch])
            else:
                unstitched += 1
        else:
            open_chains.append(list(ch))

    # Iteratively stitch open chains sharing an endpoint key
    used = [False] * len(open_chains)
    for start_idx in range(len(open_chains)):
        if used[start_idx]:
            continue
        used[start_idx] = True
        ring = list(open_chains[start_idx])

        while True:
            if ring[0][0] == ring[-1][0]:
                if len(ring) >= 4:
                    closed_rings.append([pt for _, pt in ring])
                else:
                    unstitched += 1
                break

            head_k = ring[0][0]
            tail_k = ring[-1][0]
            matched = False
            for j in range(len(open_chains)):
                if used[j]:
                    continue
                cand = open_chains[j]
                c_head = cand[0][0]
                c_tail = cand[-1][0]
                if c_head == tail_k:
                    ring.extend(cand[1:])
                    used[j] = True
                    matched = True
                    break
                if c_tail == tail_k:
                    rev = list(reversed(cand))
                    ring.extend(rev[1:])
                    used[j] = True
                    matched = True
                    break
                if c_tail == head_k:
                    ring = cand[:-1] + ring
                    used[j] = True
                    matched = True
                    break
                if c_head == head_k:
                    rev = list(reversed(cand))
                    ring = rev[:-1] + ring
                    used[j] = True
                    matched = True
                    break
            if not matched:
                # Unclosed fragmented way: do not invent a closing wall
                unstitched += 1
                break

    return closed_rings, unstitched


def _rings_to_projected_polygons(
    outer_rings_ll: list[list[tuple[float, float]]],
    inner_rings_ll: list[list[tuple[float, float]]],
    transformer: pyproj.Transformer,
    origin_e: float,
    origin_n: float,
    min_area_m2: float,
    unit_to_m: float = 1.0,
    dropped_inner_counter: list[int] | None = None,
) -> list[Polygon]:
    """Project stitched lon/lat rings to local metric coords, preserving ALL valid make_valid components."""
    def _proj_ring(ring_ll: list[tuple[float, float]]) -> list[Polygon]:
        arr = np.asarray(ring_ll, dtype=np.float64)
        if len(arr) < 4:
            return []
        e, n = transformer.transform(arr[:, 0], arr[:, 1])
        xy = np.column_stack([e * unit_to_m - origin_e, n * unit_to_m - origin_n])
        if not np.allclose(xy[0], xy[-1], rtol=0.0, atol=1e-9):
            return []
        try:
            p = Polygon(xy)
            if not p.is_valid:
                p = make_valid(p)
            ps = extract_polygons(p, min_area=min_area_m2)
            # Deterministic component ordering: (minx, miny, maxx, maxy, -area, wkb)
            ps.sort(key=lambda q: (round(q.bounds[0], 4), round(q.bounds[1], 4), round(q.bounds[2], 4), round(q.bounds[3], 4), -round(q.area, 6), q.wkb))
            return ps
        except Exception:
            return []

    outers: list[Polygon] = []
    for r in outer_rings_ll:
        outers.extend(_proj_ring(r))
    if not outers:
        return []
    inners: list[Polygon] = []
    for r in inner_rings_ll:
        ps_in = _proj_ring(r)
        if ps_in:
            inners.extend(ps_in)
        elif dropped_inner_counter is not None:
            dropped_inner_counter[0] += 1
    if not inners:
        return outers

    # Sort outers smallest-first so nested island-in-hole assigns each hole to its immediate enclosing outer
    outers.sort(key=lambda p: p.area)
    holes_by_outer: dict[int, list[Polygon]] = defaultdict(list)
    for hp in inners:
        assigned = False
        for idx, op in enumerate(outers):
            # Require full containment (not merely representative_point) so out-of-bounds inner rings
            # cannot silently carve away valid outer area.
            if op.area > hp.area and op.covers(hp):
                holes_by_outer[idx].append(hp)
                assigned = True
                break
        if not assigned and dropped_inner_counter is not None:
            dropped_inner_counter[0] += 1

    result: list[Polygon] = []
    for idx, op in enumerate(outers):
        hs = holes_by_outer.get(idx)
        if not hs:
            result.append(op)
        else:
            diff = op.difference(unary_union(hs))
            result.extend(extract_polygons(diff, min_area=min_area_m2))
    result.sort(key=lambda q: (round(q.bounds[0], 4), round(q.bounds[1], 4), round(q.bounds[2], 4), round(q.bounds[3], 4), -round(q.area, 6), q.wkb))
    return result


def _aux_missing(mapping: dict[str, Any], key: str) -> bool:
    """Return True only if ``key`` is genuinely absent/None/empty (NEVER treats numeric 0.0 as missing)."""
    if key not in mapping:
        return True
    v = mapping[key]
    if v is None:
        return True
    if isinstance(v, (list, tuple, dict, str)) and len(v) == 0:
        return True
    return False


def merge_two_osm_elements(prev: dict[str, Any], el: dict[str, Any]) -> dict[str, Any]:
    """Merge two snapshots of the same OSM element without letting skeletons strip tags/members or overwrite 0.0 coords."""
    ver_new = int(el.get("version") or 0)
    ver_old = int(prev.get("version") or 0)
    aux_keys = ("nodes", "geometry", "members", "lat", "lon", "center", "bounds")

    if ver_new != ver_old:
        newer, older = (el, prev) if ver_new > ver_old else (prev, el)
        cand = dict(newer)
        if "tags" not in newer and older.get("tags"):
            cand["tags"] = dict(older["tags"])
        for aux_k in aux_keys:
            if _aux_missing(cand, aux_k) and not _aux_missing(older, aux_k):
                cand[aux_k] = older[aux_k]
        return cand

    # Same version (including unversioned 0): prefer richer payload and union tags non-destructively
    tags_old = dict(prev.get("tags") or {})
    tags_new = dict(el.get("tags") or {})
    score_new = (
        len(tags_new),
        len(el.get("members") or el.get("nodes") or el.get("geometry") or ()),
        int(el.get("lat") is not None and el.get("lon") is not None),
    )
    score_old = (
        len(tags_old),
        len(prev.get("members") or prev.get("nodes") or prev.get("geometry") or ()),
        int(prev.get("lat") is not None and prev.get("lon") is not None),
    )
    if score_new > score_old or (score_new == score_old and json.dumps(el, sort_keys=True) > json.dumps(prev, sort_keys=True)):
        winner, loser = el, prev
        merged_tags = {**tags_old, **tags_new}
    else:
        winner, loser = prev, el
        merged_tags = {**tags_new, **tags_old}

    cand = dict(winner)
    if merged_tags:
        cand["tags"] = merged_tags
    for aux_k in aux_keys:
        if _aux_missing(cand, aux_k) and not _aux_missing(loser, aux_k):
            cand[aux_k] = loser[aux_k]
    return cand


def merge_osm_element_snapshots(elements: Sequence[dict[str, Any]]) -> dict[tuple[str, int], dict[str, Any]]:
    """Deduplicate OSM elements across tiles/snapshots by highest version and richest non-skeleton payload."""
    merged: dict[tuple[str, int], dict[str, Any]] = {}
    duplicates: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for el in elements:
        etype = el.get("type")
        eid = el.get("id")
        if etype not in ("node", "way", "relation") or eid is None:
            continue
        key = (str(etype), int(eid))
        if key in merged:
            duplicates.setdefault(key, [merged[key]]).append(el)
        else:
            merged[key] = el
    # Fold duplicates oldest first so borrowed tags cannot mask a later full version.
    for key, snapshots in duplicates.items():
        snapshots.sort(key=lambda e: (int(e.get("version") or 0), json.dumps(e, sort_keys=True)))
        merged[key] = snapshots[0]
        for el in snapshots[1:]:
            merged[key] = merge_two_osm_elements(merged[key], el)
    return merged


_merge_element_snapshots = merge_osm_element_snapshots


def parse_osm_object_graph(
    elements: Sequence[dict[str, Any]],
    domain_spec: DomainSpec,
    *,
    source_name: str = "osm",
    part_source_name: str = "osm_part",
    floor_height_model: FloorHeightModel | None = None,
    min_bldg_area_m2: float = 12.0,
    min_part_area_m2: float = 4.0,
    height_min_m: float = 2.0,
    height_plausibility_max_m: float = 900.0,
    uncovered_outline_policy: str = "exclude_when_parts_present",
) -> OSMParseResult:
    """Parse raw Overpass/OSM JSON elements via full Node -> Way -> Multipolygon -> Building Relation graph."""
    fhm = floor_height_model or FloorHeightModel()
    local_tf = domain_spec.local_transform
    to_proj = pyproj.Transformer.from_crs("EPSG:4326", local_tf.horizontal_crs, always_xy=True)
    origin_e = float(local_tf.origin_easting_m)
    origin_n = float(local_tf.origin_northing_m)
    unit_to_m = float(local_tf.horizontal_unit_to_m)

    by_key = _merge_element_snapshots(elements)

    # 1. Node table
    nodes: dict[int, tuple[float, float]] = {}
    for (etype, eid), el in by_key.items():
        if etype == "node" and el.get("lon") is not None and el.get("lat") is not None:
            nodes[eid] = (float(el["lon"]), float(el["lat"]))

    # 2. Way chain extractor (preserving node IDs — NEVER auto-closing open ways!)
    #    Supports Overpass `out geom;` ways carrying both `nodes` and complete inline `geometry`
    #    when separate node elements are absent, while failing closed on missing/truncated points.
    def _way_chain(way_el: dict[str, Any]) -> list[tuple[Any, tuple[float, float]]]:
        nids = way_el.get("nodes") or []
        if nids:
            pts = []
            all_found = True
            for nid in nids:
                coord = nodes.get(int(nid))
                if coord is None:
                    all_found = False
                    break
                pts.append((int(nid), coord))
            if all_found:
                return pts
        geom_pts = way_el.get("geometry") or []
        if geom_pts:
            if nids and len(geom_pts) != len(nids):
                # Incomplete inline geometry relative to declared node list: fail closed
                return []
            pts = []
            for idx_p, p in enumerate(geom_pts):
                if not isinstance(p, dict) or p.get("lon") is None or p.get("lat") is None:
                    # Incomplete inline geometry: fail closed rather than fabricating a chord edge
                    return []
                lon, lat = float(p["lon"]), float(p["lat"])
                nkey: Any = int(nids[idx_p]) if nids else _node_key_from_lonlat(lon, lat)
                pts.append((nkey, (lon, lat)))
            return pts
        return []

    def _member_chain(mem: dict[str, Any]) -> list[tuple[Any, tuple[float, float]]]:
        if mem.get("type") == "way":
            ref_id = mem.get("ref")
            if ref_id is not None and ("way", int(ref_id)) in by_key:
                ch = _way_chain(by_key[("way", int(ref_id))])
                if ch:
                    return ch
            geom_pts = mem.get("geometry") or []
            if geom_pts:
                pts = []
                for p in geom_pts:
                    if not isinstance(p, dict) or p.get("lon") is None or p.get("lat") is None:
                        return []
                    lon, lat = float(p["lon"]), float(p["lat"])
                    pts.append((_node_key_from_lonlat(lon, lat), (lon, lat)))
                return pts
        return []

    # 3. Geometry builder for any Way or Multipolygon Relation (with strict relation member auditing)
    geom_cache: dict[tuple[str, int], list[Polygon]] = {}
    multipolygon_defects: dict[int, dict[str, Any]] = {}
    dropped_inner_counter = [0]
    req_ext = domain_spec.requested_aoi_local
    req_aoi_poly = Polygon(
        [(req_ext.xmin, req_ext.ymin), (req_ext.xmax, req_ext.ymin), (req_ext.xmax, req_ext.ymax), (req_ext.xmin, req_ext.ymax)]
    )

    def _reconstruct_polygons(etype: str, eid: int, min_area: float) -> list[Polygon]:
        key = (etype, eid)
        if key in geom_cache:
            return [p for p in geom_cache[key] if p.area >= min_area]
        el = by_key.get(key)
        if el is None:
            return []
        tags = el.get("tags") or {}
        if etype == "way":
            ch = _way_chain(el)
            # A standalone building way must already be closed (first node == last node, >= 4 nodes)
            if len(ch) < 4 or ch[0][0] != ch[-1][0]:
                geom_cache[key] = []
                return []
            polys = _rings_to_projected_polygons(
                [[pt for _, pt in ch]],
                [],
                to_proj,
                origin_e,
                origin_n,
                min_area_m2=1e-4,
                unit_to_m=unit_to_m,
            )
            geom_cache[key] = polys
            return [p for p in polys if p.area >= min_area]

        if etype == "relation" and tags.get("type") == "multipolygon":
            outer_chains: list[list[tuple[Any, tuple[float, float]]]] = []
            inner_chains: list[list[tuple[Any, tuple[float, float]]]] = []
            missing_outer_refs: list[str] = []
            missing_inner_refs: list[str] = []
            declared_way_members = 0
            for mem in el.get("members") or []:
                if mem.get("type") != "way":
                    continue
                declared_way_members += 1
                role = str(mem.get("role") or "outer").strip().lower()
                ref_label = f"way/{mem.get('ref')}"
                ch = _member_chain(mem)
                if len(ch) < 2:
                    if role == "inner":
                        missing_inner_refs.append(ref_label)
                    else:
                        missing_outer_refs.append(ref_label)
                    continue
                if role == "inner":
                    inner_chains.append(ch)
                else:
                    outer_chains.append(ch)

            outer_rings, unstitched_outer = _stitch_open_chains_with_stats(outer_chains)
            inner_rings, unstitched_inner = _stitch_open_chains_with_stats(inner_chains)

            if missing_outer_refs or missing_inner_refs or unstitched_outer > 0 or unstitched_inner > 0:
                prov_outers = _rings_to_projected_polygons(
                    outer_rings,
                    [],
                    to_proj,
                    origin_e,
                    origin_n,
                    min_area_m2=min_part_area_m2,
                    unit_to_m=unit_to_m,
                )
                in_req = any(p.intersects(req_aoi_poly) for p in prov_outers) if prov_outers else True
                multipolygon_defects[eid] = {
                    "relation_id": f"relation/{eid}",
                    "relation_type": "multipolygon",
                    "name": str(tags.get("name") or tags.get("name:en") or "").strip(),
                    "declared_members": declared_way_members,
                    "resolved_members": declared_way_members - len(missing_outer_refs) - len(missing_inner_refs),
                    "missing_outer_refs": missing_outer_refs,
                    "missing_inner_refs": missing_inner_refs,
                    "unstitched_outer_chains": unstitched_outer,
                    "unstitched_inner_chains": unstitched_inner,
                    "in_requested_aoi": in_req,
                    "decision": "quarantined_incomplete_multipolygon",
                }
                # Do not silently emit a courtyard-filled or missing-outer multipolygon
                geom_cache[key] = []
                return []

            polys = _rings_to_projected_polygons(
                outer_rings,
                inner_rings,
                to_proj,
                origin_e,
                origin_n,
                min_area_m2=1e-4,
                unit_to_m=unit_to_m,
                dropped_inner_counter=dropped_inner_counter,
            )
            geom_cache[key] = polys
            return [p for p in polys if p.area >= min_area]

        return []

    # 4. Inspect `type=building` relations to build explicit parent-part & outline graph
    part_parent_by_member: dict[tuple[str, int], str] = {}
    part_role_by_member: dict[tuple[str, int], str] = {}
    outline_parent_id_by_member: dict[tuple[str, int], str] = {}
    relation_tags_by_member: dict[tuple[str, int], dict[str, Any]] = {}
    building_rel_specs: list[dict[str, Any]] = []
    n_building_rels = 0
    n_multipolygon_rels = 0
    mp_outer_rel_info: dict[int, list[tuple[int, bool]]] = defaultdict(list)
    mp_outer_way_refs_by_rel: dict[int, list[int]] = defaultdict(list)

    for (etype, eid), el in by_key.items():
        if etype != "relation":
            continue
        tags = el.get("tags") or {}
        rtype = str(tags.get("type") or "").strip().lower()
        if rtype == "multipolygon":
            n_multipolygon_rels += 1
            mp_has_bldg = bool(tags.get("building")) and str(tags.get("building")).strip().lower() != "no"
            mp_has_part = bool(tags.get("building:part")) and str(tags.get("building:part")).strip().lower() != "no"
            if mp_has_bldg or mp_has_part:
                mp_is_part = mp_has_part and not mp_has_bldg
                for mem in el.get("members") or []:
                    if mem.get("type") == "way" and mem.get("ref") is not None:
                        mrole_mp = str(mem.get("role") or "outer").strip().lower()
                        if mrole_mp in ("outer", ""):
                            wref = int(mem["ref"])
                            mp_outer_rel_info[wref].append((int(eid), mp_is_part))
                            mp_outer_way_refs_by_rel[int(eid)].append(wref)
            continue
        if rtype != "building":
            continue

        n_building_rels += 1
        rel_key = f"relation/{eid}"
        rel_outlines: list[tuple[str, int]] = []
        rel_parts: list[tuple[str, int]] = []

        for mem in el.get("members") or []:
            mt = mem.get("type")
            mref = mem.get("ref")
            if mt not in ("way", "relation") or mref is None:
                continue
            mkey = (str(mt), int(mref))
            mrole = str(mem.get("role") or "").strip().lower()
            if mrole == "outline":
                rel_outlines.append(mkey)
                part_role_by_member[mkey] = "outline"
                relation_tags_by_member[mkey] = tags
            elif mrole == "part":
                rel_parts.append(mkey)
                part_role_by_member[mkey] = "part"
                relation_tags_by_member[mkey] = tags

        # Parent ID is the first outline key if present, else the building relation itself
        parent_id = (
            f"{rel_outlines[0][0]}/{rel_outlines[0][1]}" if rel_outlines else rel_key
        )
        building_rel_specs.append(
            {
                "relation_id": rel_key,
                "parent_id": parent_id,
                "name": str(tags.get("name") or tags.get("name:en") or "").strip(),
                "outlines": rel_outlines,
                "parts": rel_parts,
            }
        )
        if rel_parts:
            for ok in rel_outlines:
                outline_parent_id_by_member[ok] = parent_id
            for pk in rel_parts:
                part_parent_by_member[pk] = parent_id

    # 5. Normalize elements into NormalizedBuildingRecord objects
    res = OSMParseResult()
    halo = domain_spec.acquisition_halo_local
    halo_poly = Polygon(
        [(halo.xmin, halo.ymin), (halo.xmax, halo.ymin), (halo.xmax, halo.ymax), (halo.xmin, halo.ymax)]
    )

    ambiguous_heights = 0
    plausibility_flagged = 0
    outlines_superseded_by_rel_parts = 0
    mp_outer_ways_superseded = 0
    incomplete_rel_fallbacks = 0
    dropped_malformed_ways = 0
    dropped_below_min_area = 0
    deferred_outlines: list[tuple[tuple[str, int], str, list[NormalizedBuildingRecord]]] = []

    for (etype, eid), el in sorted(by_key.items()):
        if etype == "node":
            continue
        tags = dict(el.get("tags") or {})
        if etype == "relation" and str(tags.get("type") or "").strip().lower() == "building":
            continue

        # Inherit missing top-level metadata (e.g. name, building class) from parent building relation
        rel_tags = relation_tags_by_member.get((etype, eid))
        if rel_tags:
            for inherit_k in ("name", "building"):
                if not tags.get(inherit_k) and rel_tags.get(inherit_k):
                    tags[inherit_k] = rel_tags[inherit_k]

        has_bldg = bool(tags.get("building")) and str(tags.get("building")).strip().lower() != "no"
        has_part = bool(tags.get("building:part")) and str(tags.get("building:part")).strip().lower() != "no"
        mrole = part_role_by_member.get((etype, eid))

        # Check explicit tombstone non-building tags even if building=no/demolished
        bval_raw = str(tags.get("building") or "").strip().lower()
        is_demolished_tag = bval_raw in ("no", "demolished", "razed", "destroyed", "ruins")

        if not (has_bldg or has_part or mrole in ("part", "outline") or is_demolished_tag):
            continue

        # Determine whether this element acts as a part vs building outline
        if mrole == "part":
            is_part = True
        elif mrole == "outline":
            is_part = False
        elif has_part and not has_bldg:
            is_part = True
        elif has_part and has_bldg:
            # Mixed `building` + `building:part` tag on the same element:
            # If it has explicit part height/min_height or belongs to a parent relation, treat as part;
            # otherwise treat as a standalone building outline (never silently drop!).
            is_part = bool(
                (etype, eid) in part_parent_by_member
                or tags.get("min_height") is not None
                or tags.get("building:min_level") is not None
            )
        else:
            is_part = False

        # Suppress legacy/redundant building tags placed directly on an outer-ring way of a validly
        # reconstructed `type=multipolygon` building relation so courtyards are not double-emitted & filled.
        if (
            etype == "way"
            and (eid in mp_outer_rel_info)
            and mrole != "part"
        ):
            superseded_by_mp = False
            for mp_eid, mp_is_part in mp_outer_rel_info[eid]:
                if mp_eid in multipolygon_defects:
                    continue
                if bool(is_part) != bool(mp_is_part):
                    continue
                mp_polys = _reconstruct_polygons("relation", mp_eid, min_area=min_part_area_m2 if mp_is_part else min_bldg_area_m2)
                if mp_polys and any(p.interiors for p in mp_polys):
                    superseded_by_mp = True
                    break
                if mp_polys:
                    # Even without inner holes, same-role single-outer multipolygon supersedes its outer way
                    superseded_by_mp = True
                    break
            if superseded_by_mp:
                mp_outer_ways_superseded += 1
                continue

        min_a = min_part_area_m2 if is_part else min_bldg_area_m2
        polys = _reconstruct_polygons(etype, eid, min_area=min_a)
        if not polys:
            cached = geom_cache.get((etype, eid)) or []
            if cached:
                dropped_below_min_area += 1
            elif etype == "way":
                dropped_malformed_ways += 1
                if len(res.dropped_records) < 200:
                    res.dropped_records.append(
                        {
                            "osm_key": f"way/{eid}",
                            "is_part": is_part,
                            "reason": "missing_nodes_or_open_way",
                        }
                    )
            continue

        # Inherit unambiguous height/levels from superseded single outer way when multipolygon relation lacks them
        inherited_outer_lineage: list[dict[str, Any]] = []
        if etype == "relation" and str(tags.get("type") or "").strip().lower() == "multipolygon":
            outer_wrefs = mp_outer_way_refs_by_rel.get(eid, [])
            if len(outer_wrefs) == 1:
                ow_el = by_key.get(("way", outer_wrefs[0]))
                if isinstance(ow_el, dict):
                    ow_tags = ow_el.get("tags") or {}
                    ow_has_bldg = bool(ow_tags.get("building")) and str(ow_tags.get("building")).strip().lower() != "no"
                    ow_has_part = bool(ow_tags.get("building:part")) and str(ow_tags.get("building:part")).strip().lower() != "no"
                    ow_is_part = ow_has_part and not ow_has_bldg
                    if (ow_has_bldg or ow_has_part) and bool(ow_is_part) == bool(is_part):
                        inherited_keys = []
                        for k_inh in ("height", "building:levels", "min_height", "building:min_level"):
                            if (k_inh not in tags or not tags.get(k_inh)) and ow_tags.get(k_inh):
                                tags[k_inh] = ow_tags[k_inh]
                                inherited_keys.append(k_inh)
                        if inherited_keys:
                            inherited_outer_lineage.append(
                                {
                                    "role": "multipolygon_outer_attribute_inheritance",
                                    "dataset": "OpenStreetMap",
                                    "record_id": f"way/{outer_wrefs[0]}",
                                    "inherited_tags": inherited_keys,
                                }
                            )

        ug_state, ug_reason = classify_underground_osm(tags, is_part=is_part)
        neg_kind = infer_negative_kind(ug_reason) if ug_state == UndergroundState.UNDERGROUND_TOMBSTONE else "legacy_unspecified"

        # Parse height, levels, min_height, min_level FIRST, then classify via single-source policy
        h_q = parse_height_m(tags.get("height"))
        if h_q.status == "ambiguous":
            ambiguous_heights += 1
        raw_top_h = h_q.value
        if h_q.note == "non_finite" or h_q.raw.strip().lower().lstrip("+-") in {"nan", "inf", "infinity"}:
            raw_top_h = float("nan")
        p_flag = False
        p_reason = ""
        if raw_top_h is not None and raw_top_h > height_plausibility_max_m:
            # Preserve credible measured heights with explicit review flag
            p_flag = True
            p_reason = f"exceeds_plausibility_max_m({height_plausibility_max_m})"
            plausibility_flagged += 1

        lv_q = parse_numeric_scalar(tags.get("building:levels"))
        levels = lv_q.value if (lv_q.value is not None and 1.0 <= lv_q.value <= 200.0) else None
        func_cls = classify_function(tags.get("building"), tags.get("building:part"))

        mh_q = parse_height_m(tags.get("min_height"))
        raw_mh_val: float | None = (
            float(mh_q.value) if (mh_q.value is not None and mh_q.value != 0.0) else None
        )
        raw_mh = raw_mh_val if raw_mh_val is not None else 0.0
        bot_origin = "explicit_min_height" if raw_mh_val is not None else "ground"
        if raw_mh_val is None and mh_q.value is None:
            min_lv_q = parse_numeric_scalar(tags.get("building:min_level"))
            if min_lv_q.value is not None and min_lv_q.value >= 1.0:
                raw_mh = float(min_lv_q.value) * fhm.floor_height_m(func_cls)
                raw_mh_val = raw_mh
                bot_origin = "explicit_min_level"

        top_origin = "explicit_height" if raw_top_h is not None else ("explicit_levels" if levels is not None else "missing")
        est_top_for_cls = raw_top_h if raw_top_h is not None else (
            levels * fhm.floor_height_m(func_cls) if levels is not None else None
        )
        iv_cls = classify_declared_interval(
            raw_top_m=est_top_for_cls,
            raw_bottom_m=raw_mh_val,
            top_origin=top_origin,
            bottom_origin=bot_origin,
            min_ground_building_height_m=height_min_m,
        )
        h_exact = iv_cls.accepted_top_m if raw_top_h is not None else None
        mh = iv_cls.accepted_min_height_m

        osm_key = f"{etype}/{eid}"
        src_label = part_source_name if is_part else source_name
        parent_id = part_parent_by_member.get((etype, eid))
        ver = int(el["version"]) if el.get("version") is not None else None
        name = str(tags.get("name") or tags.get("name:en") or "").strip()

        cached_all_polys = geom_cache.get((etype, eid)) or polys
        total_valid_area_el = sum(float(p.area) for p in cached_all_polys)
        kept_area_el = sum(float(p.area) for p in polys)
        if len(cached_all_polys) > len(polys):
            dropped_below_min_area += (len(cached_all_polys) - len(polys))

        recs_for_el: list[NormalizedBuildingRecord] = []
        for p_idx, poly in enumerate(polys):
            if not poly.intersects(halo_poly):
                continue
            comp_share_area = float(poly.area) if len(polys) > 1 else total_valid_area_el
            lineage_list: list[dict[str, Any]] = [{"dataset": "OpenStreetMap", "record_id": osm_key, "version": ver}]
            if inherited_outer_lineage:
                lineage_list.extend(dict(x) for x in inherited_outer_lineage)
            rec = NormalizedBuildingRecord(
                src_id=f"{src_label}:{osm_key}" if len(polys) == 1 else f"{src_label}:{osm_key}#{p_idx}",
                source=src_label,
                geom=poly,
                osm_key=osm_key,
                parent_id=parent_id,
                is_part=is_part,
                member_role=mrole,
                version=ver,
                name=name,
                func_cls=func_cls,
                h_exact_m=h_exact,
                raw_top_height_m=raw_top_h,
                h_raw=h_q.raw,
                h_unit=h_q.unit,
                h_parse_status=h_q.status,
                height_origin_source=src_label if h_exact is not None else None,
                levels=levels,
                levels_origin_source=src_label if levels is not None else None,
                min_height_m=mh,
                raw_min_height_m=raw_mh,
                min_height_raw=mh_q.raw,
                vertical_evidence_status=iv_cls.status.value,
                top_origin=top_origin,
                bottom_origin=bot_origin,
                underground_state=ug_state,
                underground_reason=ug_reason,
                negative_kind=neg_kind,
                source_object_id=osm_key,
                component_index=p_idx,
                osm_candidate_keys=(osm_key,),
                input_valid_area_m2=comp_share_area,
                source_lineage=lineage_list,
                is_osm_derived=True,
                plausibility_flagged=p_flag,
                plausibility_reason=p_reason,
                tags=tags,
            )
            recs_for_el.append(rec)

        if not recs_for_el:
            continue

        # Defer outlines that belong to a `type=building` relation until ALL declared parts are verified
        if (
            (not is_part)
            and ug_state == UndergroundState.ABOVE_GROUND
            and ((etype, eid) in outline_parent_id_by_member)
            and uncovered_outline_policy == "exclude_when_parts_present"
        ):
            deferred_outlines.append(((etype, eid), outline_parent_id_by_member[(etype, eid)], recs_for_el))
            continue

        for rec in recs_for_el:
            if ug_state == UndergroundState.UNDERGROUND_TOMBSTONE:
                res.tombstones.append(rec)
            elif ug_state == UndergroundState.UNCERTAIN:
                res.uncertain.append(rec)
            elif is_part:
                res.parts.append(rec)
            else:
                res.buildings.append(rec)

    # Audit multipolygon relation defects (missing outer/inner members or unstitched rings)
    for mp_eid in sorted(multipolygon_defects.keys()):
        res.incomplete_relations.append(multipolygon_defects[mp_eid])

    # Audit `type=building` relations for truly missing or unreconstructable members
    # (distinguishing absent/broken/open members from valid members filtered by min_part_area_m2 or halo).
    deferred_by_parent = {rel_pid for _ok, rel_pid, _recs in deferred_outlines}
    incomplete_building_parents: set[str] = set()
    for spec in building_rel_specs:
        rel_parts = spec["parts"]
        rel_outlines = spec["outlines"]
        if not rel_parts and not rel_outlines:
            continue
        missing_part_refs: list[str] = []
        missing_outline_refs: list[str] = []
        any_valid_member = False
        any_in_req = False
        for mt, mid in rel_parts:
            raw_polys = _reconstruct_polygons(mt, mid, min_area=1e-4)
            if not raw_polys:
                missing_part_refs.append(f"{mt}/{mid}")
            else:
                any_valid_member = True
                if not any_in_req and any(p.intersects(req_aoi_poly) for p in raw_polys):
                    any_in_req = True
        for mt, mid in rel_outlines:
            raw_polys = _reconstruct_polygons(mt, mid, min_area=1e-4)
            if not raw_polys:
                missing_outline_refs.append(f"{mt}/{mid}")
            else:
                any_valid_member = True
                if not any_in_req and any(p.intersects(req_aoi_poly) for p in raw_polys):
                    any_in_req = True

        if missing_part_refs or missing_outline_refs:
            pid = spec["parent_id"]
            if missing_part_refs:
                incomplete_building_parents.add(pid)
            in_req = any_in_req if any_valid_member else True
            has_def_outline = pid in deferred_by_parent
            if missing_part_refs:
                decision = (
                    "fallback_to_outline_incomplete_parts"
                    if has_def_outline
                    else "incomplete_parts_no_outline"
                )
            elif rel_parts:
                decision = "missing_outline_parts_kept"
            else:
                decision = "missing_outline_no_parts"
            res.incomplete_relations.append(
                {
                    "relation_id": spec["relation_id"],
                    "relation_type": "building",
                    "parent_id": pid,
                    "name": spec["name"],
                    "declared_members": len(rel_parts) + len(rel_outlines),
                    "resolved_members": (len(rel_parts) - len(missing_part_refs))
                    + (len(rel_outlines) - len(missing_outline_refs)),
                    "declared_parts": len(rel_parts),
                    "resolved_parts": len(rel_parts) - len(missing_part_refs),
                    "missing_part_refs": missing_part_refs,
                    "missing_outline_refs": missing_outline_refs,
                    "in_requested_aoi": in_req,
                    "decision": decision,
                }
            )

    # Resolve deferred outlines ONLY when ALL declared parts are complete and >= 1 valid above-ground part exists
    reconstructed_part_parents = {p.parent_id for p in res.parts if p.parent_id}
    fallback_outline_parents: set[str] = set()
    for _okey, rel_pid, recs_for_el in deferred_outlines:
        if (rel_pid in reconstructed_part_parents) and (rel_pid not in incomplete_building_parents):
            outlines_superseded_by_rel_parts += 1
            for r_out in recs_for_el:
                r_out.tags["relation_parent_id"] = rel_pid
            res.deferred_outlines.extend(recs_for_el)
        else:
            incomplete_rel_fallbacks += 1
            fallback_outline_parents.add(rel_pid)
            res.buildings.extend(recs_for_el)

    # Drop partial parts when falling back to the intact parent outline to avoid mixed partial stacks
    if fallback_outline_parents:
        res.parts = [p for p in res.parts if p.parent_id not in fallback_outline_parents]

    n_inc_in_domain = sum(1 for r in res.incomplete_relations if r.get("in_requested_aoi"))
    res.stats = {
        "input_elements_deduped": len(by_key),
        "nodes": len(nodes),
        "multipolygon_relations": n_multipolygon_rels,
        "building_relations": n_building_rels,
        "outlines_superseded_by_rel_parts": outlines_superseded_by_rel_parts,
        "mp_outer_ways_superseded": mp_outer_ways_superseded,
        "incomplete_building_relations_fallback_to_outline": incomplete_rel_fallbacks,
        "incomplete_relations_total": len(res.incomplete_relations),
        "incomplete_relations_in_domain": n_inc_in_domain,
        "dropped_malformed_ways": dropped_malformed_ways,
        "dropped_below_min_area": dropped_below_min_area,
        "multipolygon_degenerate_inner_rings": int(dropped_inner_counter[0]),
        "buildings_kept": len(res.buildings),
        "parts_kept": len(res.parts),
        "deferred_outlines": len(res.deferred_outlines),
        "tombstones": len(res.tombstones),
        "uncertain": len(res.uncertain),
        "ambiguous_height_tags": ambiguous_heights,
        "plausibility_flagged_heights": plausibility_flagged,
    }
    return res
