"""Full OSM object-graph parser: Node -> Way -> Multipolygon Ring Assembly -> type=building Relation.

Implements Astra audit §3.2 P0 correction:
- NEVER auto-closes open ways into bogus polygons;
- Stitches fragmented open member ways into closed outer/inner rings by shared node identity
  (handling reversed way directions and nested outer-inside-inner islands!);
- Reconstructs ``type=building`` relations preserving ``outline`` and ``part`` roles,
  including parts extending outside their parent outline (per OSM Simple 3D Buildings);
- Resolves duplicate snapshots by highest ``version`` (then richest tags), NOT first encounter;
- Properly handles mixed ``building`` + ``building:part`` tags and explicit uncovered-outline policy;
- Treats ``height`` as top relative to ground and ``min_height`` as bottom relative to ground (never adds them);
- Configurable height plausibility threshold (preserves credible measured heights above threshold with evidence flag).
"""
from __future__ import annotations

from collections import defaultdict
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
from geo2cfd.ingest.schema import NormalizedBuildingRecord, classify_underground_osm
from geo2cfd.ingest.units import FloorHeightModel, classify_function, parse_height_m, parse_numeric_scalar


@dataclass
class OSMParseResult:
    buildings: list[NormalizedBuildingRecord] = field(default_factory=list)
    parts: list[NormalizedBuildingRecord] = field(default_factory=list)
    tombstones: list[NormalizedBuildingRecord] = field(default_factory=list)
    uncertain: list[NormalizedBuildingRecord] = field(default_factory=list)
    stats: dict[str, int] = field(default_factory=dict)


def _node_key_from_lonlat(lon: float, lat: float) -> tuple[int, int]:
    """Quantized 1e-7 deg coordinate key (~1 cm) for Overpass `out geom;` fallback."""
    return (int(round(lon * 1e7)), int(round(lat * 1e7)))


def _stitch_open_chains_into_rings(
    chains: list[list[tuple[Any, tuple[float, float]]]],
) -> list[list[tuple[float, float]]]:
    """Assemble closed rings from fragmented open or closed chains by matching endpoint node keys.

    Handles arbitrary chain ordering and reversed way orientations. Open chains that cannot
    form a closed ring are cleanly discarded rather than falsely auto-closed!
    """
    closed_rings: list[list[tuple[float, float]]] = []
    open_chains: list[list[tuple[Any, tuple[float, float]]]] = []

    for ch in chains:
        if len(ch) < 2:
            continue
        if ch[0][0] == ch[-1][0]:
            if len(ch) >= 4:
                closed_rings.append([pt for _, pt in ch])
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
                # Unclosed fragmented way -> DO NOT invent closing wall!
                break

    return closed_rings


def _rings_to_projected_polygons(
    outer_rings_ll: list[list[tuple[float, float]]],
    inner_rings_ll: list[list[tuple[float, float]]],
    transformer: pyproj.Transformer,
    origin_e: float,
    origin_n: float,
    min_area_m2: float,
    unit_to_m: float = 1.0,
) -> list[Polygon]:
    """Project stitched lon/lat rings to local metric coords and assign holes to containing shells."""
    def _proj_ring(ring_ll: list[tuple[float, float]]) -> Polygon | None:
        arr = np.asarray(ring_ll, dtype=np.float64)
        if len(arr) < 4:
            return None
        e, n = transformer.transform(arr[:, 0], arr[:, 1])
        xy = np.column_stack([e * unit_to_m - origin_e, n * unit_to_m - origin_n])
        if not np.allclose(xy[0], xy[-1], rtol=0.0, atol=1e-9):
            return None
        try:
            p = Polygon(xy)
            if not p.is_valid:
                p = make_valid(p)
            ps = extract_polygons(p, min_area=min_area_m2)
            return max(ps, key=lambda q: q.area) if ps else None
        except Exception:
            return None

    outers = [p for r in outer_rings_ll if (p := _proj_ring(r)) is not None]
    if not outers:
        return []
    inners = [p for r in inner_rings_ll if (p := _proj_ring(r)) is not None]
    if not inners:
        return outers

    # Sort outers smallest-first so nested island-in-hole assigns each hole to its immediate enclosing outer
    outers.sort(key=lambda p: p.area)
    holes_by_outer: dict[int, list[Polygon]] = defaultdict(list)
    for hp in inners:
        rp = hp.representative_point()
        for idx, op in enumerate(outers):
            if op.contains(rp) and op.area > hp.area:
                holes_by_outer[idx].append(hp)
                break

    result: list[Polygon] = []
    for idx, op in enumerate(outers):
        hs = holes_by_outer.get(idx)
        if not hs:
            result.append(op)
        else:
            diff = op.difference(unary_union(hs))
            result.extend(extract_polygons(diff, min_area=min_area_m2))
    return result


def _merge_element_snapshots(elements: Sequence[dict[str, Any]]) -> dict[tuple[str, int], dict[str, Any]]:
    """Deduplicate OSM elements across snapshots by highest version, then richest payload."""
    merged: dict[tuple[str, int], dict[str, Any]] = {}
    for el in elements:
        etype = el.get("type")
        eid = el.get("id")
        if etype not in ("node", "way", "relation") or eid is None:
            continue
        key = (str(etype), int(eid))
        prev = merged.get(key)
        if prev is None:
            merged[key] = el
            continue

        ver_new = int(el.get("version") or 0)
        ver_old = int(prev.get("version") or 0)
        if ver_new > ver_old:
            # Merge missing geometry/nodes from prev only if newer snapshot omitted skeleton
            cand = dict(el)
            for aux_k in ("nodes", "geometry", "members", "lat", "lon"):
                if not cand.get(aux_k) and prev.get(aux_k):
                    cand[aux_k] = prev[aux_k]
            merged[key] = cand
        elif ver_new == ver_old:
            # Same version (or unversioned): prefer element with tags/members/geometry
            score_new = (
                len(el.get("tags") or {}),
                len(el.get("members") or el.get("nodes") or el.get("geometry") or ()),
            )
            score_old = (
                len(prev.get("tags") or {}),
                len(prev.get("members") or prev.get("nodes") or prev.get("geometry") or ()),
            )
            if score_new > score_old:
                cand = dict(el)
                for aux_k in ("nodes", "geometry", "members", "lat", "lon"):
                    if not cand.get(aux_k) and prev.get(aux_k):
                        cand[aux_k] = prev[aux_k]
                merged[key] = cand
            else:
                cand = dict(prev)
                if not cand.get("tags") and el.get("tags"):
                    cand["tags"] = el["tags"]
                for aux_k in ("nodes", "geometry", "members", "lat", "lon"):
                    if not cand.get(aux_k) and el.get(aux_k):
                        cand[aux_k] = el[aux_k]
                merged[key] = cand
    return merged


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
    def _way_chain(way_el: dict[str, Any]) -> list[tuple[Any, tuple[float, float]]]:
        nids = way_el.get("nodes") or []
        if nids:
            pts = []
            for nid in nids:
                coord = nodes.get(int(nid))
                if coord is None:
                    return []
                pts.append((int(nid), coord))
            return pts
        geom_pts = way_el.get("geometry") or []
        if geom_pts:
            pts = []
            for p in geom_pts:
                if p is None or p.get("lon") is None or p.get("lat") is None:
                    continue
                lon, lat = float(p["lon"]), float(p["lat"])
                pts.append((_node_key_from_lonlat(lon, lat), (lon, lat)))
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
                return [
                    (_node_key_from_lonlat(float(p["lon"]), float(p["lat"])), (float(p["lon"]), float(p["lat"])))
                    for p in geom_pts
                    if p is not None and p.get("lon") is not None and p.get("lat") is not None
                ]
        return []

    # 3. Geometry builder for any Way or Multipolygon Relation
    geom_cache: dict[tuple[str, int], list[Polygon]] = {}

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
            # A standalone building way MUST already be closed (first node == last node, >= 4 nodes)
            if len(ch) < 4 or ch[0][0] != ch[-1][0]:
                geom_cache[key] = []
                return []
            polys = _rings_to_projected_polygons(
                [[pt for _, pt in ch]],
                [],
                to_proj,
                origin_e,
                origin_n,
                min_area_m2=min_part_area_m2,
                unit_to_m=unit_to_m,
            )
            geom_cache[key] = polys
            return [p for p in polys if p.area >= min_area]

        if etype == "relation" and tags.get("type") == "multipolygon":
            outer_chains: list[list[tuple[Any, tuple[float, float]]]] = []
            inner_chains: list[list[tuple[Any, tuple[float, float]]]] = []
            for mem in el.get("members") or []:
                if mem.get("type") != "way":
                    continue
                role = str(mem.get("role") or "outer").strip().lower()
                ch = _member_chain(mem)
                if len(ch) < 2:
                    continue
                if role == "inner":
                    inner_chains.append(ch)
                else:
                    outer_chains.append(ch)
            outer_rings = _stitch_open_chains_into_rings(outer_chains)
            inner_rings = _stitch_open_chains_into_rings(inner_chains)
            polys = _rings_to_projected_polygons(
                outer_rings,
                inner_rings,
                to_proj,
                origin_e,
                origin_n,
                min_area_m2=min_part_area_m2,
                unit_to_m=unit_to_m,
            )
            geom_cache[key] = polys
            return [p for p in polys if p.area >= min_area]

        return []

    # 4. Inspect `type=building` relations to build explicit parent-part & outline graph!
    part_parent_by_member: dict[tuple[str, int], str] = {}
    part_role_by_member: dict[tuple[str, int], str] = {}
    outline_parent_id_by_member: dict[tuple[str, int], str] = {}
    relation_tags_by_member: dict[tuple[str, int], dict[str, Any]] = {}
    n_building_rels = 0
    n_multipolygon_rels = 0

    for (etype, eid), el in by_key.items():
        if etype != "relation":
            continue
        tags = el.get("tags") or {}
        rtype = str(tags.get("type") or "").strip().lower()
        if rtype == "multipolygon":
            n_multipolygon_rels += 1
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
    incomplete_rel_fallbacks = 0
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

        # Determine whether this element acts as a part vs building outline (Astra §3.2 mixed tag fix!)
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

        min_a = min_part_area_m2 if is_part else min_bldg_area_m2
        polys = _reconstruct_polygons(etype, eid, min_area=min_a)
        if not polys:
            continue

        ug_state, ug_reason = classify_underground_osm(tags, is_part=is_part)

        # Parse height and min_height (NEVER add height + min_height — Astra §3.2!)
        h_q = parse_height_m(tags.get("height"))
        if h_q.status == "ambiguous":
            ambiguous_heights += 1
        h_exact = h_q.value
        p_flag = False
        p_reason = ""
        if h_exact is not None:
            if h_exact < height_min_m:
                h_exact = None
            elif h_exact > height_plausibility_max_m:
                # Preserve credible measured heights with explicit review flag (Astra §3.3!)
                p_flag = True
                p_reason = f"exceeds_plausibility_max_m({height_plausibility_max_m})"
                plausibility_flagged += 1

        lv_q = parse_numeric_scalar(tags.get("building:levels"))
        levels = lv_q.value if (lv_q.value is not None and 1.0 <= lv_q.value <= 200.0) else None
        func_cls = classify_function(tags.get("building"), tags.get("building:part"))

        mh_q = parse_height_m(tags.get("min_height"))
        raw_mh = float(mh_q.value) if (mh_q.value is not None and mh_q.value > 0.0) else 0.0
        if raw_mh == 0.0:
            min_lv_q = parse_numeric_scalar(tags.get("building:min_level"))
            if min_lv_q.value is not None and min_lv_q.value >= 1.0:
                raw_mh = float(min_lv_q.value) * fhm.floor_height_m(func_cls)
        mh = raw_mh if raw_mh >= 1.5 else 0.0

        # Guard: min_height must be strictly below top height (when top height is known)
        h_ref_est = h_exact if h_exact is not None else (
            levels * fhm.floor_height_m(func_cls) if levels is not None else None
        )
        if mh > 0.0 and h_ref_est is not None and (h_ref_est - mh) < 1.5:
            mh = 0.0

        osm_key = f"{etype}/{eid}"
        src_label = part_source_name if is_part else source_name
        parent_id = part_parent_by_member.get((etype, eid))
        ver = int(el["version"]) if el.get("version") is not None else None
        name = str(tags.get("name") or tags.get("name:en") or "").strip()

        recs_for_el: list[NormalizedBuildingRecord] = []
        for p_idx, poly in enumerate(polys):
            if not poly.intersects(halo_poly):
                continue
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
                h_raw=h_q.raw,
                h_unit=h_q.unit,
                h_parse_status=h_q.status,
                height_origin_source=src_label if h_exact is not None else None,
                levels=levels,
                min_height_m=mh,
                raw_min_height_m=raw_mh,
                min_height_raw=mh_q.raw,
                underground_state=ug_state,
                underground_reason=ug_reason,
                source_lineage=[{"dataset": "OpenStreetMap", "record_id": osm_key, "version": ver}],
                is_osm_derived=True,
                plausibility_flagged=p_flag,
                plausibility_reason=p_reason,
                tags=tags,
            )
            recs_for_el.append(rec)

        if not recs_for_el:
            continue

        # Defer outlines that belong to a `type=building` relation until ALL valid parts are reconstructed!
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

    # Resolve deferred outlines ONLY after verifying at least one valid part was actually reconstructed! (P1-6)
    reconstructed_part_parents = {p.parent_id for p in res.parts if p.parent_id}
    for _okey, rel_pid, recs_for_el in deferred_outlines:
        if rel_pid in reconstructed_part_parents:
            outlines_superseded_by_rel_parts += 1
        else:
            incomplete_rel_fallbacks += 1
            res.buildings.extend(recs_for_el)

    res.stats = {
        "input_elements_deduped": len(by_key),
        "nodes": len(nodes),
        "multipolygon_relations": n_multipolygon_rels,
        "building_relations": n_building_rels,
        "outlines_superseded_by_rel_parts": outlines_superseded_by_rel_parts,
        "incomplete_building_relations_fallback_to_outline": incomplete_rel_fallbacks,
        "buildings_kept": len(res.buildings),
        "parts_kept": len(res.parts),
        "tombstones": len(res.tombstones),
        "uncertain": len(res.uncertain),
        "ambiguous_height_tags": ambiguous_heights,
        "plausibility_flagged_heights": plausibility_flagged,
    }
    return res
