"""Versioned Overture Maps Buildings & Building Parts GeoParquet loader.

Key P0/P1 requirements enforced:
- Supports BOTH ``building`` and ``building_part`` datasets, preserving parent ``building_id``
  and complete ``sources`` lineage;
- Explicitly marks Overture building parts as OSM-derived when sourced from OSM (preventing
  false independent corroboration);
- Uses exact bbox OVERLAP filtering (``bbox.xmin <= aoi.xmax and bbox.xmax >= aoi.xmin ...``)
  followed by exact geometry intersection (NO centroid-only filtering!);
- Handles versioned optional columns and typed nulls cleanly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, time as dt_time
from decimal import Decimal
import math
import pathlib
from typing import Any

import numpy as np
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pyproj
import shapely
from shapely import from_wkb, get_coordinates, is_valid as shp_is_valid, make_valid, set_coordinates
from shapely.geometry import Polygon

from geo2cfd.contracts.buildings import UndergroundState
from geo2cfd.contracts.domain import DomainSpec
from geo2cfd.geometry.primitives import extract_polygons
from geo2cfd.ingest.schema import NormalizedBuildingRecord, classify_underground_overture, infer_negative_kind
from geo2cfd.ingest.units import FloorHeightModel, classify_function
from geo2cfd.policies.repair import DeclaredIntervalStatus, classify_declared_interval


@dataclass
class OvertureLoadResult:
    buildings: list[NormalizedBuildingRecord] = field(default_factory=list)
    parts: list[NormalizedBuildingRecord] = field(default_factory=list)
    tombstones: list[NormalizedBuildingRecord] = field(default_factory=list)
    uncertain: list[NormalizedBuildingRecord] = field(default_factory=list)
    stats: dict[str, int] = field(default_factory=dict)


def _sanitize_json_value(val: Any) -> Any:
    """Recursively normalize Arrow/NumPy/datetime scalars into strictly JSON-serializable primitives."""
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, np.generic):
        return _sanitize_json_value(val.item())
    if isinstance(val, (datetime, date, dt_time)):
        return val.isoformat()
    if isinstance(val, Decimal):
        fv = float(val)
        return fv if math.isfinite(fv) else str(val)
    if isinstance(val, (bytes, bytearray, memoryview)):
        return bytes(val).decode("utf-8", errors="replace")
    if isinstance(val, dict):
        return {str(k): _sanitize_json_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_json_value(x) for x in val]
    if hasattr(val, "isoformat") and callable(val.isoformat):
        return str(val.isoformat())
    if hasattr(val, "as_py") and callable(val.as_py):
        return _sanitize_json_value(val.as_py())
    return str(val)


def normalize_all_overture_osm_record_ids(sources_raw: Any) -> tuple[str, ...]:
    """Extract all unique canonical ``way/<id>`` or ``relation/<id>`` keys from Overture ``sources``."""
    if not sources_raw:
        return ()
    out: list[str] = []
    seen: set[str] = set()
    for s in sources_raw:
        if not isinstance(s, dict):
            continue
        if str(s.get("dataset") or "") != "OpenStreetMap":
            continue
        rid = str(s.get("record_id") or "").strip()
        if not rid:
            continue
        base = rid.split("@", 1)[0]
        key = None
        if base.startswith("w") and base[1:].isdigit():
            key = f"way/{base[1:]}"
        elif base.startswith("r") and base[1:].isdigit():
            key = f"relation/{base[1:]}"
        if key and key not in seen:
            seen.add(key)
            out.append(key)
    return tuple(out)


def normalize_overture_osm_record_id(sources_raw: Any) -> str | None:
    """Extract primary canonical ``way/<id>`` or ``relation/<id>`` from Overture ``sources`` list."""
    all_keys = normalize_all_overture_osm_record_ids(sources_raw)
    return all_keys[0] if all_keys else None


def _reproject_geom_to_local(
    geom,
    transformer: pyproj.Transformer,
    origin_e: float,
    origin_n: float,
    unit_to_m: float = 1.0,
):
    coords = get_coordinates(geom)
    if len(coords) == 0:
        return geom
    ux, uy = transformer.transform(coords[:, 0], coords[:, 1])
    return set_coordinates(geom, np.column_stack([ux * unit_to_m - origin_e, uy * unit_to_m - origin_n]))


def _extract_primary_name(names_val: Any) -> str:
    if isinstance(names_val, dict):
        p = names_val.get("primary")
        return str(p).strip() if p else ""
    if isinstance(names_val, str):
        return names_val.strip()
    return ""


def load_overture_parquet(
    parquet_path: pathlib.Path,
    domain_spec: DomainSpec,
    *,
    is_part_dataset: bool = False,
    aoi_lonlat_bbox: tuple[float, float, float, float] | None = None,
    floor_height_model: FloorHeightModel | None = None,
    min_area_m2: float = 12.0,
    height_min_m: float = 2.0,
    height_plausibility_max_m: float = 900.0,
) -> OvertureLoadResult:
    """Load an Overture ``building`` or ``building_part`` GeoParquet file with exact bbox overlap + intersection."""
    fhm = floor_height_model or FloorHeightModel()
    parquet_path = pathlib.Path(parquet_path)
    dataset = ds.dataset(parquet_path, format="parquet")
    avail_cols = set(dataset.schema.names)

    if "geometry" not in avail_cols:
        raise ValueError(f"Overture Parquet {parquet_path.name} missing required `geometry` column.")

    desired = [
        "id",
        "geometry",
        "height",
        "num_floors",
        "num_floors_underground",
        "min_height",
        "min_floor",
        "is_underground",
        "level",
        "class",
        "subtype",
        "names",
        "sources",
        "building_id",
        "bbox",
    ]
    read_cols = [c for c in desired if c in avail_cols]

    # Exact bbox OVERLAP filter: xmin <= AOI.xmax AND xmax >= AOI.xmin AND ...
    flt = None
    if aoi_lonlat_bbox is not None and "bbox" in avail_cols:
        lo0, la0, lo1, la1 = aoi_lonlat_bbox
        bbox_field = dataset.schema.field("bbox")
        if hasattr(bbox_field.type, "get_field_index"):
            flt = (
                (ds.field("bbox", "xmin") <= float(lo1))
                & (ds.field("bbox", "xmax") >= float(lo0))
                & (ds.field("bbox", "ymin") <= float(la1))
                & (ds.field("bbox", "ymax") >= float(la0))
            )

    table = dataset.to_table(columns=read_cols, filter=flt)
    n_rows = len(table)

    local_tf = domain_spec.local_transform
    to_proj = pyproj.Transformer.from_crs("EPSG:4326", local_tf.horizontal_crs, always_xy=True)
    origin_e = float(local_tf.origin_easting_m)
    origin_n = float(local_tf.origin_northing_m)
    unit_to_m = float(local_tf.horizontal_unit_to_m)
    halo = domain_spec.acquisition_halo_local
    halo_poly = Polygon(
        [(halo.xmin, halo.ymin), (halo.xmax, halo.ymin), (halo.xmax, halo.ymax), (halo.xmin, halo.ymax)]
    )

    def _col(name: str) -> list[Any]:
        return table[name].to_pylist() if name in avail_cols else [None] * n_rows

    ids = _col("id")
    wkbs = _col("geometry")
    heights = _col("height")
    floors = _col("num_floors")
    floors_ug = _col("num_floors_underground")
    min_heights = _col("min_height")
    min_floors = _col("min_floor")
    is_ug_list = _col("is_underground")
    levels_tag = _col("level")
    classes = _col("class")
    subtypes = _col("subtype")
    names_col = _col("names")
    sources_col = _col("sources")
    bldg_ids = _col("building_id")

    res = OvertureLoadResult()
    rows_intersected = 0

    for i in range(n_rows):
        wkb = wkbs[i]
        if not wkb:
            continue
        raw_g = from_wkb(wkb) if isinstance(wkb, (bytes, bytearray)) else wkb
        if raw_g is None or raw_g.is_empty:
            continue

        g_loc = _reproject_geom_to_local(raw_g, to_proj, origin_e, origin_n, unit_to_m=unit_to_m)
        if not shp_is_valid(g_loc):
            g_loc = make_valid(g_loc)
        if not g_loc.intersects(halo_poly):
            continue
        rows_intersected += 1

        all_valid_polys = extract_polygons(g_loc, min_area=1e-4)
        total_valid_area = sum(float(p.area) for p in all_valid_polys)
        polys = [p for p in all_valid_polys if p.area >= min_area_m2]
        if not polys:
            continue
        polys.sort(key=lambda q: (round(q.bounds[0], 4), round(q.bounds[1], 4), round(q.bounds[2], 4), round(q.bounds[3], 4), -round(q.area, 6), q.wkb))

        ug_state, ug_reason = classify_underground_overture(
            is_ug_list[i], floors[i], floors_ug[i], heights[i], levels_tag[i]
        )
        neg_kind = infer_negative_kind(ug_reason) if ug_state == UndergroundState.UNDERGROUND_TOMBSTONE else "legacy_unspecified"

        raw_sources = sources_col[i] or []
        lineage = [_sanitize_json_value(dict(s)) for s in raw_sources if isinstance(s, dict)]
        osm_cand_keys = normalize_all_overture_osm_record_ids(lineage)
        osm_key = osm_cand_keys[0] if osm_cand_keys else None
        is_osm_src = (
            any(str(s.get("dataset") or "") == "OpenStreetMap" for s in lineage)
            or is_part_dataset  # Overture building_part originates from OSM per Overture docs (§4.3)
        )
        source_name = "overture_osm" if is_osm_src else "overture_ml"

        h_v = heights[i]
        raw_top_h = None
        p_flag = False
        p_reason = ""
        if h_v is not None and not isinstance(h_v, bool) and isinstance(h_v, (int, float, np.number)):
            hf = float(h_v)
            raw_top_h = hf
            if math.isfinite(hf) and raw_top_h > height_plausibility_max_m:
                p_flag = True
                p_reason = f"exceeds_plausibility_max_m({height_plausibility_max_m})"

        fl_v = floors[i]
        lv = (
            float(fl_v)
            if (
                fl_v is not None
                and not isinstance(fl_v, bool)
                and isinstance(fl_v, (int, float, np.number))
                and np.isfinite(fl_v)
                and 1.0 <= float(fl_v) <= 200.0
            )
            else None
        )
        fcls = classify_function(classes[i], subtypes[i])

        mh_v = min_heights[i]
        raw_mh_val: float | None = None
        mh_explicit_zero = False
        if mh_v is not None and not isinstance(mh_v, bool) and isinstance(mh_v, (int, float, np.number)):
            mf = float(mh_v)
            if (not math.isfinite(mf)) or mf != 0.0:
                raw_mh_val = mf
            else:
                mh_explicit_zero = True
        raw_mh = raw_mh_val if (raw_mh_val is not None and math.isfinite(raw_mh_val)) else 0.0
        bot_origin = "explicit_min_height" if raw_mh_val is not None else "ground"
        if (
            raw_mh_val is None
            and not mh_explicit_zero
            and min_floors[i] is not None
            and not isinstance(min_floors[i], bool)
            and isinstance(min_floors[i], (int, float, np.number))
            and np.isfinite(min_floors[i])
            and float(min_floors[i]) >= 1.0
        ):
            raw_mh = float(min_floors[i]) * fhm.floor_height_m(fcls)
            raw_mh_val = raw_mh
            bot_origin = "explicit_min_floor"

        top_origin = "explicit_height" if raw_top_h is not None else ("explicit_levels" if lv is not None else "missing")
        est_top_for_cls = raw_top_h if raw_top_h is not None else (lv * fhm.floor_height_m(fcls) if lv is not None else None)
        iv_cls = classify_declared_interval(
            raw_top_m=est_top_for_cls,
            raw_bottom_m=raw_mh_val,
            top_origin=top_origin,
            bottom_origin=bot_origin,
            min_ground_building_height_m=height_min_m,
        )
        h_exact = iv_cls.accepted_top_m if raw_top_h is not None else None
        mh = iv_cls.accepted_min_height_m

        rec_id = str(ids[i] if ids[i] is not None else i)
        src_obj_id = f"ov_part:{rec_id}" if is_part_dataset else f"ov:{rec_id}"
        parent_id = f"ov:{bldg_ids[i]}" if (is_part_dataset and bldg_ids[i]) else None
        nm = _extract_primary_name(names_col[i])

        for p_idx, poly in enumerate(polys):
            sid = src_obj_id if len(polys) == 1 else f"{src_obj_id}#{p_idx}"
            comp_share_area = float(poly.area) if len(polys) > 1 else total_valid_area
            rec = NormalizedBuildingRecord(
                src_id=sid,
                source=source_name,
                geom=poly,
                osm_key=osm_key,
                parent_id=parent_id,
                is_part=is_part_dataset,
                member_role="part" if is_part_dataset else "outline",
                name=nm,
                func_cls=fcls,
                h_exact_m=h_exact,
                raw_top_height_m=raw_top_h,
                h_raw="" if h_v is None else str(h_v),
                h_unit="m" if raw_top_h is not None else None,
                h_parse_status=(
                    "valid"
                    if h_exact is not None
                    else (
                        "invalid"
                        if iv_cls.status in (DeclaredIntervalStatus.INVALID_NUMERIC, DeclaredIntervalStatus.INVALID_INTERVAL)
                        else ("filtered" if raw_top_h is not None else "empty")
                    )
                ),
                height_origin_source=source_name if h_exact is not None else None,
                levels=lv,
                levels_origin_source=source_name if lv is not None else None,
                min_height_m=mh,
                raw_min_height_m=raw_mh,
                min_height_raw="" if mh_v is None else str(mh_v),
                vertical_evidence_status=iv_cls.status.value,
                top_origin=top_origin,
                bottom_origin=bot_origin,
                underground_state=ug_state,
                underground_reason=ug_reason,
                negative_kind=neg_kind,
                source_object_id=src_obj_id,
                component_index=p_idx,
                osm_candidate_keys=osm_cand_keys,
                input_valid_area_m2=comp_share_area,
                source_lineage=[dict(x) for x in lineage],
                is_osm_derived=is_osm_src,
                plausibility_flagged=p_flag,
                plausibility_reason=p_reason,
            )
            if ug_state == UndergroundState.UNDERGROUND_TOMBSTONE:
                res.tombstones.append(rec)
            elif ug_state == UndergroundState.UNCERTAIN:
                res.uncertain.append(rec)
            elif is_part_dataset:
                res.parts.append(rec)
            else:
                res.buildings.append(rec)

    res.stats = {
        "rows_after_bbox_filter": n_rows,
        "rows_intersected_halo": rows_intersected,
        "buildings_kept": len(res.buildings),
        "parts_kept": len(res.parts),
        "tombstones": len(res.tombstones),
        "uncertain": len(res.uncertain),
    }
    return res
