"""R4 adversarial unit tests: Imperial/ambiguous units, OSM object graph, multipolygons, relations, Overture."""
from __future__ import annotations

import pathlib

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from shapely.geometry import box

from geo2cfd.contracts.buildings import UndergroundState
from geo2cfd.ingest import (
    load_overture_parquet,
    parse_height_m,
    parse_osm_object_graph,
)
from geo2cfd.policies.crs import build_domain_spec_from_lonlat


def _manhattan_domain():
    spec, _, _ = build_domain_spec_from_lonlat(-73.990, 40.750, -73.980, 40.760)
    return spec


def test_unit_parsing_fixes_all_three_astra_defects() -> None:
    """Astra audit §3.1: imperial feet, feet+inches, and ambiguous multi-value strings."""
    q1 = parse_height_m("120 ft")
    assert q1.status == "valid"
    assert q1.value == pytest.approx(36.576, abs=1e-6)

    q2 = parse_height_m("40'6\"")
    assert q2.status == "valid"
    assert q2.value == pytest.approx(12.3444, abs=1e-6)

    q3 = parse_height_m("10;20")
    assert q3.status == "ambiguous"
    assert q3.value is None

    q4 = parse_height_m("15-25 m")
    assert q4.status == "ambiguous"
    assert q4.value is None

    q5 = parse_height_m("45.5 m")
    assert q5.status == "valid"
    assert q5.value == pytest.approx(45.5, abs=1e-6)

    q6 = parse_height_m("40 ft 6 in")
    assert q6.status == "valid"
    assert q6.value == pytest.approx(12.3444, abs=1e-6)


def test_osm_fragmented_multipolygon_stitches_reversed_open_ways_and_rejects_unclosed() -> None:
    """Astra audit §3.2: fragmented multipolygon outer & inner rings stitched by node ID without bogus walls."""
    dom = _manhattan_domain()
    # Outer square around (-73.985, 40.755): 40 m x 40 m split into 3 open ways (w2 reversed!)
    # Inner courtyard square split into 2 open ways!
    elements = [
        # Outer corners (nodes 1..4)
        {"type": "node", "id": 1, "lon": -73.9854, "lat": 40.7548},
        {"type": "node", "id": 2, "lon": -73.9846, "lat": 40.7548},
        {"type": "node", "id": 3, "lon": -73.9846, "lat": 40.7554},
        {"type": "node", "id": 4, "lon": -73.9854, "lat": 40.7554},
        # Inner corners (nodes 11..14)
        {"type": "node", "id": 11, "lon": -73.9852, "lat": 40.7550},
        {"type": "node", "id": 12, "lon": -73.9848, "lat": 40.7550},
        {"type": "node", "id": 13, "lon": -73.9848, "lat": 40.7552},
        {"type": "node", "id": 14, "lon": -73.9852, "lat": 40.7552},
        # Fragmented outer ways (way 102 is deliberately reversed: 3->2 instead of 2->3!)
        {"type": "way", "id": 101, "nodes": [1, 2]},
        {"type": "way", "id": 102, "nodes": [3, 2]},
        {"type": "way", "id": 103, "nodes": [3, 4, 1]},
        # Fragmented inner ways
        {"type": "way", "id": 201, "nodes": [11, 12, 13]},
        {"type": "way", "id": 202, "nodes": [11, 14, 13]},  # reversed!
        # Multipolygon relation
        {
            "type": "relation",
            "id": 9001,
            "version": 3,
            "tags": {"type": "multipolygon", "building": "commercial", "height": "120 ft"},
            "members": [
                {"type": "way", "ref": 101, "role": "outer"},
                {"type": "way", "ref": 102, "role": "outer"},
                {"type": "way", "ref": 103, "role": "outer"},
                {"type": "way", "ref": 201, "role": "inner"},
                {"type": "way", "ref": 202, "role": "inner"},
            ],
        },
        # Standalone UNCLOSED way with building=yes -> MUST be discarded, NOT auto-closed!
        {"type": "way", "id": 999, "nodes": [1, 2, 3], "tags": {"building": "yes", "height": "20"}},
    ]

    res = parse_osm_object_graph(elements, dom)
    assert len(res.buildings) == 1
    b = res.buildings[0]
    assert b.osm_key == "relation/9001"
    assert b.version == 3
    assert b.h_exact_m == pytest.approx(36.576, abs=1e-4)
    # Courtyard hole MUST be reconstructed accurately!
    assert len(b.geom.interiors) == 1
    assert b.geom.area > 1000.0


def test_osm_building_relation_parts_extending_beyond_outline_version_merge_and_mixed_tags() -> None:
    """Astra audit §3.2: type=building relation, protruding cantilever part, version precedence, height!=height+min_height."""
    dom = _manhattan_domain()
    elements = [
        # Parent outline square
        {"type": "node", "id": 1, "lon": -73.9852, "lat": 40.7548},
        {"type": "node", "id": 2, "lon": -73.9848, "lat": 40.7548},
        {"type": "node", "id": 3, "lon": -73.9848, "lat": 40.7552},
        {"type": "node", "id": 4, "lon": -73.9852, "lat": 40.7552},
        # Protruding elevated skybridge part extending EAST beyond outline (nodes 2, 5, 6, 3)
        {"type": "node", "id": 5, "lon": -73.9844, "lat": 40.7548},
        {"type": "node", "id": 6, "lon": -73.9844, "lat": 40.7552},
        # Older snapshot v1 of part 502 (height=10 m) appearing FIRST in payload
        {
            "type": "way",
            "id": 502,
            "version": 1,
            "nodes": [2, 5, 6, 3, 2],
            "tags": {"building": "yes", "building:part": "yes", "height": "10", "min_height": "5"},
        },
        # Newer snapshot v4 of part 502 appearing SECOND -> version 4 MUST win over first encounter!
        # Also tests mixed building + building:part tags and height=45 (top) with min_height=20 (bottom, NOT 45+20=65!)
        {
            "type": "way",
            "id": 502,
            "version": 4,
            "nodes": [2, 5, 6, 3, 2],
            "tags": {"building": "yes", "building:part": "yes", "height": "45 m", "min_height": "20 m"},
        },
        {"type": "way", "id": 500, "version": 2, "nodes": [1, 2, 3, 4, 1], "tags": {"building": "office", "height": "100"}},
        {"type": "way", "id": 501, "version": 2, "nodes": [1, 2, 3, 4, 1], "tags": {"building:part": "yes", "height": "100"}},
        {
            "type": "relation",
            "id": 8000,
            "tags": {"type": "building", "name": "Test Cantilever Tower"},
            "members": [
                {"type": "way", "ref": 500, "role": "outline"},
                {"type": "way", "ref": 501, "role": "part"},
                {"type": "way", "ref": 502, "role": "part"},
            ],
        },
        # Underground metro station tombstone
        {
            "type": "way",
            "id": 600,
            "nodes": [1, 2, 3, 4, 1],
            "tags": {"building": "train_station", "location": "underground", "name": "Subway Concourse"},
        },
    ]

    res = parse_osm_object_graph(elements, dom, uncovered_outline_policy="exclude_when_parts_present")
    # Outline 500 excluded because explicit parts exist under safe policy; both parts 501 & 502 kept!
    assert len(res.buildings) == 0
    assert len(res.parts) == 2
    assert len(res.tombstones) == 1
    assert res.tombstones[0].underground_state == UndergroundState.UNDERGROUND_TOMBSTONE

    by_key = {p.osm_key: p for p in res.parts}
    p502 = by_key["way/502"]
    assert p502.version == 4
    assert p502.parent_id == "way/500"
    assert p502.name == "Test Cantilever Tower"  # Inherited from type=building relation
    assert p502.h_exact_m == pytest.approx(45.0)  # NOT 45+20=65!
    assert p502.min_height_m == pytest.approx(20.0)


def test_overture_parquet_bbox_overlap_building_and_building_part(tmp_path: pathlib.Path) -> None:
    """Astra audit §4.3: exact bbox overlap catches crossing buildings; building_part keeps parent_id & OSM lineage."""
    dom = _manhattan_domain()
    # Crossing building whose centroid is OUTSIDE the AOI (-73.992), but eastern edge crosses INTO (-73.989)!
    crossing_poly = box(-73.995, 40.754, -73.989, 40.756)
    inside_part = box(-73.986, 40.754, -73.985, 40.755)
    far_outside = box(-74.100, 40.700, -74.099, 40.701)

    bldg_pq = tmp_path / "overture_buildings.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "id": "ov_cross_1",
                    "geometry": crossing_poly.wkb,
                    "height": 55.0,
                    "num_floors": 14,
                    "num_floors_underground": 0,
                    "min_height": None,
                    "min_floor": None,
                    "is_underground": False,
                    "level": 0,
                    "class": "commercial",
                    "subtype": None,
                    "names": {"primary": "Border Crossing Plaza"},
                    "sources": [{"dataset": "Microsoft", "record_id": "ms_1"}],
                    "bbox": {"xmin": -73.995, "ymin": 40.754, "xmax": -73.989, "ymax": 40.756},
                },
                {
                    "id": "ov_far_out",
                    "geometry": far_outside.wkb,
                    "height": 20.0,
                    "num_floors": 5,
                    "num_floors_underground": 0,
                    "min_height": None,
                    "min_floor": None,
                    "is_underground": False,
                    "level": 0,
                    "class": "residential",
                    "subtype": None,
                    "names": None,
                    "sources": [{"dataset": "Microsoft", "record_id": "ms_2"}],
                    "bbox": {"xmin": -74.100, "ymin": 40.700, "xmax": -74.099, "ymax": 40.701},
                },
            ]
        ),
        bldg_pq,
    )

    res_b = load_overture_parquet(
        bldg_pq,
        dom,
        is_part_dataset=False,
        aoi_lonlat_bbox=(-73.990, 40.750, -73.980, 40.760),
    )
    assert len(res_b.buildings) == 1
    assert res_b.buildings[0].src_id == "ov:ov_cross_1"
    assert res_b.buildings[0].source == "overture_ml"
    assert res_b.buildings[0].is_osm_derived is False

    part_pq = tmp_path / "overture_parts.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "id": "ov_p1",
                    "building_id": "ov_parent_99",
                    "geometry": inside_part.wkb,
                    "height": 80.0,
                    "min_height": 20.0,
                    "is_underground": False,
                    "sources": [{"dataset": "OpenStreetMap", "record_id": "w12345@2"}],
                    "bbox": {"xmin": -73.986, "ymin": 40.754, "xmax": -73.985, "ymax": 40.755},
                }
            ]
        ),
        part_pq,
    )
    res_p = load_overture_parquet(
        part_pq,
        dom,
        is_part_dataset=True,
        aoi_lonlat_bbox=(-73.990, 40.750, -73.980, 40.760),
    )
    assert len(res_p.parts) == 1
    p = res_p.parts[0]
    assert p.parent_id == "ov:ov_parent_99"
    assert p.osm_key == "way/12345"
    assert p.is_osm_derived is True
    assert p.source == "overture_osm"
    assert p.min_height_m == pytest.approx(20.0)
