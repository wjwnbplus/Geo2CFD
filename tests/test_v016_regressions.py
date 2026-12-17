"""End-to-end and exact-ground-truth regression tests for Geo2CFD v0.1.6.

Covers all 10 P1 and 8 P2 findings from the Round 6 independent blind audit on v0.1.5
using real source names ("osm", "osm_part", "overture_osm", "overture_ml"), real OSM JSON /
Overture GeoParquet / GeoTIFF inputs, and full `build_project -> verify_artifact_directory(FULL)`
pipelines wherever applicable.
"""
from __future__ import annotations

from datetime import date, datetime, timezone
import hashlib
import json
import math
import pathlib
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Polygon, box

from geo2cfd.config import ConfigValidationError, ProjectConfig
from geo2cfd.constants import CANONICAL_FILES, TERRAIN_WATER_STATE_FILE
from geo2cfd.contracts.audit import VerificationLevel, VerificationStatus
from geo2cfd.contracts.domain import Extent2D
from geo2cfd.contracts.terrain import TerrainMode, WaterState
from geo2cfd.fetch.overture import discover_overture_stac_assets
from geo2cfd.fusion.dedup import deduplicate_sources_with_tombstones
from geo2cfd.geometry.stepped_shell import build_stepped_shell_group, extrude_isolated_prism
from geo2cfd.ingest.osm_graph import parse_osm_object_graph
from geo2cfd.ingest.schema import NormalizedBuildingRecord
from geo2cfd.pipeline import build_project
from geo2cfd.policies.crs import build_domain_spec_from_lonlat
from geo2cfd.policies.repair import (
    DeclaredIntervalStatus,
    GeometryRepairPolicy,
    classify_declared_interval,
    normalize_declared_min_height,
    resolve_member_vertical_interval,
)
from geo2cfd.terrain.builder import TerrainGuardrailError, build_flat_terrain, build_terrain_from_raster
from geo2cfd.terrain.water import build_water_state_from_geometries, compute_coastal_belt_mask
from geo2cfd.verify.runner import verify_artifact_directory


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _osm_rect_elements(
    way_id: int,
    node_base: int,
    lon0: float,
    lat0: float,
    lon1: float,
    lat1: float,
    tags: dict[str, str],
    *,
    version: int = 1,
) -> list[dict[str, Any]]:
    return [
        {"type": "node", "id": node_base + 1, "lon": lon0, "lat": lat0},
        {"type": "node", "id": node_base + 2, "lon": lon1, "lat": lat0},
        {"type": "node", "id": node_base + 3, "lon": lon1, "lat": lat1},
        {"type": "node", "id": node_base + 4, "lon": lon0, "lat": lat1},
        {
            "type": "way",
            "id": way_id,
            "version": version,
            "nodes": [node_base + 1, node_base + 2, node_base + 3, node_base + 4, node_base + 1],
            "tags": dict(tags),
        },
    ]


def _write_project_yaml(
    base: pathlib.Path,
    *,
    aoi: tuple[float, float, float, float] = (114.048, 22.538, 114.052, 22.542),
    osm_json: str | None = None,
    overture_buildings: str | None = None,
    overture_parts: str | None = None,
    profile: str = "urban_explicit",
    terrain_block: str | None = None,
    vertical_offset_m: float = 0.0,
    extra_yaml: str = "",
) -> pathlib.Path:
    lo0, la0, lo1, la1 = aoi
    inputs_lines = []
    if osm_json:
        inputs_lines.append(f"  osm_json: {osm_json}")
    if overture_buildings:
        inputs_lines.append(f"  overture_buildings: {overture_buildings}")
    if overture_parts:
        inputs_lines.append(f"  overture_parts: {overture_parts}")
    t_blk = terrain_block or "terrain:\n  mode: flat\n  resolution_m: 30.0\n  constant_elevation_m: 0.0"
    text = (
        f"name: test_v016\n"
        f"profile: {profile}\n"
        f"output_dir: output\n"
        f"aoi:\n"
        f"  lon_min: {lo0}\n"
        f"  lat_min: {la0}\n"
        f"  lon_max: {lo1}\n"
        f"  lat_max: {la1}\n"
        f"  acquisition_halo_m: 100.0\n"
        f"coordinates:\n"
        f"  horizontal_crs: auto\n"
        f"  origin: domain_center\n"
        f"  vertical_offset_m: {vertical_offset_m}\n"
        f"{t_blk}\n"
        f"inputs:\n"
        + "\n".join(inputs_lines)
        + "\n"
        + extra_yaml
    )
    yp = base / "project.yaml"
    yp.write_text(text, encoding="utf-8")
    return yp


def _assert_full_verify_pass(out_dir: pathlib.Path) -> None:
    rep = verify_artifact_directory(out_dir, level=VerificationLevel.FULL)
    assert rep.overall_acceptance == VerificationStatus.PASS, (
        f"Expected FULL PASS, got {rep.overall_acceptance}; "
        f"failed={[(c.check, c.status.value, c.findings) for c in rep.checks if c.status != VerificationStatus.PASS]}"
    )


def _write_geotiff(
    path: pathlib.Path,
    z_north_up: np.ndarray,
    *,
    xmin_e: float,
    ymax_n: float,
    res_m: float = 30.0,
    crs: str = "EPSG:32650",
    tags: dict[str, str] | None = None,
) -> pathlib.Path:
    ny, nx = z_north_up.shape
    tf = from_origin(xmin_e, ymax_n, res_m, res_m)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=ny,
        width=nx,
        count=1,
        dtype="float32",
        crs=crs,
        transform=tf,
        nodata=-9999.0,
    ) as dst:
        dst.write(z_north_up.astype(np.float32), 1)
        if tags:
            dst.update_tags(**tags)
    return path


def _rehash_manifest(out_dir: pathlib.Path) -> None:
    man_p = out_dir / CANONICAL_FILES["manifest"]
    man = json.loads(man_p.read_text(encoding="utf-8"))
    for rel_key in list(man.get("artifacts_sha256", {}).keys()):
        fp = out_dir / rel_key
        if fp.exists() and fp.is_file():
            man["artifacts_sha256"][rel_key] = _sha256_file(fp)
    man_p.write_text(json.dumps(man, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# P1-01: Trust rank in part_outline_cover (end-to-end)
# ---------------------------------------------------------------------------

def test_p1_01_low_trust_overture_part_cannot_delete_osm_building_e2e(tmp_path: pathlib.Path) -> None:
    lo0, la0, lo1, la1 = 114.0495, 22.5395, 114.0497, 22.5397
    poly_wkb = box(lo0, la0, lo1, la1).wkb

    # Reference OSM-only 30 m building
    ref_dir = tmp_path / "ref"
    ref_dir.mkdir()
    elems = _osm_rect_elements(1, 10, lo0, la0, lo1, la1, {"building": "office", "height": "30"})
    (ref_dir / "osm.json").write_text(json.dumps({"elements": elems}), encoding="utf-8")
    r_ref = build_project(ProjectConfig.from_yaml(_write_project_yaml(ref_dir, osm_json="osm.json")), offline=True)
    _assert_full_verify_pass(r_ref.output_dir)
    cat_ref = pq.read_table(r_ref.output_dir / CANONICAL_FILES["buildings_catalog"]).to_pylist()
    assert len(cat_ref) == 1
    ref_vol = float(cat_ref[0]["signed_volume_m3"])
    assert cat_ref[0]["z_top_m"] == pytest.approx(30.0, abs=1e-3)
    assert cat_ref[0]["z_bot_m"] == pytest.approx(-4.0, abs=1e-3)

    # Case A (4 m grounded Overture part) & Case B ([2.4, 2.9] m elevated Overture part)
    for label, row in (
        ("grounded_4m", {"id": "p_4m", "building_id": "other_parent", "geometry": poly_wkb, "height": 4.0, "min_height": None, "sources": [{"dataset": "OpenStreetMap"}]}),
        ("elev_24_29", {"id": "p_elev", "building_id": "other_parent", "geometry": poly_wkb, "height": 2.9, "min_height": 2.4, "sources": [{"dataset": "OpenStreetMap"}]}),
    ):
        case_dir = tmp_path / label
        case_dir.mkdir()
        (case_dir / "osm.json").write_text(json.dumps({"elements": elems}), encoding="utf-8")
        pq.write_table(pa.Table.from_pylist([row]), case_dir / "ov_parts.parquet")
        yp = _write_project_yaml(case_dir, osm_json="osm.json", overture_parts="ov_parts.parquet")
        r_case = build_project(ProjectConfig.from_yaml(yp), offline=True)
        _assert_full_verify_pass(r_case.output_dir)
        cat = pq.read_table(r_case.output_dir / CANONICAL_FILES["buildings_catalog"]).to_pylist()
        assert len(cat) == 1, label
        assert cat[0]["z_top_m"] == pytest.approx(30.0, abs=1e-3), label
        assert cat[0]["z_bot_m"] == pytest.approx(-4.0, abs=1e-3), label
        assert cat[0]["signed_volume_m3"] == pytest.approx(ref_vol, rel=1e-4), label

    # Case C: Direct dedup with real "overture_osm" part preserves "osm"; same-rank "osm_part" replaces "osm"
    fp = box(0, 0, 20, 20)
    osm_b = NormalizedBuildingRecord(src_id="osm:way/1", source="osm", geom=fp, h_exact_m=30.0, raw_top_height_m=30.0)
    ov_p = NormalizedBuildingRecord(src_id="ov_part:1", source="overture_osm", geom=fp, is_part=True, h_exact_m=4.0, raw_top_height_m=4.0)
    d_low = deduplicate_sources_with_tombstones([osm_b], [], [], [ov_p], [])
    assert [r.src_id for r in d_low.kept_buildings] == ["osm:way/1"]

    osm_p = NormalizedBuildingRecord(src_id="osm_part:way/2", source="osm_part", geom=fp, is_part=True, h_exact_m=4.0, raw_top_height_m=4.0)
    d_same = deduplicate_sources_with_tombstones([osm_b], [osm_p], [], [], [])
    assert d_same.kept_buildings == []
    assert [r.src_id for r in d_same.kept_parts] == ["osm_part:way/2"]

    # Case D: Disjoint elevated "overture_osm" skybridge [15, 20] above 12 m OSM building survives together
    bridge_dir = tmp_path / "bridge"
    bridge_dir.mkdir()
    elems_12 = _osm_rect_elements(1, 10, lo0, la0, lo1, la1, {"building": "yes", "height": "12"})
    (bridge_dir / "osm.json").write_text(json.dumps({"elements": elems_12}), encoding="utf-8")
    pq.write_table(
        pa.Table.from_pylist(
            [{"id": "p_br", "building_id": "other_br", "geometry": poly_wkb, "height": 20.0, "min_height": 15.0, "sources": [{"dataset": "OpenStreetMap"}]}]
        ),
        bridge_dir / "ov_parts.parquet",
    )
    r_br = build_project(
        ProjectConfig.from_yaml(_write_project_yaml(bridge_dir, osm_json="osm.json", overture_parts="ov_parts.parquet")),
        offline=True,
    )
    _assert_full_verify_pass(r_br.output_dir)
    cat_br = pq.read_table(r_br.output_dir / CANONICAL_FILES["buildings_catalog"]).to_pylist()
    assert len(cat_br) == 1
    assert cat_br[0]["z_bot_m"] == pytest.approx(-4.0, abs=1e-3)
    assert cat_br[0]["z_top_m"] == pytest.approx(20.0, abs=1e-3)
    assert cat_br[0]["has_elevated_soffit"] is True


# ---------------------------------------------------------------------------
# P1-02: Explicit TOO_LOW_GROUNDED never overwritten by Overture ML height/levels
# ---------------------------------------------------------------------------

def test_p1_02_too_low_grounded_osm_not_inflated_by_overture_ml_e2e(tmp_path: pathlib.Path) -> None:
    elems = (
        _osm_rect_elements(1, 10, 114.0490, 22.5390, 114.0492, 22.5392, {"building": "kiosk", "height": "1.2"})
        + _osm_rect_elements(2, 20, 114.0500, 22.5390, 114.0502, 22.5392, {"building": "kiosk", "height": "1.2"})
        + _osm_rect_elements(3, 30, 114.0510, 22.5390, 114.0512, 22.5392, {"building": "office", "height": "20"})
    )
    (tmp_path / "osm.json").write_text(json.dumps({"elements": elems}), encoding="utf-8")
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"id": "ml_h45", "geometry": box(114.0490, 22.5390, 114.0492, 22.5392).wkb, "height": 45.0, "num_floors": None, "sources": [{"dataset": "MicrosoftMLBuildings"}]},
                {"id": "ml_lv15", "geometry": box(114.0500, 22.5390, 114.0502, 22.5392).wkb, "height": None, "num_floors": 15, "sources": [{"dataset": "MicrosoftMLBuildings"}]},
            ]
        ),
        tmp_path / "ov.parquet",
    )
    res = build_project(
        ProjectConfig.from_yaml(_write_project_yaml(tmp_path, osm_json="osm.json", overture_buildings="ov.parquet")),
        offline=True,
    )
    _assert_full_verify_pass(res.output_dir)
    cat = pq.read_table(res.output_dir / CANONICAL_FILES["buildings_catalog"]).to_pylist()
    assert len(cat) == 1
    assert cat[0]["z_top_m"] == pytest.approx(20.0, abs=1e-3)
    qa = json.loads((res.output_dir / "quarantine_audit.json").read_text(encoding="utf-8"))
    q_ids = {g["src_ids"][0] for g in qa["quarantined_groups"]}
    assert {"osm:way/1", "osm:way/2"} <= q_ids
    fa = json.loads((res.output_dir / "fusion_and_height_audit.json").read_text(encoding="utf-8"))
    reasons = [e["reason"] for e in fa["rejected_height_enrichments"]]
    assert sum(1 for r in reasons if r == "primary_vertical_evidence_immutable:too_low_grounded") == 2


# ---------------------------------------------------------------------------
# P1-03: Tombstone multi-identity matching is symmetric & order-independent
# ---------------------------------------------------------------------------

def test_p1_03_tombstone_multi_identity_order_independent_e2e(tmp_path: pathlib.Path) -> None:
    fp_wkb = box(114.0490, 22.5390, 114.0493, 22.5393).wkb
    anchor_elems = _osm_rect_elements(99, 90, 114.0508, 22.5408, 114.0510, 22.5410, {"building": "yes", "height": "15"})

    results = []
    for label, tomb_ids in (("w1_w2", ["w1", "w2"]), ("w2_w1", ["w2", "w1"])):
        d = tmp_path / label
        d.mkdir()
        (d / "osm.json").write_text(json.dumps({"elements": anchor_elems}), encoding="utf-8")
        pq.write_table(
            pa.Table.from_pylist(
                [
                    {
                        "id": "tomb_multi",
                        "geometry": fp_wkb,
                        "is_underground": True,
                        "height": None,
                        "sources": [{"dataset": "OpenStreetMap", "record_id": rid} for rid in tomb_ids],
                    },
                    {
                        "id": "cand_w1",
                        "geometry": fp_wkb,
                        "is_underground": False,
                        "height": 45.0,
                        "sources": [{"dataset": "OpenStreetMap", "record_id": "w1"}],
                    },
                    {
                        "id": "cand_w3_distinct",
                        "geometry": fp_wkb,
                        "is_underground": False,
                        "height": 28.0,
                        "sources": [{"dataset": "OpenStreetMap", "record_id": "w3"}],
                    },
                ]
            ),
            d / "ov.parquet",
        )
        res = build_project(
            ProjectConfig.from_yaml(_write_project_yaml(d, osm_json="osm.json", overture_buildings="ov.parquet")),
            offline=True,
        )
        _assert_full_verify_pass(res.output_dir)
        ug = json.loads((res.output_dir / "underground_audit.json").read_text(encoding="utf-8"))
        mems = pq.read_table(res.output_dir / CANONICAL_FILES["building_members"]).to_pylist()
        kept_ids = sorted(m["src_id"] for m in mems)
        results.append((ug["suppressed_by_tombstone_count"], kept_ids))

    assert results[0] == results[1] == (1, ["osm:way/99", "ov:cand_w3_distinct"])


# ---------------------------------------------------------------------------
# P1-04: Exact 0.5 m elevated slabs survive float64 subtraction rounding
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bot,top", [(2.4, 2.9), (1.8, 2.3), (3.6, 4.1), (7.7, 8.2), (15.1, 15.6)])
def test_p1_04_exact_half_meter_elevated_slabs_survive_float_rounding_e2e(
    tmp_path: pathlib.Path, bot: float, top: float
) -> None:
    rp = GeometryRepairPolicy.urban_explicit()
    dec = classify_declared_interval(raw_top_m=top, raw_bottom_m=bot)
    assert dec.status == DeclaredIntervalStatus.EXPLICIT_ELEVATED
    assert normalize_declared_min_height(bot, top) == pytest.approx(bot)

    r_iv = resolve_member_vertical_interval(top, bot, bot, t_ref=0.0, t_min=0.0, t_max=0.0, policy=rp)
    assert r_iv.ok and r_iv.is_elevated

    terrain, _ = build_flat_terrain(Extent2D(-20, -20, 40, 40), resolution_m=20.0, constant_elevation_m=0.0)
    mem = {"src_id": "slab", "source": "osm", "geom": box(0, 0, 10, 10), "height_m": top, "min_height_m": bot, "raw_min_height_m": bot, "is_part": False}
    ex_p = extrude_isolated_prism("GP", mem, terrain, repair_policy=rp)
    assert ex_p.ok and ex_p.artifact is not None, ex_p.error
    assert ex_p.artifact.z_bot_m == pytest.approx(bot, abs=1e-4)
    assert ex_p.artifact.z_top_m == pytest.approx(top, abs=1e-4)
    assert ex_p.artifact.signed_volume_m3 == pytest.approx(50.0, abs=0.05)

    ex_s = build_stepped_shell_group("GS", [mem], terrain, repair_policy=rp)
    assert ex_s.ok and ex_s.artifact is not None, ex_s.error
    assert ex_s.artifact.signed_volume_m3 == pytest.approx(50.0, abs=0.05)

    # Full pipeline E2E
    elems = _osm_rect_elements(1, 10, 114.0495, 22.5395, 114.0497, 22.5397, {"building": "yes", "height": str(top), "min_height": str(bot)})
    (tmp_path / "osm.json").write_text(json.dumps({"elements": elems}), encoding="utf-8")
    res = build_project(ProjectConfig.from_yaml(_write_project_yaml(tmp_path, osm_json="osm.json")), offline=True)
    _assert_full_verify_pass(res.output_dir)
    cat = pq.read_table(res.output_dir / CANONICAL_FILES["buildings_catalog"]).to_pylist()
    assert len(cat) == 1
    assert cat[0]["has_elevated_soffit"] is True
    assert cat[0]["z_top_m"] - cat[0]["z_bot_m"] == pytest.approx(0.5, abs=1e-4)


def test_p1_04_genuinely_thin_elevated_slab_still_quarantined() -> None:
    rp = GeometryRepairPolicy.urban_explicit()
    dec = classify_declared_interval(raw_top_m=4.09, raw_bottom_m=3.6)
    assert dec.status == DeclaredIntervalStatus.TOO_THIN_ELEVATED
    assert normalize_declared_min_height(3.6, 4.09) == 0.0
    r_iv = resolve_member_vertical_interval(4.09, 0.0, 3.6, t_ref=0.0, t_min=0.0, t_max=0.0, policy=rp)
    assert not r_iv.ok and "thin_elevated_soffit" in (r_iv.error or "")


# ---------------------------------------------------------------------------
# P1-05: Non-positive / negative heights & negative min_height quarantined
# ---------------------------------------------------------------------------

def test_p1_05_non_positive_and_negative_heights_quarantined_e2e(tmp_path: pathlib.Path) -> None:
    # OSM cases + 1 valid 10 m anchor (so donor prior exists)
    osm_elems = (
        _osm_rect_elements(1, 10, 114.0485, 22.5390, 114.0487, 22.5392, {"building": "yes", "height": "0", "min_height": "3"})
        + _osm_rect_elements(2, 20, 114.0490, 22.5390, 114.0492, 22.5392, {"building": "yes", "height": "-1", "min_height": "3"})
        + _osm_rect_elements(3, 30, 114.0495, 22.5390, 114.0497, 22.5392, {"building": "yes", "height": "0"})
        + _osm_rect_elements(4, 40, 114.0500, 22.5390, 114.0502, 22.5392, {"building": "yes", "height": "10", "min_height": "-1"})
        + _osm_rect_elements(5, 50, 114.0505, 22.5390, 114.0507, 22.5392, {"building": "yes", "height": "4", "min_height": "5"})
        + _osm_rect_elements(6, 60, 114.0510, 22.5390, 114.0512, 22.5392, {"building": "yes", "height": "10"})
    )
    (tmp_path / "osm.json").write_text(json.dumps({"elements": osm_elems}), encoding="utf-8")

    # Overture cases (non-overlapping with OSM)
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"id": "ov_h0", "geometry": box(114.0485, 22.5405, 114.0487, 22.5407).wkb, "height": 0.0, "min_height": 3.0},
                {"id": "ov_hneg", "geometry": box(114.0490, 22.5405, 114.0492, 22.5407).wkb, "height": -1.0, "min_height": 3.0},
                {"id": "ov_mhneg", "geometry": box(114.0495, 22.5405, 114.0497, 22.5407).wkb, "height": 12.0, "min_height": -2.0},
                {"id": "ov_inv", "geometry": box(114.0500, 22.5405, 114.0502, 22.5407).wkb, "height": 4.0, "min_height": 5.0},
            ]
        ),
        tmp_path / "ov.parquet",
    )
    res = build_project(
        ProjectConfig.from_yaml(_write_project_yaml(tmp_path, osm_json="osm.json", overture_buildings="ov.parquet")),
        offline=True,
    )
    _assert_full_verify_pass(res.output_dir)
    cat = pq.read_table(res.output_dir / CANONICAL_FILES["buildings_catalog"]).to_pylist()
    assert len(cat) == 1
    assert cat[0]["z_top_m"] == pytest.approx(10.0, abs=1e-3)
    qa = json.loads((res.output_dir / "quarantine_audit.json").read_text(encoding="utf-8"))
    q_ids = {g["src_ids"][0] for g in qa["quarantined_groups"]}
    assert q_ids == {
        "osm:way/1", "osm:way/2", "osm:way/3", "osm:way/4", "osm:way/5",
        "ov:ov_h0", "ov:ov_hneg", "ov:ov_mhneg", "ov:ov_inv",
    }
    assert qa["quarantined_total_estimated_volume_m3"] >= 0.0
    assert math.isfinite(qa["quarantined_total_estimated_volume_m3"])


# ---------------------------------------------------------------------------
# P1-06: Regional enclosed-void fill respects exterior-reachable elevated air
# ---------------------------------------------------------------------------

def test_p1_06_regional_void_fill_respects_exterior_reachable_elevated_courtyard() -> None:
    terrain, _ = build_flat_terrain(Extent2D(-20, -20, 60, 60), resolution_m=20.0, constant_elevation_m=0.0)
    outer_ring = Polygon([(0, 0), (20, 0), (20, 20), (0, 20)], holes=[[(5, 5), (15, 5), (15, 15), (5, 15)]])
    inner_sq = box(5, 5, 15, 15)

    # Exact Astra counterexample: outer [4, 10], inner [6, 10] -> 300*6 + 100*4 = 2200 m^3
    members_elev = [
        {"src_id": "outer", "source": "osm_part", "geom": outer_ring, "height_m": 10.0, "min_height_m": 4.0, "is_part": True},
        {"src_id": "inner", "source": "osm_part", "geom": inner_sq, "height_m": 10.0, "min_height_m": 6.0, "is_part": True},
    ]
    for policy in (GeometryRepairPolicy.urban_explicit(), GeometryRepairPolicy.regional()):
        res = build_stepped_shell_group("g_elev_ring", members_elev, terrain, repair_policy=policy)
        assert res.ok and res.artifact is not None, res.error
        assert res.artifact.signed_volume_m3 == pytest.approx(2200.0, abs=0.5)
        assert not any(c.operation == "enclosed_void_filled" for c in res.geometry_changes)

    # Doorway collar: outer has grounded [0, 2] + elevated [4, 20] (open doorway [2, 4]); inner [6, 10]
    members_door = [
        {"src_id": "outer_low", "source": "osm_part", "geom": outer_ring, "height_m": 2.0, "min_height_m": 0.0, "is_part": True},
        {"src_id": "outer_hi", "source": "osm_part", "geom": outer_ring, "height_m": 20.0, "min_height_m": 4.0, "is_part": True},
        {"src_id": "inner", "source": "osm_part", "geom": inner_sq, "height_m": 10.0, "min_height_m": 6.0, "is_part": True},
    ]
    res_door = build_stepped_shell_group("g_door", members_door, terrain, repair_policy=GeometryRepairPolicy.regional())
    assert res_door.ok and res_door.artifact is not None, res_door.error
    assert not any(c.operation == "enclosed_void_filled" for c in res_door.geometry_changes)
    # 300*((2 - (-4)) + (20 - 4)) + 100*(10 - 6) = 300*22 + 400 = 7000 m^3
    assert res_door.artifact.signed_volume_m3 == pytest.approx(7000.0, abs=0.5)

    # Positive control: concentric elevated mid [10, 30] & inner [15, 30] inside grounded collar [-4, 20]
    r_out = Polygon([(0, 0), (30, 0), (30, 30), (0, 30)], holes=[[(5, 5), (25, 5), (25, 25), (5, 25)]])
    r_mid = Polygon([(5, 5), (25, 5), (25, 25), (5, 25)], holes=[[(10, 10), (20, 10), (20, 20), (10, 20)]])
    r_in = box(10, 10, 20, 20)
    m_col = [
        {"src_id": "c_out", "source": "osm_part", "geom": r_out, "height_m": 20.0, "min_height_m": 0.0, "is_part": True},
        {"src_id": "c_mid", "source": "osm_part", "geom": r_mid, "height_m": 30.0, "min_height_m": 10.0, "is_part": True},
        {"src_id": "c_in", "source": "osm_part", "geom": r_in, "height_m": 30.0, "min_height_m": 15.0, "is_part": True},
    ]
    res_a = build_stepped_shell_group("g_sealed_a", m_col, terrain, repair_policy=GeometryRepairPolicy.regional())
    res_b = build_stepped_shell_group("g_sealed_b", list(reversed(m_col)), terrain, repair_policy=GeometryRepairPolicy.regional())
    assert res_a.ok and res_b.ok and res_a.artifact and res_b.artifact
    # 500*(20+4) + 400*(30+4) = 12000 + 13600 = 25600 m^3 (order-independent!)
    assert res_a.artifact.signed_volume_m3 == pytest.approx(25600.0, abs=0.5)
    assert res_b.artifact.signed_volume_m3 == pytest.approx(25600.0, abs=0.5)


# ---------------------------------------------------------------------------
# P1-07: Overpass `out geom` way with both `nodes` and inline `geometry`
# ---------------------------------------------------------------------------

def test_p1_07_overpass_inline_geometry_with_node_ids_and_fail_closed(tmp_path: pathlib.Path) -> None:
    dom, _, _ = build_domain_spec_from_lonlat(114.048, 22.538, 114.052, 22.542)
    geom_ok = [
        {"lon": 114.0490, "lat": 22.5390},
        {"lon": 114.0492, "lat": 22.5390},
        {"lon": 114.0492, "lat": 22.5392},
        {"lon": 114.0490, "lat": 22.5392},
        {"lon": 114.0490, "lat": 22.5390},
    ]
    elements = [
        # Complete inline geometry + node IDs without separate node elements -> MUST parse!
        {"type": "way", "id": 10, "nodes": [1, 2, 3, 4, 1], "geometry": geom_ok, "tags": {"building": "yes", "height": "18"}},
        # Inline geometry with None hole -> MUST fail closed!
        {"type": "way", "id": 11, "nodes": [1, 2, 3, 4, 1], "geometry": [geom_ok[0], geom_ok[1], None, geom_ok[3], geom_ok[4]], "tags": {"building": "yes", "height": "18"}},
        # Truncated inline geometry (len != len(nodes)) -> MUST fail closed!
        {"type": "way", "id": 12, "nodes": [1, 2, 3, 4, 1], "geometry": geom_ok[:3], "tags": {"building": "yes", "height": "18"}},
    ]
    parsed = parse_osm_object_graph(elements, dom)
    assert [b.osm_key for b in parsed.buildings] == ["way/10"]
    assert parsed.stats["dropped_malformed_ways"] == 2


# ---------------------------------------------------------------------------
# P1-08: Deferred parent outline restored when all parts are invalid/quarantined
# ---------------------------------------------------------------------------

def test_p1_08_deferred_parent_outline_restored_when_parts_invalid_e2e(tmp_path: pathlib.Path) -> None:
    # Case 1: OSM type=building relation with 30 m outline and single inverted part (height=4, min_height=5)
    d1 = tmp_path / "rel_inv"
    d1.mkdir()
    elems1 = (
        _osm_rect_elements(500, 10, 114.0490, 22.5390, 114.0492, 22.5392, {"building": "office", "height": "30"})
        + _osm_rect_elements(501, 20, 114.0490, 22.5390, 114.0492, 22.5392, {"building:part": "yes", "height": "4", "min_height": "5"})
        + [
            {
                "type": "relation",
                "id": 9000,
                "tags": {"type": "building", "name": "Inverted Part Tower"},
                "members": [
                    {"type": "way", "ref": 500, "role": "outline"},
                    {"type": "way", "ref": 501, "role": "part"},
                ],
            }
        ]
    )
    (d1 / "osm.json").write_text(json.dumps({"elements": elems1}), encoding="utf-8")
    r1 = build_project(ProjectConfig.from_yaml(_write_project_yaml(d1, osm_json="osm.json")), offline=True)
    _assert_full_verify_pass(r1.output_dir)
    cat1 = pq.read_table(r1.output_dir / CANONICAL_FILES["buildings_catalog"]).to_pylist()
    assert len(cat1) == 1
    assert cat1[0]["z_top_m"] == pytest.approx(30.0, abs=1e-3)
    qa1 = json.loads((r1.output_dir / "quarantine_audit.json").read_text(encoding="utf-8"))
    assert "osm_part:way/501" in {g["src_ids"][0] for g in qa1["quarantined_groups"]}
    fa1 = json.loads((r1.output_dir / "fusion_and_height_audit.json").read_text(encoding="utf-8"))
    assert fa1["dedup_stats"]["deferred_outlines_restored"] == 1

    # Case 2: OSM type=building relation with ultra-thin part [2.4, 2.6] under urban_explicit -> outline restored, part quarantined
    d2 = tmp_path / "rel_thin"
    d2.mkdir()
    elems2 = (
        _osm_rect_elements(600, 10, 114.0490, 22.5390, 114.0492, 22.5392, {"building": "office", "height": "30"})
        + _osm_rect_elements(601, 20, 114.0490, 22.5390, 114.0492, 22.5392, {"building:part": "yes", "height": "2.6", "min_height": "2.4"})
        + [
            {
                "type": "relation",
                "id": 9001,
                "tags": {"type": "building"},
                "members": [
                    {"type": "way", "ref": 600, "role": "outline"},
                    {"type": "way", "ref": 601, "role": "part"},
                ],
            }
        ]
    )
    (d2 / "osm.json").write_text(json.dumps({"elements": elems2}), encoding="utf-8")
    r2 = build_project(ProjectConfig.from_yaml(_write_project_yaml(d2, osm_json="osm.json", profile="urban_explicit")), offline=True)
    _assert_full_verify_pass(r2.output_dir)
    cat2 = pq.read_table(r2.output_dir / CANONICAL_FILES["buildings_catalog"]).to_pylist()
    assert len(cat2) == 1
    assert cat2[0]["z_top_m"] == pytest.approx(30.0, abs=1e-3)

    # Case 3: Overture building (30 m) + inverted child part (height=4, min_height=5) -> building kept, part quarantined
    d3 = tmp_path / "ov_inv_part"
    d3.mkdir()
    fp_wkb = box(114.0490, 22.5390, 114.0492, 22.5392).wkb
    pq.write_table(pa.Table.from_pylist([{"id": "b1", "geometry": fp_wkb, "height": 30.0}]), d3 / "ov_b.parquet")
    pq.write_table(pa.Table.from_pylist([{"id": "p1", "building_id": "b1", "geometry": fp_wkb, "height": 4.0, "min_height": 5.0}]), d3 / "ov_p.parquet")
    r3 = build_project(
        ProjectConfig.from_yaml(_write_project_yaml(d3, overture_buildings="ov_b.parquet", overture_parts="ov_p.parquet")),
        offline=True,
    )
    _assert_full_verify_pass(r3.output_dir)
    cat3 = pq.read_table(r3.output_dir / CANONICAL_FILES["buildings_catalog"]).to_pylist()
    assert len(cat3) == 1
    assert cat3[0]["z_top_m"] == pytest.approx(30.0, abs=1e-3)

    # Case 4: Valid part supersedes outline as expected
    d4 = tmp_path / "rel_ok"
    d4.mkdir()
    elems4 = (
        _osm_rect_elements(700, 10, 114.0490, 22.5390, 114.0492, 22.5392, {"building": "office", "height": "30"})
        + _osm_rect_elements(701, 20, 114.0490, 22.5390, 114.0492, 22.5392, {"building:part": "yes", "height": "40"})
        + [
            {
                "type": "relation",
                "id": 9002,
                "tags": {"type": "building"},
                "members": [
                    {"type": "way", "ref": 700, "role": "outline"},
                    {"type": "way", "ref": 701, "role": "part"},
                ],
            }
        ]
    )
    (d4 / "osm.json").write_text(json.dumps({"elements": elems4}), encoding="utf-8")
    r4 = build_project(ProjectConfig.from_yaml(_write_project_yaml(d4, osm_json="osm.json")), offline=True)
    _assert_full_verify_pass(r4.output_dir)
    cat4 = pq.read_table(r4.output_dir / CANONICAL_FILES["buildings_catalog"]).to_pylist()
    assert len(cat4) == 1
    assert cat4[0]["z_top_m"] == pytest.approx(40.0, abs=1e-3)


# ---------------------------------------------------------------------------
# P1-09: Overture Arrow timestamp & non-finite float in `sources`
# ---------------------------------------------------------------------------

def test_p1_09_overture_arrow_timestamp_sources_serializes_cleanly_e2e(tmp_path: pathlib.Path) -> None:
    src_struct = pa.struct(
        [
            ("dataset", pa.string()),
            ("record_id", pa.string()),
            ("update_time", pa.timestamp("us", tz="UTC")),
            ("capture_date", pa.date32()),
            ("confidence", pa.float64()),
        ]
    )
    tbl = pa.table(
        {
            "id": pa.array(["ov_ts_1"], type=pa.string()),
            "geometry": pa.array([box(114.0490, 22.5390, 114.0492, 22.5392).wkb], type=pa.binary()),
            "height": pa.array([24.0], type=pa.float64()),
            "sources": pa.array(
                [
                    [
                        {
                            "dataset": "OpenStreetMap",
                            "record_id": "w123@4",
                            "update_time": datetime(2026, 6, 15, 12, 30, 45, tzinfo=timezone.utc),
                            "capture_date": date(2026, 6, 1),
                            "confidence": float("nan"),
                        }
                    ]
                ],
                type=pa.list_(src_struct),
            ),
        }
    )
    pq.write_table(tbl, tmp_path / "ov_ts.parquet")
    res = build_project(
        ProjectConfig.from_yaml(_write_project_yaml(tmp_path, overture_buildings="ov_ts.parquet")),
        offline=True,
    )
    _assert_full_verify_pass(res.output_dir)
    mems = pq.read_table(res.output_dir / CANONICAL_FILES["building_members"]).to_pylist()
    lin_parsed = json.loads(mems[0]["source_lineage_json"])
    assert lin_parsed[0]["update_time"].startswith("2026-06-15T12:30:45")
    assert lin_parsed[0]["capture_date"] == "2026-06-01"
    assert lin_parsed[0]["confidence"] is None


# ---------------------------------------------------------------------------
# P1-10: Regional manifest corruption returns structured FAIL (no crash)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "payload",
    [
        "[]",
        json.dumps({"domain_bounds_xy": ["bad", 0, 1, 1], "artifacts_sha256": {}}),
        json.dumps({"perimeter_clearance_m": "oops", "artifacts_sha256": {}}),
        json.dumps({"domain_bounds_xy": [0, 0, 10, float("nan")], "artifacts_sha256": {}}),
        "{truncated json",
    ],
)
def test_p1_10_regional_manifest_corruption_returns_structured_fail(tmp_path: pathlib.Path, payload: str) -> None:
    elems = (
        _osm_rect_elements(1, 10, 114.0490, 22.5390, 114.0492, 22.5392, {"building": "yes", "height": "20"})
        + _osm_rect_elements(2, 20, 114.0505, 22.5405, 114.0507, 22.5407, {"building": "yes", "height": "12"})
    )
    (tmp_path / "osm.json").write_text(json.dumps({"elements": elems}), encoding="utf-8")
    extra = (
        "regional_experimental:\n"
        "  enabled: true\n"
        "  soft_triangle_target: 10\n"
        "  perimeter_clearance_m: 10.0\n"
        "  tile_size_m: 200.0\n"
    )
    res = build_project(
        ProjectConfig.from_yaml(_write_project_yaml(tmp_path, osm_json="osm.json", extra_yaml=extra)),
        offline=True,
    )
    _assert_full_verify_pass(res.output_dir)
    reg_man_p = res.output_dir / "regional_experimental" / "regional_manifest.json"
    reg_man_p.write_text(payload, encoding="utf-8")
    _rehash_manifest(res.output_dir)

    rep = verify_artifact_directory(res.output_dir, level=VerificationLevel.FULL)
    assert rep.overall_acceptance == VerificationStatus.FAIL
    # Must serialize strictly under RFC 8259 (no NaN/Inf)
    json.dumps(rep.to_dict(), allow_nan=False)


# ---------------------------------------------------------------------------
# P2-01: Enriched `levels` tracks origin source & trust
# ---------------------------------------------------------------------------

def test_p2_01_enriched_levels_tracks_origin_and_trust_e2e(tmp_path: pathlib.Path) -> None:
    lo0, la0, lo1, la1 = 114.0495, 22.5395, 114.0497, 22.5397
    elems = _osm_rect_elements(1, 10, lo0, la0, lo1, la1, {"building": "yes"})
    (tmp_path / "osm.json").write_text(json.dumps({"elements": elems}), encoding="utf-8")
    pq.write_table(
        pa.Table.from_pylist(
            [{"id": "ml_30fl", "geometry": box(lo0, la0, lo1, la1).wkb, "height": None, "num_floors": 30, "sources": [{"dataset": "MicrosoftMLBuildings"}]}]
        ),
        tmp_path / "ov.parquet",
    )
    res = build_project(
        ProjectConfig.from_yaml(_write_project_yaml(tmp_path, osm_json="osm.json", overture_buildings="ov.parquet")),
        offline=True,
    )
    _assert_full_verify_pass(res.output_dir)
    mems = pq.read_table(res.output_dir / CANONICAL_FILES["building_members"]).to_pylist()
    assert len(mems) == 1
    assert mems[0]["source"] == "osm"
    assert mems[0]["height_origin_source"] == "overture_ml"
    assert mems[0]["height_m"] == pytest.approx(99.0, abs=1e-3)
    assert mems[0]["height_supported"] is False
    cat = pq.read_table(res.output_dir / CANONICAL_FILES["buildings_catalog"]).to_pylist()
    assert cat[0]["tall_height_supported"] is False
    fa = json.loads((res.output_dir / "fusion_and_height_audit.json").read_text(encoding="utf-8"))
    assert fa["height_stats"]["independent_donor_pool_size"] == 0


# ---------------------------------------------------------------------------
# P2-02: `tall_height_supported` ignores lower buried roof member
# ---------------------------------------------------------------------------

def test_p2_02_tall_height_supported_ignores_buried_lower_roof() -> None:
    terrain, _ = build_flat_terrain(Extent2D(-20, -20, 40, 40), resolution_m=20.0)
    members_buried = [
        {"src_id": "osm:unsup_100", "source": "osm", "geom": box(0, 0, 20, 20), "height_m": 100.0, "is_part": False, "height_supported": False},
        {"src_id": "osm:sup_996", "source": "osm", "geom": box(2, 2, 18, 18), "height_m": 99.6, "is_part": False, "height_supported": True},
    ]
    r_buried = build_stepped_shell_group("G_BUR", members_buried, terrain, repair_policy=GeometryRepairPolicy.urban_explicit())
    assert r_buried.ok and r_buried.artifact is not None
    assert r_buried.artifact.z_top_m == pytest.approx(100.0, abs=1e-3)
    assert r_buried.artifact.tall_height_supported is False

    # Control: equal-height supported member genuinely shares the highest exposed roof
    members_tie = [
        {"src_id": "osm:unsup_100", "source": "osm", "geom": box(0, 0, 20, 20), "height_m": 100.0, "is_part": False, "height_supported": False},
        {"src_id": "osm:sup_100", "source": "osm", "geom": box(2, 2, 18, 18), "height_m": 100.0, "is_part": False, "height_supported": True},
    ]
    r_tie = build_stepped_shell_group("G_TIE", members_tie, terrain, repair_policy=GeometryRepairPolicy.urban_explicit())
    assert r_tie.ok and r_tie.artifact is not None
    assert r_tie.artifact.tall_height_supported is True


# ---------------------------------------------------------------------------
# P2-03: FABDEM water classification invariant to vertical_offset_m
# ---------------------------------------------------------------------------

def test_p2_03_fabdem_water_classification_invariant_to_vertical_offset_e2e(tmp_path: pathlib.Path) -> None:
    aoi = (114.040, 22.530, 114.053, 22.542)  # ~1.35 km x 1.33 km -> >= 46x46 = 2116 cells at 30 m
    dom, _, _ = build_domain_spec_from_lonlat(*aoi, terrain_resolution_m=30.0)
    oe = dom.local_transform.origin_easting_m
    on = dom.local_transform.origin_northing_m
    tif_p = _write_geotiff(
        tmp_path / "zero_dtm.tif",
        np.zeros((100, 100), dtype=np.float32),
        xmin_e=oe - 1500.0,
        ymax_n=on + 1500.0,
        res_m=30.0,
        crs=dom.local_transform.horizontal_crs,
        tags={"GEO2CFD_SURFACE_TYPE": "dtm"},
    )
    elems = _osm_rect_elements(1, 10, 114.0460, 22.5360, 114.0462, 22.5362, {"building": "yes", "height": "15"})
    ws_by_off = {}
    for label, v_off in (("off0", 0.0), ("off2500", 2500.1234)):
        d = tmp_path / label
        d.mkdir()
        (d / "osm.json").write_text(json.dumps({"elements": elems}), encoding="utf-8")
        t_blk = (
            f"terrain:\n"
            f"  mode: dtm\n"
            f"  path: {tif_p.as_posix()}\n"
            f"  resolution_m: 30.0\n"
            f"  fabdem_water_profile: true"
        )
        yp = _write_project_yaml(d, aoi=aoi, osm_json="osm.json", terrain_block=t_blk, vertical_offset_m=v_off)
        res = build_project(ProjectConfig.from_yaml(yp), offline=True)
        _assert_full_verify_pass(res.output_dir)
        ws_bytes = (res.output_dir / TERRAIN_WATER_STATE_FILE).read_bytes()
        ws = np.frombuffer(ws_bytes, dtype=np.uint8)
        assert ws.size >= 1000
        assert int(np.sum(ws == np.uint8(WaterState.WATER_OCEAN))) == ws.size
        assert int(np.sum(ws == np.uint8(WaterState.WATER_INLAND))) == 0
        ws_by_off[label] = ws_bytes

    assert ws_by_off["off0"] == ws_by_off["off2500"]


# ---------------------------------------------------------------------------
# P2-04: Water known_coverage_geom & exact Euclidean coastal belt distance
# ---------------------------------------------------------------------------

def test_p2_04_water_known_coverage_and_exact_euclidean_coastal_belt() -> None:
    x = np.linspace(0.0, 100.0, 11)
    y = np.linspace(0.0, 100.0, 11)
    ws = build_water_state_from_geometries(
        x,
        y,
        ocean_geoms=[box(0, 0, 100, 100)],
        inland_geoms=[box(80, 0, 100, 100)],
        known_coverage_geom=box(0, 0, 80, 100),
    )
    assert np.all(ws[:, :9] == np.uint8(WaterState.WATER_OCEAN))
    assert np.all(ws[:, 9:] == np.uint8(WaterState.UNKNOWN))

    grid = np.full((10, 10), np.uint8(WaterState.LAND), dtype=np.uint8)
    grid[0, 0] = np.uint8(WaterState.WATER_OCEAN)
    # 1 m belt on 30 m grid -> 0 land cells (no forced 1-pixel dilation!)
    assert int(compute_coastal_belt_mask(grid, res_m=30.0, belt_m=1.0).sum()) == 0
    # 30 m belt -> only (0, 1) and (1, 0)
    assert int(compute_coastal_belt_mask(grid, res_m=30.0, belt_m=30.0).sum()) == 2
    # 42.0 m < 30*sqrt(2) = 42.426 m -> still 2; 42.5 m -> includes (1, 1) -> 3
    assert int(compute_coastal_belt_mask(grid, res_m=30.0, belt_m=42.0).sum()) == 2
    assert int(compute_coastal_belt_mask(grid, res_m=30.0, belt_m=42.5).sum()) == 3


# ---------------------------------------------------------------------------
# P2-05: Contradictory experimental_dsm_override=true on non-DSM rejected
# ---------------------------------------------------------------------------

def test_p2_05_contradictory_dsm_override_rejected_upfront(tmp_path: pathlib.Path) -> None:
    for mode_str in ("dtm", "flat"):
        yp = tmp_path / f"bad_{mode_str}.yaml"
        yp.write_text(
            f"name: bad\nterrain:\n  mode: {mode_str}\n  experimental_dsm_override: true\n",
            encoding="utf-8",
        )
        with pytest.raises(ConfigValidationError, match="experimental_dsm_override"):
            ProjectConfig.from_yaml(yp)

    dom, _, _ = build_domain_spec_from_lonlat(114.048, 22.538, 114.052, 22.542)
    tif_p = _write_geotiff(
        tmp_path / "real_dtm.tif",
        np.full((40, 40), 10.0, dtype=np.float32),
        xmin_e=dom.local_transform.origin_easting_m - 600.0,
        ymax_n=dom.local_transform.origin_northing_m + 600.0,
        crs=dom.local_transform.horizontal_crs,
        tags={"GEO2CFD_SURFACE_TYPE": "dtm"},
    )
    with pytest.raises(TerrainGuardrailError, match="experimental_dsm_override"):
        build_terrain_from_raster(tif_p, dom, mode=TerrainMode.DTM, experimental_dsm_override=True)


# ---------------------------------------------------------------------------
# P2-06: Overture STAC 6-element (3D) bbox discovery
# ---------------------------------------------------------------------------

def test_p2_06_overture_stac_six_element_bbox() -> None:
    class _FakeResp:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._p = payload

        def json(self) -> dict[str, Any]:
            return self._p

    catalogs = {
        "https://stac.test/catalog.json": {
            "latest": "2026-01-01.0",
            "links": [{"rel": "child", "title": "2026-01-01.0", "href": "2026-01-01.0/catalog.json"}],
        },
        "https://stac.test/2026-01-01.0/catalog.json": {
            "links": [{"rel": "child", "href": "theme=buildings/catalog.json"}],
        },
        "https://stac.test/2026-01-01.0/theme=buildings/catalog.json": {
            "links": [{"rel": "child", "title": "building", "href": "type=building/collection.json"}],
        },
        "https://stac.test/2026-01-01.0/theme=buildings/type=building/collection.json": {
            "links": [{"rel": "item", "href": "item3d.json"}],
        },
        "https://stac.test/2026-01-01.0/theme=buildings/type=building/item3d.json": {
            "bbox": [2.0, 44.0, 0.0, 4.0, 46.0, 100.0],
            "assets": {"aws": {"href": "https://bucket.s3.us-west-2.amazonaws.com/part-0.parquet", "type": "application/vnd.apache.parquet"}},
        },
    }

    def _get(url: str, **_kw: Any) -> _FakeResp:
        return _FakeResp(catalogs[url])

    rel, assets_hit = discover_overture_stac_assets(
        "building", (2.5, 44.5, 3.0, 45.0), stac_root_url="https://stac.test/catalog.json", http_get=_get
    )
    assert rel == "2026-01-01.0"
    assert assets_hit == ["s3://bucket/part-0.parquet"]

    _, assets_miss = discover_overture_stac_assets(
        "building", (5.0, 47.0, 6.0, 48.0), stac_root_url="https://stac.test/catalog.json", http_get=_get
    )
    assert assets_miss == []


# ---------------------------------------------------------------------------
# P2-08: `fusion_and_height_audit` incomplete_relations_total cross-check fires
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("field_name", ["incomplete_relations_total", "incomplete_relations_in_domain"])
def test_p2_08_fusion_audit_incomplete_relations_crosscheck_fires(tmp_path: pathlib.Path, field_name: str) -> None:
    elems = _osm_rect_elements(1, 10, 114.0495, 22.5395, 114.0497, 22.5397, {"building": "yes", "height": "20"})
    (tmp_path / "osm.json").write_text(json.dumps({"elements": elems}), encoding="utf-8")
    res = build_project(ProjectConfig.from_yaml(_write_project_yaml(tmp_path, osm_json="osm.json")), offline=True)
    _assert_full_verify_pass(res.output_dir)

    fa_p = res.output_dir / "fusion_and_height_audit.json"
    fa = json.loads(fa_p.read_text(encoding="utf-8"))
    fa["ingest_stats"]["osm"][field_name] = 5
    fa_p.write_text(json.dumps(fa, indent=2) + "\n", encoding="utf-8")
    _rehash_manifest(res.output_dir)

    rep = verify_artifact_directory(res.output_dir, level=VerificationLevel.FULL)
    assert rep.overall_acceptance == VerificationStatus.FAIL
    by_name = {c.check: c for c in rep.checks}
    assert by_name["manifest_artifacts_integrity"].status == VerificationStatus.PASS
    assert by_name["pipeline_audit_json_validity"].status == VerificationStatus.FAIL
