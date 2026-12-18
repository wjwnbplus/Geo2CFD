"""Comprehensive v0.1.5 regression, invariant, single-field mutation, and corruption tolerance tests.

Covers all Round 5 blind audit findings (P1-01..P1-06, P2-01/03/04/06) and isomorphic gaps (H01..H20):
  - Group A: Spatial suppression, 3D vertical competition, tombstone source-directionality, multi-component keys,
             order-independent enrichment, and competition-gated ghost-skirt suppression;
  - Group B: Parametrized declared-interval truth table (OSM & Overture parity), bowtie self-intersection
             multi-component retention, zero-coordinate nodes, fail-closed inline geometry, datum vertical_offset_m
             parity across flat/raster/pit-repair, winning-member tall_height_supported, and ASCII STL safety;
  - Group C: Overture STAC exact collection matching (zero building/building_part cross-binding), Parquet asset
             validation, empty-AOI lockfile emission, and per-entry lockfile AOI verification;
  - Group D: Single-field semantic mutation matrix (re-hashing artifacts_sha256 so hash checks stay PASS while
             semantic checks fail) across manifest, terrain hashes, domain, quarantine audit, buildings_catalog,
             footprint_wkb, planar_evidence, building_members, geometry_changes, and regional Macdonald tiles;
  - Group E: Corrupt-artifact structured-FAIL tolerance and strict allow_nan=False JSON serialization.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import shutil
from typing import Any, Callable

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from shapely.affinity import translate
from shapely.geometry import Polygon, box

from geo2cfd.config import ProjectConfig
from geo2cfd.constants import CANONICAL_FILES, ROLE_FACADE
from geo2cfd.contracts.audit import VerificationLevel, VerificationStatus
from geo2cfd.contracts.buildings import UndergroundState
from geo2cfd.contracts.domain import Extent2D
from geo2cfd.contracts.terrain import WaterState
from geo2cfd.export.ascii_stl import export_named_ascii_stl
from geo2cfd.fetch.overture import discover_overture_stac_assets, extract_overture_parquet_subset
from geo2cfd.fusion.dedup import deduplicate_sources_with_tombstones
from geo2cfd.fusion.heights import fuse_building_heights
from geo2cfd.geometry.primitives import prepare_clean_polygon
from geo2cfd.geometry.stepped_shell import build_stepped_shell_group, extrude_isolated_prism
from geo2cfd.ingest.osm_graph import parse_osm_object_graph
from geo2cfd.ingest.overture import load_overture_parquet
from geo2cfd.ingest.schema import NormalizedBuildingRecord
from geo2cfd.ingest.units import FloorHeightModel
from geo2cfd.pipeline import LockfileVerificationError, build_project
from geo2cfd.policies.crs import build_domain_spec_from_lonlat
from geo2cfd.policies.repair import (
    DeclaredIntervalStatus,
    GeometryRepairPolicy,
    classify_declared_interval,
)
from geo2cfd.policies.trust import SourceTrustPolicy
from geo2cfd.terrain.builder import build_flat_terrain
from geo2cfd.terrain.pit_repair import repair_construction_pits_opt_in
from geo2cfd.verify.runner import verify_artifact_directory


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_rec(
    src_id: str,
    source: str,
    geom: Polygon,
    *,
    h_exact_m: float | None = None,
    levels: float | None = None,
    min_height_m: float = 0.0,
    raw_min_height_m: float | None = None,
    raw_top_height_m: float | None = None,
    is_part: bool = False,
    parent_id: str | None = None,
    osm_key: str | None = None,
    osm_candidate_keys: tuple[str, ...] = (),
    is_underground: bool = False,
    underground_reason: str = "",
    negative_kind: str = "none",
    func_cls: str = "commercial",
) -> NormalizedBuildingRecord:
    raw_mh = min_height_m if raw_min_height_m is None else raw_min_height_m
    raw_top = h_exact_m if raw_top_height_m is None else raw_top_height_m
    return NormalizedBuildingRecord(
        src_id=src_id,
        source=source,
        geom=geom,
        h_exact_m=h_exact_m,
        h_raw=str(raw_top) if raw_top is not None else "",
        h_parse_status="valid" if raw_top is not None else "missing",
        levels=levels,
        min_height_m=min_height_m,
        raw_min_height_m=raw_mh,
        raw_top_height_m=raw_top,
        func_cls=func_cls,
        is_part=is_part,
        parent_id=parent_id,
        osm_key=osm_key,
        osm_candidate_keys=osm_candidate_keys or ((osm_key,) if osm_key else ()),
        underground_state=UndergroundState.UNDERGROUND_TOMBSTONE if is_underground else UndergroundState.ABOVE_GROUND,
        underground_reason=underground_reason,
        negative_kind=negative_kind,
        height_origin_source=source if raw_top is not None else "",
        source_object_id=src_id,
        source_lineage=[{"source": source, "src_id": src_id}],
    )


def _build_clean_pipeline_bundle(tmp_path: pathlib.Path, *, regional: bool = False) -> pathlib.Path:
    """Build a small verified end-to-end pipeline bundle on flat terrain for mutation/corruption tests."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    osm_path = tmp_path / "osm.json"
    # Two buildings well inside a 400x400 m domain centered around (114.05, 22.54)
    elems = [
        {"type": "node", "id": 1, "lon": 114.0490, "lat": 22.5390},
        {"type": "node", "id": 2, "lon": 114.0493, "lat": 22.5390},
        {"type": "node", "id": 3, "lon": 114.0493, "lat": 22.5393},
        {"type": "node", "id": 4, "lon": 114.0490, "lat": 22.5393},
        {"type": "way", "id": 10, "nodes": [1, 2, 3, 4, 1], "tags": {"building": "yes", "height": "24"}},
        {"type": "node", "id": 5, "lon": 114.0504, "lat": 22.5404},
        {"type": "node", "id": 6, "lon": 114.0507, "lat": 22.5404},
        {"type": "node", "id": 7, "lon": 114.0507, "lat": 22.5407},
        {"type": "node", "id": 8, "lon": 114.0504, "lat": 22.5407},
        {"type": "way", "id": 20, "nodes": [5, 6, 7, 8, 5], "tags": {"building": "yes", "height": "16"}},
        {"type": "node", "id": 9, "lon": 114.0500, "lat": 22.5398},
        {"type": "node", "id": 10, "lon": 114.0502, "lat": 22.5398},
        {"type": "node", "id": 11, "lon": 114.0502, "lat": 22.5400},
        {"type": "node", "id": 12, "lon": 114.0500, "lat": 22.5400},
        {"type": "way", "id": 30, "nodes": [9, 10, 11, 12, 9], "tags": {"building": "yes", "height": "90"}},
    ]
    osm_path.write_text(json.dumps({"elements": elems}), encoding="utf-8")

    out_dir = tmp_path / "out"
    reg_block = (
        """
regional_experimental:
  enabled: true
  perimeter_clearance_m: 10.0
  soft_triangle_target: 16
  hard_triangle_budget: 200
  tile_size_m: 200.0
  z0_policy_cap_m: 2.0
"""
        if regional
        else ""
    )
    yaml_path = tmp_path / "project.yaml"
    yaml_path.write_text(
        f"""
name: v015_test_case
profile: {"regional" if regional else "urban_explicit"}
aoi:
  lon_min: 114.0480
  lat_min: 22.5380
  lon_max: 114.0520
  lat_max: 22.5420
  acquisition_halo_m: 0.0
terrain:
  mode: flat
  resolution_m: 25.0
  constant_elevation_m: 0.0
inputs:
  osm_json: osm.json
output_dir: out
{reg_block}
""",
        encoding="utf-8",
    )
    cfg = ProjectConfig.from_yaml(yaml_path)
    build_project(cfg, offline=True)
    rep = verify_artifact_directory(out_dir, level=VerificationLevel.FULL)
    assert rep.overall_acceptance == VerificationStatus.PASS, [
        (c.check, c.findings) for c in rep.checks if c.status != VerificationStatus.PASS
    ]
    return out_dir


def _rehash_bundle(bundle_dir: pathlib.Path) -> None:
    """Refresh all SHA256 entries in manifest.json (and regional_manifest.json if present)."""
    reg_dir = bundle_dir / "regional_experimental"
    reg_man_p = reg_dir / "regional_manifest.json"
    if reg_man_p.exists():
        rm = json.loads(reg_man_p.read_text(encoding="utf-8"))
        for rf in list((rm.get("artifacts_sha256") or {}).keys()):
            fp = reg_dir / rf
            if fp.exists() and fp.is_file():
                rm["artifacts_sha256"][rf] = _sha256_file(fp)
        reg_man_p.write_text(json.dumps(rm, indent=2) + "\n", encoding="utf-8")

    man_p = bundle_dir / CANONICAL_FILES["manifest"]
    man = json.loads(man_p.read_text(encoding="utf-8"))
    for rel_k in list((man.get("artifacts_sha256") or {}).keys()):
        fp = bundle_dir / rel_k
        if fp.exists() and fp.is_file():
            man["artifacts_sha256"][rel_k] = _sha256_file(fp)
    man_p.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")


def _assert_semantic_failure(
    base_bundle: pathlib.Path,
    work_dir: pathlib.Path,
    mutate_fn: Callable[[pathlib.Path], None],
    expected_check: str,
    *,
    rehash: bool = True,
) -> None:
    if work_dir.exists():
        shutil.rmtree(work_dir)
    shutil.copytree(base_bundle, work_dir)
    mutate_fn(work_dir)
    if rehash:
        _rehash_bundle(work_dir)
    rep = verify_artifact_directory(work_dir, level=VerificationLevel.FULL)
    assert rep.overall_acceptance == VerificationStatus.FAIL, (
        f"Expected semantic FAIL on {expected_check}, got PASS!"
    )
    by_name = {c.check: c for c in rep.checks}
    if rehash:
        assert by_name["manifest_artifacts_integrity"].status == VerificationStatus.PASS, (
            f"Hash check failed unexpectedly: {by_name['manifest_artifacts_integrity'].findings}"
        )
    assert expected_check in by_name, f"Check {expected_check!r} not in {sorted(by_name)}"
    assert by_name[expected_check].status == VerificationStatus.FAIL, (
        f"Expected check {expected_check!r} to FAIL, got {by_name[expected_check].status} "
        f"(failed checks: {[c.check for c in rep.checks if c.status == VerificationStatus.FAIL]})"
    )


# ---------------------------------------------------------------------------
# Group A: Spatial suppression, 3D vertical competition & tombstone invariants
# ---------------------------------------------------------------------------

def test_a01_p1_01_elevated_overture_part_above_osm_ground_building_not_suppressed() -> None:
    """P1-01: Overture elevated skybridge part [15, 20] above grounded OSM [0, 12] is preserved end-to-end."""
    osm_ground = _make_rec("osm:way/1", "osm", box(0, 0, 20, 20), h_exact_m=12.0, osm_key="way/1")
    ov_bridge = _make_rec(
        "ov_p:1",
        "overture_osm",
        box(2, 2, 18, 18),
        h_exact_m=20.0,
        min_height_m=15.0,
        raw_min_height_m=15.0,
        is_part=True,
    )
    res = deduplicate_sources_with_tombstones([osm_ground], [], [], [ov_bridge], [])
    assert [r.src_id for r in res.kept_buildings] == ["osm:way/1"], res.stats
    assert [r.src_id for r in res.kept_parts] == ["ov_p:1"], res.stats

    # Verify dedup's actual surviving records survive stepped_shell atomic face arbitration
    terrain, _ = build_flat_terrain(Extent2D(-50, -50, 50, 50), resolution_m=25.0, constant_elevation_m=0.0)
    members = [
        {
            "src_id": r.src_id,
            "source": r.source,
            "geom": r.geom,
            "height_m": float(r.h_exact_m),
            "min_height_m": float(r.min_height_m),
            "raw_min_height_m": float(r.raw_min_height_m),
            "is_part": bool(r.is_part),
            "height_supported": True,
        }
        for r in res.kept_buildings + res.kept_parts
    ]
    shell = build_stepped_shell_group("G_BRIDGE", members, terrain, repair_policy=GeometryRepairPolicy.urban_explicit())
    assert shell.ok and shell.artifact is not None, shell.error
    assert shell.artifact.has_elevated_soffit is True
    assert shell.artifact.z_top_m == pytest.approx(20.0, abs=1e-3)
    # Exact analytical volume: grounded 20*20*(12 - (-4)) = 6400 + elevated 16*16*(20 - 15) = 1280 => 7680 m^3
    assert shell.artifact.signed_volume_m3 == pytest.approx(7680.0, abs=0.5)


def test_a02_p1_02_underground_tombstone_source_directional_matrix() -> None:
    """P1-02: Underground tombstone suppresses duplicate-ID Overture & unattributed ML while preserving real towers."""
    fp = box(0, 0, 30, 30)
    tomb = _make_rec(
        "osm:way/10",
        "osm",
        fp,
        osm_key="way/10",
        is_underground=True,
        underground_reason="layer=-1",
        negative_kind="underground",
    )
    osm_distinct_tower = _make_rec("osm:way/20", "osm", box(2, 2, 28, 28), h_exact_m=25.0, osm_key="way/20")
    ov_dup_id = _make_rec("ov:dup", "overture_osm", fp, h_exact_m=12.0, osm_key="way/10")
    ov_ml_ghost = _make_rec("ov:ml", "overture_ml", box(1, 1, 29, 29), h_exact_m=14.0, osm_key=None)
    ov_distinct_osm = _make_rec("ov:other_osm", "overture_osm", box(1, 1, 29, 29), h_exact_m=30.0, osm_key="way/99")
    ov_elevated_bridge = _make_rec(
        "ov:elev_bridge",
        "overture_osm",
        box(1, 1, 29, 29),
        h_exact_m=50.0,
        min_height_m=35.0,
        raw_min_height_m=35.0,
        osm_key=None,
    )

    res = deduplicate_sources_with_tombstones(
        [osm_distinct_tower],
        [],
        [ov_dup_id, ov_ml_ghost, ov_distinct_osm, ov_elevated_bridge],
        [],
        [tomb],
    )
    kept_ids = {r.src_id for r in res.kept_buildings}
    sup_ids = {d["src_id"] for d in res.suppressed_by_tombstone}
    assert "osm:way/20" in kept_ids
    assert "ov:dup" in sup_ids
    assert "ov:ml" in sup_ids
    assert "ov:other_osm" not in sup_ids
    assert "ov:elev_bridge" not in sup_ids
    assert "ov:elev_bridge" in kept_ids

    # Also verify ov:other_osm and ov:elev_bridge BOTH survive when osm:way/20 is absent
    res2 = deduplicate_sources_with_tombstones(
        [],
        [],
        [ov_dup_id, ov_ml_ghost, ov_distinct_osm, ov_elevated_bridge],
        [],
        [tomb],
    )
    kept2 = {r.src_id for r in res2.kept_buildings}
    assert kept2 == {"ov:other_osm", "ov:elev_bridge"}


def test_a03_h01_h02_h03_h09_multicomponent_order_independent_and_fhm_dedup() -> None:
    """H01/H02/H03/H04/H09: Multi-component same-key primaries, order-independent enrichment, custom FHM, multi-source keys."""
    p1 = _make_rec("osm:way/100#c0", "osm", box(0, 0, 10, 10), h_exact_m=None, osm_key="way/100")
    p2 = _make_rec("osm:way/100#c1", "osm", box(40, 0, 50, 10), h_exact_m=None, osm_key="way/100")

    # Overture matches p1 via secondary candidate key in osm_candidate_keys (H09)
    sec_a = _make_rec("ov:a", "overture_ml", box(0, 0, 10, 10), h_exact_m=18.0, osm_candidate_keys=("way/999", "way/100"))
    sec_b = _make_rec("ov:b", "overture_osm", box(0, 0, 10, 10), h_exact_m=22.0, osm_candidate_keys=("way/100",))
    # Secondary on p2 with levels only -> custom floor_height_model should be used (H01)
    sec_c = _make_rec("ov:c", "overture_osm", box(40, 0, 50, 10), levels=5.0, osm_candidate_keys=("way/100",))

    fhm = FloorHeightModel.manhattan_profile()
    res_ab = deduplicate_sources_with_tombstones([p1, p2], [], [sec_a, sec_b, sec_c], [], [], floor_height_model=fhm)
    res_ba = deduplicate_sources_with_tombstones([p1, p2], [], [sec_c, sec_b, sec_a], [], [], floor_height_model=fhm)

    # Original records are NOT mutated in place (H03)
    assert p1.h_exact_m is None
    assert p2.levels is None

    by_id_ab = {r.src_id: r for r in res_ab.kept_buildings}
    by_id_ba = {r.src_id: r for r in res_ba.kept_buildings}
    assert set(by_id_ab.keys()) == {"osm:way/100#c0", "osm:way/100#c1"}
    # Higher-trust overture_osm (22 m) wins deterministically regardless of input order (H03)
    assert by_id_ab["osm:way/100#c0"].h_exact_m == pytest.approx(22.0)
    assert by_id_ba["osm:way/100#c0"].h_exact_m == pytest.approx(22.0)
    # p2 also matched and enriched cleanly (H02)
    assert by_id_ab["osm:way/100#c1"].levels == pytest.approx(5.0)


def test_a04_h12_ghost_skirt_requires_actual_face_competition() -> None:
    """H12: Small low-trust kiosk near a high-trust building without overlapping face is NOT ghost-skirted."""
    terrain, _ = build_flat_terrain(Extent2D(-50, -50, 50, 50), resolution_m=25.0, constant_elevation_m=0.0)
    # High-trust building [0,10]x[0,10], small disjoint low-trust kiosk [10.05,13.05]x[0,3] (area 9 m^2 < 12 m^2)
    members = [
        {"src_id": "osm:1", "source": "osm", "geom": box(0, 0, 10, 10), "height_m": 12.0, "min_height_m": 0.0, "raw_min_height_m": 0.0, "is_part": False, "height_supported": True},
        {"src_id": "ov:kiosk", "source": "overture_ml", "geom": box(10.05, 0, 13.05, 3), "height_m": 4.0, "min_height_m": 0.0, "raw_min_height_m": 0.0, "is_part": False, "height_supported": False},
    ]
    res = build_stepped_shell_group("G_KIOSK", members, terrain, repair_policy=GeometryRepairPolicy.urban_explicit())
    assert res.ok and res.artifact is not None, res.error
    assert not any(c.operation == "ghost_skirt_suppressed" for c in res.geometry_changes)
    # Exact total volume: 100*(12+4) + 9*(4+4) = 1600 + 72 = 1672 m^3
    assert res.artifact.signed_volume_m3 == pytest.approx(1672.0, abs=0.5)


# ---------------------------------------------------------------------------
# Group B: Vertical interval truth table, geometry repair & datum invariants
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "raw_top,raw_bot,expected_status,exp_top,exp_bot",
    [
        (2.9, 2.4, DeclaredIntervalStatus.EXPLICIT_ELEVATED, 2.9, 2.4),
        (2.9, 2.6, DeclaredIntervalStatus.TOO_THIN_ELEVATED, 2.9, 0.0),
        (20.0, 19.5, DeclaredIntervalStatus.EXPLICIT_ELEVATED, 20.0, 19.5),
        (8.0, 10.0, DeclaredIntervalStatus.INVALID_INTERVAL, None, 0.0),
        (2.5, 2.5, DeclaredIntervalStatus.INVALID_INTERVAL, None, 0.0),
        (1.5, 0.0, DeclaredIntervalStatus.TOO_LOW_GROUNDED, None, 0.0),
        (12.0, 0.0, DeclaredIntervalStatus.EXPLICIT_GROUNDED, 12.0, 0.0),
    ],
)
def test_b01_p1_03_declared_interval_truth_table(
    raw_top: float,
    raw_bot: float,
    expected_status: DeclaredIntervalStatus,
    exp_top: float | None,
    exp_bot: float,
) -> None:
    dec = classify_declared_interval(raw_top_m=raw_top, raw_bottom_m=raw_bot, min_ground_building_height_m=3.0)
    assert dec.status == expected_status
    assert dec.accepted_top_m == exp_top
    assert dec.accepted_min_height_m == pytest.approx(exp_bot)


def test_b02_p1_03_low_elevated_slab_not_donor_inflated_and_osm_overture_parity(tmp_path: pathlib.Path) -> None:
    """P1-03: Elevated slab [2.4, 2.9] keeps exact 50 m^3 volume without donor inflation; [2.6, 2.9] quarantines under urban_explicit."""
    dom, _, _ = build_domain_spec_from_lonlat(114.048, 22.538, 114.052, 22.542, acquisition_halo_m=0.0)
    terrain, _ = build_flat_terrain(dom.delivered_domain_local, resolution_m=25.0, constant_elevation_m=0.0)

    # Tall neighbor donor (40 m) + valid low elevated slab [2.4, 2.9] + too-thin [2.6, 2.9] + inverted [10, 8]
    donor = _make_rec("osm:donor", "osm", box(-30, -30, -20, -20), h_exact_m=40.0)
    slab_ok = _make_rec("osm:slab_ok", "osm", box(0, 0, 10, 10), h_exact_m=2.9, min_height_m=2.4, raw_min_height_m=2.4)
    slab_thin = _make_rec("osm:slab_thin", "osm", box(20, 0, 30, 10), h_exact_m=2.9, min_height_m=0.0, raw_min_height_m=2.6)
    slab_inv = _make_rec("osm:slab_inv", "osm", box(40, 0, 50, 10), h_exact_m=8.0, min_height_m=0.0, raw_min_height_m=10.0)

    hres = fuse_building_heights([donor, slab_ok, slab_thin, slab_inv], [], run_cv=False)
    res_map = {r.record.src_id: r for r in hres.resolved}
    q_ids = {r.record.src_id for r in hres.quarantined_unresolved}

    assert "osm:slab_inv" in q_ids
    assert "osm:slab_ok" in res_map
    assert res_map["osm:slab_ok"].height_m == pytest.approx(2.9)
    assert res_map["osm:slab_ok"].min_height_m == pytest.approx(2.4)

    # Extrude valid [2.4, 2.9] slab -> exact 10*10*(2.9-2.4) = 50.0 m^3
    ex_ok = extrude_isolated_prism(
        "G_OK",
        {
            "src_id": "osm:slab_ok",
            "source": "osm",
            "geom": slab_ok.geom,
            "height_m": res_map["osm:slab_ok"].height_m,
            "min_height_m": res_map["osm:slab_ok"].min_height_m,
            "raw_min_height_m": 2.4,
            "is_part": False,
        },
        terrain,
        repair_policy=GeometryRepairPolicy.urban_explicit(),
    )
    assert ex_ok.ok and ex_ok.artifact is not None, ex_ok.error
    assert ex_ok.artifact.z_bot_m == pytest.approx(2.4, abs=1e-3)
    assert ex_ok.artifact.z_top_m == pytest.approx(2.9, abs=1e-3)
    assert ex_ok.artifact.signed_volume_m3 == pytest.approx(50.0, abs=0.1)

    # Thin [2.6, 2.9] slab was NOT inflated to 40 m and is rejected under urban_explicit
    assert res_map["osm:slab_thin"].height_m == pytest.approx(2.9)
    ex_thin_u = extrude_isolated_prism(
        "G_THIN",
        {
            "src_id": "osm:slab_thin",
            "source": "osm",
            "geom": slab_thin.geom,
            "height_m": res_map["osm:slab_thin"].height_m,
            "min_height_m": 0.0,
            "raw_min_height_m": 2.6,
            "is_part": False,
        },
        terrain,
        repair_policy=GeometryRepairPolicy.urban_explicit(),
    )
    assert not ex_thin_u.ok
    assert "thin_elevated_soffit" in str(ex_thin_u.error)

    # Overture ingest produces identical declared height & min_height for [2.4, 2.9]
    ov_pq = tmp_path / "ov_slab.parquet"
    poly_wkb = box(114.049, 22.539, 114.0491, 22.5391).wkb
    pq.write_table(
        pa.Table.from_pylist(
            [{"id": "ov_s1", "geometry": poly_wkb, "height": 2.9, "min_height": 2.4, "sources": [{"dataset": "OpenStreetMap"}]}]
        ),
        ov_pq,
    )
    ov_res = load_overture_parquet(ov_pq, dom, is_part_dataset=False)
    assert len(ov_res.buildings) == 1
    assert ov_res.buildings[0].h_exact_m == pytest.approx(2.9)
    assert ov_res.buildings[0].min_height_m == pytest.approx(2.4)


def test_b03_p1_04_osm_bowtie_way_retains_both_lobes_and_zero_coords_not_missing() -> None:
    """P1-04 / H05 / H06 / H07: Bowtie OSM way retains both lobes; 0.0 lat/lon valid; incomplete inline geom fails closed."""
    dom, _, _ = build_domain_spec_from_lonlat(-0.002, -0.002, 0.002, 0.002, acquisition_halo_m=0.0)
    # Self-intersecting bowtie centered at (0.0, 0.0) with two symmetric triangular lobes
    elems = [
        {"type": "node", "id": 1, "lon": -0.0005, "lat": -0.0005},
        {"type": "node", "id": 2, "lon": 0.0005, "lat": 0.0005},
        {"type": "node", "id": 3, "lon": 0.0005, "lat": -0.0005},
        {"type": "node", "id": 4, "lon": -0.0005, "lat": 0.0005},
        {"type": "way", "id": 50, "nodes": [1, 2, 3, 4, 1], "tags": {"building": "yes", "height": "12"}},
        # Square with a node strictly at (0.0, 0.0) (H05)
        {"type": "node", "id": 10, "lon": 0.0, "lat": 0.0},
        {"type": "node", "id": 11, "lon": 0.0002, "lat": 0.0},
        {"type": "node", "id": 12, "lon": 0.0002, "lat": 0.0002},
        {"type": "node", "id": 13, "lon": 0.0, "lat": 0.0002},
        {"type": "way", "id": 51, "nodes": [10, 11, 12, 13, 10], "tags": {"building": "yes", "height": "10"}},
        # Incomplete inline geometry with a missing/None coordinate -> must fail closed (H06)
        {
            "type": "way",
            "id": 52,
            "geometry": [
                {"lon": 0.0006, "lat": 0.0},
                None,
                {"lon": 0.0008, "lat": 0.0002},
                {"lon": 0.0006, "lat": 0.0002},
                {"lon": 0.0006, "lat": 0.0},
            ],
            "tags": {"building": "yes", "height": "10"},
        },
    ]
    res = parse_osm_object_graph(elems, dom)
    bowtie_recs = [r for r in res.buildings if r.osm_key == "way/50"]
    assert len(bowtie_recs) == 2, f"Expected both lobes of bowtie retained, got {len(bowtie_recs)}"
    assert bowtie_recs[0].geom.area == pytest.approx(bowtie_recs[1].geom.area, rel=0.05)

    zero_recs = [r for r in res.buildings if r.osm_key == "way/51"]
    assert len(zero_recs) == 1

    bad_inline = [r for r in res.buildings if r.osm_key == "way/52"]
    assert len(bad_inline) == 0


def test_b04_prepare_clean_polygon_refuses_silent_bowtie_area_loss() -> None:
    """primitives.prepare_clean_polygon refuses silently dropping half of a self-intersecting bowtie."""
    bowtie = Polygon([(0, 0), (10, 10), (10, 0), (0, 10), (0, 0)])
    assert prepare_clean_polygon(bowtie) is None


def test_b05_vertical_offset_m_unified_across_flat_and_pit_repair() -> None:
    """P2-01 & H14: Flat terrain applies vertical_offset_m, pit repair shifts thresholds & handles empty rim."""
    ext = Extent2D(-100.0, -100.0, 100.0, 100.0)
    surf, contract = build_flat_terrain(ext, resolution_m=20.0, constant_elevation_m=50.0, vertical_offset_m=30.0)
    assert float(surf.z.min()) == pytest.approx(20.0)
    assert float(surf.z.max()) == pytest.approx(20.0)

    # Pit repair with vertical_offset_m=10.0: world pit at z_world=-3.0 (z_local=-13.0) with rim z_world=3.0 (z_local=-7.0)
    z_world = np.full((11, 11), 3.0, dtype=np.float32)
    z_world[5, 5] = -3.0
    z_local = (z_world - 10.0).astype(np.float32)
    ws = np.full((11, 11), np.uint8(WaterState.LAND), dtype=np.uint8)
    bxy = np.array([[0.0, 0.0], [5.0, 5.0]], dtype=np.float64)
    bh = np.array([20.0, 20.0], dtype=np.float64)
    pres = repair_construction_pits_opt_in(
        surf.x, surf.y, z_local, ws, bldg_xy=bxy, bldg_h=bh, vertical_offset_m=10.0
    )
    assert pres.audit["repaired_pit_count"] == 1
    assert float(pres.z_repaired[5, 5]) > -8.0

    # Empty-rim all-pit domain must skip cleanly instead of crashing np.quantile (H14)
    z_all_low = np.full((5, 5), -5.0, dtype=np.float32)
    ws_s = np.full((5, 5), np.uint8(WaterState.LAND), dtype=np.uint8)
    pres_empty_rim = repair_construction_pits_opt_in(
        surf.x[:5], surf.y[:5], z_all_low, ws_s, bldg_xy=np.array([[float(surf.x[2]), float(surf.y[2])]]), bldg_h=np.array([20.0])
    )
    assert pres_empty_rim.audit["repaired_pit_count"] == 0
    assert any(s.get("reason") == "empty_rim" for s in pres_empty_rim.audit["skipped_candidates"])


def test_b06_h13_tall_height_supported_tracks_winning_roof_member() -> None:
    """H13: Losing taller low-trust member does not corrupt tall_height_supported of winning high-trust roof."""
    terrain, _ = build_flat_terrain(Extent2D(-50, -50, 50, 50), resolution_m=25.0, constant_elevation_m=0.0)
    members = [
        {"src_id": "osm:tower", "source": "osm", "geom": box(0, 0, 20, 20), "height_m": 80.0, "min_height_m": 0.0, "raw_min_height_m": 0.0, "is_part": False, "height_supported": True},
        {"src_id": "ov:bad_tall", "source": "overture_ml", "geom": box(0, 0, 20, 20), "height_m": 120.0, "min_height_m": 0.0, "raw_min_height_m": 0.0, "is_part": False, "height_supported": False},
    ]
    res = build_stepped_shell_group("G_TALL", members, terrain, repair_policy=GeometryRepairPolicy.urban_explicit())
    assert res.ok and res.artifact is not None, res.error
    assert res.artifact.z_top_m == pytest.approx(80.0, abs=1e-3)
    assert res.artifact.tall_height_supported is True


def test_b07_h20_ascii_stl_export_refuses_inplace_and_truncated(tmp_path: pathlib.Path) -> None:
    """H20: ASCII STL exporter refuses in-place overwrite and truncated binary STL."""
    bundle = _build_clean_pipeline_bundle(tmp_path)
    stl_p = bundle / CANONICAL_FILES["buildings_stl"]
    with pytest.raises(ValueError, match="in place"):
        export_named_ascii_stl(bundle, stl_p)

    # Truncate STL copy by 10 bytes
    bad_dir = tmp_path / "trunc"
    shutil.copytree(bundle, bad_dir)
    raw = (bad_dir / CANONICAL_FILES["buildings_stl"]).read_bytes()
    (bad_dir / CANONICAL_FILES["buildings_stl"]).write_bytes(raw[:-10])
    with pytest.raises(ValueError, match="size mismatch"):
        export_named_ascii_stl(bad_dir, tmp_path / "out.ascii.stl")


# ---------------------------------------------------------------------------
# Group C: Overture STAC exact matching, empty-AOI lockfile & per-entry AOI
# ---------------------------------------------------------------------------

def test_c01_p2_03_h15_overture_stac_exact_matching_and_non_parquet_rejection(tmp_path: pathlib.Path) -> None:
    """P2-03 & H15: Exact collection matching prevents building -> building_part cross-binding; non-Parquet rejected."""
    catalogs: dict[str, dict[str, Any]] = {
        "https://stac.test/catalog.json": {
            "latest": "2026-01-01.0",
            "links": [{"rel": "child", "title": "2026-01-01.0", "href": "2026-01-01.0/catalog.json"}],
        },
        "https://stac.test/2026-01-01.0/catalog.json": {
            "links": [{"rel": "child", "title": "buildings", "href": "buildings/catalog.json"}],
        },
        "https://stac.test/2026-01-01.0/buildings/catalog.json": {
            # ONLY building_part present — must NEVER match feature_type="building"!
            "links": [{"rel": "child", "title": "building_part", "href": "building_part/collection.json"}],
        },
        "https://stac.test/2026-01-01.0/buildings/building_part/collection.json": {
            "links": [{"rel": "item", "href": "part_0.json"}],
        },
        "https://stac.test/2026-01-01.0/buildings/building_part/part_0.json": {
            "bbox": [114.0, 22.5, 114.1, 22.6],
            "assets": {"aws": {"href": "https://example.test/not_a_parquet.html", "type": "text/html"}},
        },
    }

    class _Resp:
        def __init__(self, data: dict[str, Any]) -> None:
            self._data = data

        def json(self) -> dict[str, Any]:
            return self._data

    def _fake_get(url: str, **_kw: Any) -> _Resp:
        return _Resp(catalogs[url])

    with pytest.raises(RuntimeError, match="exact STAC collection `building`"):
        discover_overture_stac_assets("building", (114.01, 22.51, 114.02, 22.52), stac_root_url="https://stac.test/catalog.json", http_get=_fake_get)

    # Non-Parquet aws asset must be rejected (H15)
    with pytest.raises(RuntimeError, match="no valid Parquet asset"):
        discover_overture_stac_assets("building_part", (114.01, 22.51, 114.02, 22.52), stac_root_url="https://stac.test/catalog.json", http_get=_fake_get)

    # Valid empty-AOI extraction writes typed 0-row Parquet and complete lock entry
    out_pq = tmp_path / "empty_ov.parquet"
    p_out, entry = extract_overture_parquet_subset([], (114.01, 22.51, 114.02, 22.52), out_pq, feature_type="building_part", release="2026-01-01.0")
    assert p_out.exists()
    tbl = pq.read_table(p_out)
    assert len(tbl) == 0
    assert "building_id" in tbl.column_names
    assert entry.request_params["coverage_result"] == "empty"


def test_c02_h16_lockfile_per_entry_aoi_mismatch_rejected(tmp_path: pathlib.Path) -> None:
    """H16: Lockfile with mismatched per-entry aoi_lonlat is rejected by build_project."""
    osm_p = tmp_path / "osm.json"
    osm_p.write_text(json.dumps({"elements": []}), encoding="utf-8")
    lock_p = tmp_path / "inputs.lock.json"
    lock_p.write_text(
        json.dumps(
            {
                "schema_version": "0.1.0",
                "project_name": "aoi_test",
                "aoi_lonlat": [114.048, 22.538, 114.052, 22.542],
                "inputs": {
                    "osm": {
                        "path": "osm.json",
                        "sha256": _sha256_file(osm_p),
                        "aoi_lonlat": [110.0, 20.0, 110.1, 20.1],  # wrong city!
                        "completeness": {"status": "complete", "failures": []},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    yaml_p = tmp_path / "project.yaml"
    yaml_p.write_text(
        """
name: aoi_test
aoi:
  lon_min: 114.048
  lat_min: 22.538
  lon_max: 114.052
  lat_max: 22.542
terrain:
  mode: flat
  resolution_m: 25.0
inputs:
  osm_json: osm.json
  lockfile: inputs.lock.json
output_dir: out
""",
        encoding="utf-8",
    )
    cfg = ProjectConfig.from_yaml(yaml_p)
    with pytest.raises(LockfileVerificationError, match="does not cover project AOI"):
        build_project(cfg, offline=True)


# ---------------------------------------------------------------------------
# Group D: Single-field semantic mutation matrix (with artifacts re-hashed!)
# ---------------------------------------------------------------------------

def test_d01_p1_05_p1_06_single_field_mutation_matrix_standard_bundle(tmp_path: pathlib.Path) -> None:
    """Single-field semantic mutations are caught even after refreshing artifacts_sha256."""
    base = _build_clean_pipeline_bundle(tmp_path / "base", regional=False)

    def _mut_terrain_stl_sha(d: pathlib.Path) -> None:
        m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        m["terrain"]["stl_sha256"] = "0" * 64
        (d / "manifest.json").write_text(json.dumps(m), encoding="utf-8")

    def _mut_terrain_content_sha(d: pathlib.Path) -> None:
        m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        m["terrain"]["content_sha256"] = "f" * 64
        (d / "manifest.json").write_text(json.dumps(m), encoding="utf-8")

    def _mut_terrain_res(d: pathlib.Path) -> None:
        m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        m["terrain"]["resolution_m"] = 99.0
        (d / "manifest.json").write_text(json.dumps(m), encoding="utf-8")

    def _mut_domain_bounds(d: pathlib.Path) -> None:
        m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        m["domain"]["delivered_domain_local"]["xmax"] += 25.0
        (d / "manifest.json").write_text(json.dumps(m), encoding="utf-8")

    def _mut_connectivity_repairs(d: pathlib.Path) -> None:
        m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        m["buildings"]["connectivity_changing_repairs"] = 7
        (d / "manifest.json").write_text(json.dumps(m), encoding="utf-8")

    def _mut_quarantine_mismatch(d: pathlib.Path) -> None:
        qa = json.loads((d / "quarantine_audit.json").read_text(encoding="utf-8"))
        qa["groups_built"] = 999
        (d / "quarantine_audit.json").write_text(json.dumps(qa), encoding="utf-8")

    def _mut_bundle_kind_bypass(d: pathlib.Path) -> None:
        m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        m["bundle_kind"] = "canonical"
        m["pipeline_audits_required"] = False
        (d / "manifest.json").write_text(json.dumps(m), encoding="utf-8")

    def _mut_path_traversal(d: pathlib.Path) -> None:
        m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        m["artifacts_sha256"]["../outside.txt"] = "a" * 64
        (d / "manifest.json").write_text(json.dumps(m), encoding="utf-8")

    def _mut_catalog_col(col: str, fn: Callable[[Any], Any]) -> Callable[[pathlib.Path], None]:
        def _inner(d: pathlib.Path) -> None:
            p = d / CANONICAL_FILES["buildings_catalog"]
            rows = pq.read_table(p).to_pylist()
            rows[0][col] = fn(rows[0][col])
            pq.write_table(pa.Table.from_pylist(rows), p)
        return _inner

    def _mut_members_bad_min_height(d: pathlib.Path) -> None:
        p = d / CANONICAL_FILES["building_members"]
        rows = pq.read_table(p).to_pylist()
        rows[0]["min_height_m"] = float(rows[0]["height_m"]) + 1.0
        pq.write_table(pa.Table.from_pylist(rows), p)

    cases: list[tuple[str, Callable[[pathlib.Path], None], str, bool]] = [
        ("terrain_stl_sha", _mut_terrain_stl_sha, "manifest_semantic_counts", True),
        ("terrain_content_sha", _mut_terrain_content_sha, "manifest_semantic_counts", True),
        ("terrain_res", _mut_terrain_res, "manifest_semantic_counts", True),
        ("domain_bounds", _mut_domain_bounds, "manifest_semantic_counts", True),
        ("conn_repairs", _mut_connectivity_repairs, "parquet_provenance_and_changes_integrity", True),
        ("quarantine_groups_built", _mut_quarantine_mismatch, "pipeline_audit_json_validity", True),
        ("bundle_kind_bypass", _mut_bundle_kind_bypass, "geometry_contract_manifest", True),
        ("path_traversal", _mut_path_traversal, "manifest_artifacts_integrity", False),
        ("cat_signed_vol", _mut_catalog_col("signed_volume_m3", lambda v: float(v) + 50.0), "buildings_catalog_byte_spans_and_volumes", True),
        ("cat_z_top", _mut_catalog_col("z_top_m", lambda v: float(v) + 5.0), "buildings_catalog_byte_spans_and_volumes", True),
        ("cat_soffit_flag", _mut_catalog_col("has_elevated_soffit", lambda v: not bool(v)), "buildings_catalog_byte_spans_and_volumes", True),
        ("cat_max_ar", _mut_catalog_col("max_ar", lambda v: float(v) + 25.0), "buildings_catalog_byte_spans_and_volumes", True),
        ("cat_footprint_shift", _mut_catalog_col("footprint_wkb", lambda w: translate(Polygon(box(0, 0, 10, 10)), 2.0, 2.0).wkb), "buildings_catalog_byte_spans_and_volumes", True),
        ("cat_planar_overlap", _mut_catalog_col("planar_evidence_json", lambda _: json.dumps([{"area_m2": 100.0, "intervals": [[-4.0, 10.0], [5.0, 15.0]]}])), "buildings_catalog_byte_spans_and_volumes", True),
        ("members_min_h_ge_h", _mut_members_bad_min_height, "parquet_provenance_and_changes_integrity", True),
    ]
    for name, fn, exp_chk, do_rehash in cases:
        _assert_semantic_failure(base, tmp_path / f"mut_{name}", fn, exp_chk, rehash=do_rehash)


def test_d02_p2_04_h19_single_field_mutation_matrix_regional_bundle(tmp_path: pathlib.Path) -> None:
    """P2-04 & H19: Regional tiles Macdonald recomputation, budget enforcement, and byte-exact retained roles."""
    base = _build_clean_pipeline_bundle(tmp_path / "base_reg", regional=True)

    def _mut_tile_macdonald(d: pathlib.Path) -> None:
        p = d / "regional_experimental" / "z0_residual_tiles.parquet"
        rows = pq.read_table(p).to_pylist()
        rows[0]["z0_macdonald_raw_m"] = float(rows[0]["z0_macdonald_raw_m"]) + 0.25
        pq.write_table(pa.Table.from_pylist(rows), p)

    def _mut_tile_unknown_sum(d: pathlib.Path) -> None:
        p = d / "regional_experimental" / "z0_residual_tiles.parquet"
        rows = pq.read_table(p).to_pylist()
        rows[0]["water_frac"] = 0.6
        rows[0]["unknown_frac"] = 0.6
        pq.write_table(pa.Table.from_pylist(rows), p)

    def _mut_hard_budget(d: pathlib.Path) -> None:
        p = d / "regional_experimental" / "regional_manifest.json"
        rm = json.loads(p.read_text(encoding="utf-8"))
        rm["hard_triangle_budget"] = 1
        p.write_text(json.dumps(rm), encoding="utf-8")

    def _mut_retained_roles(d: pathlib.Path) -> None:
        p = d / "regional_experimental" / "buildings_retained.roles.uint8"
        raw = bytearray(p.read_bytes())
        if raw:
            raw[0] = int(ROLE_FACADE) if raw[0] != int(ROLE_FACADE) else 0
            p.write_bytes(bytes(raw))

    for name, fn in (
        ("tile_macdonald", _mut_tile_macdonald),
        ("tile_water_unknown", _mut_tile_unknown_sum),
        ("hard_budget", _mut_hard_budget),
        ("retained_roles", _mut_retained_roles),
    ):
        _assert_semantic_failure(base, tmp_path / f"rmut_{name}", fn, "regional_disjoint_inventory", rehash=True)


# ---------------------------------------------------------------------------
# Group E: Corrupt-artifact structured-FAIL tolerance & allow_nan=False
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "corrupt_target,payload",
    [
        ("buildings.stl", b"NOT_A_VALID_STL"),
        ("terrain.stl", b"\x00" * 50),
        ("buildings_catalog.parquet", b"CORRUPT_PARQUET_BYTES"),
        ("manifest.json", b"{not valid json"),
        ("buildings_above.obj", b"v NaN 0.0 0.0\nl 1 999\n"),
    ],
)
def test_e01_p2_06_corrupt_artifacts_return_structured_fail_without_crashing(
    tmp_path: pathlib.Path,
    corrupt_target: str,
    payload: bytes,
) -> None:
    """P2-06: Corrupted binary/Parquet/JSON/OBJ files produce structured FAIL reports with strict valid JSON."""
    base = _build_clean_pipeline_bundle(tmp_path / f"base_{corrupt_target.replace('.', '_')}", regional=False)
    (base / corrupt_target).write_bytes(payload)
    rep = verify_artifact_directory(base, level=VerificationLevel.FULL)
    assert rep.overall_acceptance == VerificationStatus.FAIL
    # Strict RFC 8259 JSON serialization (no NaN/Infinity allowed!)
    serialized = json.dumps(rep.to_dict(), allow_nan=False)
    assert '"overall_acceptance": "FAIL"' in serialized
