"""Adversarial regression suite covering all v0.1.2 correctness and verification fixes.

Locks down:
  - P0-1: Narrow legitimate V-notch preservation & end-to-end footprint fidelity bounds
  - P0-2: Non-destructive Overpass element merge (skeleton cannot strip tags/heights)
  - P0-3: Partial missing OSM relation members (building fallback + multipolygon quarantine + verify FAIL)
  - P0-4: Complete manifest artifacts_sha256 coverage, audit JSONs, Parquet semantic checks, length_unit & counts
  - P0-5: Integrated regional_experimental verification & manifest hashing
  - P0-6: Strict AND logic for DSM roof-piercing override
  - P1-1: Strict lockfile schema (aoi_lonlat, completeness.status, unpinned YAML inputs) & Overture release pinning
  - P1-2 / P1-3: Strict YAML schema rejecting unknown keys, all 7 example YAMLs (7 Shenzhen anchors, 15 km enabled)
  - P1-4: Hard triangle budget infeasibility error reporting minimum required budget
  - P1-5: YAML water polygon GeoJSON wiring & exact Voronoi-cell area-weighted water fraction
  - P1-6: Full-segment feature attachment against sharp STL edges + duplicate/degenerate rejection
  - P1-7 / §11.4: Honest catalog grounding coverage (skipped soffits) & affected roof triangle area wording
  - P1-8: ASCII STL export rejects unknown role bytes and missing role sidecar when split_by_role=True
  - §6: Malformed planar_evidence interval (no IndexError), CLI error attribution, MIT attribution, atomic commit
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import shutil
from unittest.mock import MagicMock

from click.testing import CliRunner
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from shapely.geometry import Polygon, box

from geo2cfd.cli import main as cli_main
from geo2cfd.config import ConfigValidationError, ProjectConfig
from geo2cfd.constants import CANONICAL_FILES, ROLE_FACADE, ROLE_FOUNDATION_BOTTOM, ROLE_ROOF
from geo2cfd.contracts.audit import AssessmentCategory, VerificationLevel, VerificationStatus
from geo2cfd.contracts.domain import Extent2D
from geo2cfd.contracts.terrain import WaterState
from geo2cfd.export.ascii_stl import export_named_ascii_stl
from geo2cfd.fetch.overpass import fetch_overpass_buildings
from geo2cfd.fetch.overture import discover_overture_stac_assets
from geo2cfd.geometry.primitives import prepare_clean_polygon
from geo2cfd.geometry.stepped_shell import build_stepped_shell_group, extrude_isolated_prism
from geo2cfd.pipeline import LockfileVerificationError, build_project
from geo2cfd.policies.repair import GeometryRepairPolicy
from geo2cfd.regional.thinning import (
    ProtectionAnchor,
    RegionalBudgetInfeasibleError,
    RegionalThinningConfig,
    run_experimental_regional_thinning,
)
from geo2cfd.terrain.builder import build_flat_terrain
from geo2cfd.terrain.surface import TerrainSurface
from geo2cfd.verify.runner import verify_artifact_directory
from tests.fixtures.synthetic import write_binary_stl, write_canonical_artifact_dir, make_prism_mesh, make_terrain_grid_stl

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
QUICKSTART_DIR = REPO_ROOT / "examples" / "synthetic_quickstart"


def _sha256(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _rehash_manifest(out_dir: pathlib.Path, filenames: list[str] | None = None) -> dict:
    mp = out_dir / CANONICAL_FILES["manifest"]
    m = json.loads(mp.read_text(encoding="utf-8"))
    targets = filenames if filenames is not None else list((m.get("artifacts_sha256") or {}).keys())
    for fn in targets:
        fp = out_dir / fn
        if fp.exists():
            m["artifacts_sha256"][fn] = _sha256(fp)
    mp.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
    return m


def _copy_quickstart(dst: pathlib.Path) -> pathlib.Path:
    shutil.copytree(QUICKSTART_DIR, dst, ignore=shutil.ignore_patterns("output"))
    return dst / "project.yaml"


def _v_notch_polygon(n_notches: int = 10, width: float = 4.0, depth: float = 95.0) -> Polygon:
    """100 m x 100 m square with ``n_notches`` narrow V-notches cut into its north edge."""
    coords = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0)]
    pitch = 100.0 / (n_notches + 1)
    for k in range(n_notches, 0, -1):
        cx = k * pitch
        coords.append((cx + 0.5 * width, 100.0))
        coords.append((cx, 100.0 - depth))
        coords.append((cx - 0.5 * width, 100.0))
    coords.append((0.0, 100.0))
    poly = Polygon(coords)
    assert poly.is_valid
    return poly


def test_p0_1_v_notches_preserved_and_fidelity_bounded() -> None:
    poly = _v_notch_polygon(n_notches=10, width=4.0, depth=95.0)
    expected_area = 10_000.0 - 10 * (0.5 * 4.0 * 95.0)  # 8,100 m^2
    assert poly.area == pytest.approx(expected_area, abs=1e-6)

    rp = GeometryRepairPolicy.urban_explicit()
    prep = prepare_clean_polygon(
        poly,
        min_area=rp.min_member_area_m2,
        min_edge=rp.min_edge_len_m,
        min_hole_area=rp.min_hole_area_m2,
        max_simplify_area_drift_frac=rp.max_simplify_area_drift_frac,
    )
    assert prep is not None
    _ext, _holes, net_area, _ndrop, _mod = prep
    # Must NOT silently fill the 10 V-notches to 10,000 m^2 (+23.46% inflation)
    assert abs(net_area - expected_area) / expected_area <= rp.max_simplify_area_drift_frac

    terrain, _ = build_flat_terrain(Extent2D(-20.0, -20.0, 120.0, 120.0), resolution_m=20.0)
    member = {"src_id": "vnotch:1", "source": "osm", "geom": poly, "height_m": 20.0}

    # Strict urban_explicit refuses the 2.41-deg acute knife-edges via quarantine rather than filling them
    res_strict = extrude_isolated_prism("g_notches", member, terrain, repair_policy=rp)
    assert not res_strict.ok and "folded_hairpin_edges=10" in str(res_strict.error)
    res_strict_step = build_stepped_shell_group("g_notches", [member], terrain, repair_policy=rp)
    assert not res_strict_step.ok and "folded_hairpin_edges" in str(res_strict_step.error)

    # Regional profile resolves acute apexes via logged pinch_relief_cut without silently filling to 10,000 m^2
    res_reg = build_stepped_shell_group("g_notches", [member], terrain, repair_policy=GeometryRepairPolicy.regional())
    if res_reg.ok and res_reg.artifact is not None:
        assert res_reg.artifact.signed_volume_m3 < 9_000.0 * 24.0
        assert any(c.operation == "pinch_relief_cut" for c in res_reg.artifact.geometry_changes)

    # Wider legitimate V-notch (8 m wide x 95 m deep, ~4.8 deg apex) extrudes cleanly in urban_explicit
    poly_wide = _v_notch_polygon(n_notches=5, width=8.0, depth=95.0)
    exp_wide = 10_000.0 - 5 * (0.5 * 8.0 * 95.0)
    res_wide = extrude_isolated_prism(
        "g_notches_wide",
        {"src_id": "vnotch:wide", "source": "osm", "geom": poly_wide, "height_m": 20.0},
        terrain,
        repair_policy=rp,
    )
    assert res_wide.ok and res_wide.artifact is not None
    assert res_wide.artifact.footprint_area_drift_pct <= 0.5
    assert res_wide.artifact.signed_volume_m3 == pytest.approx(exp_wide * 24.0, rel=0.005)


def test_p0_2_overpass_skeleton_cannot_strip_tags_from_full_way(tmp_path: pathlib.Path) -> None:
    full_payload = {
        "osm3s": {"timestamp_osm_base": "2026-12-01T00:00:00Z"},
        "elements": [
            {
                "type": "way",
                "id": 102,
                "version": 1,
                "nodes": [1, 2, 3, 4, 1],
                "tags": {"building:part": "commercial", "height": "60"},
            },
            # Same-version skeleton record emitted by `>; out skel qt;`
            {
                "type": "way",
                "id": 102,
                "version": 1,
                "nodes": [1, 2, 3, 4, 1],
            },
            # Newer-version skeleton record omitting `tags` key must not erase prior tags either
            {
                "type": "way",
                "id": 103,
                "version": 2,
                "nodes": [1, 2, 3, 4, 1],
                "tags": {"building": "yes", "height": "45"},
            },
            {
                "type": "way",
                "id": 103,
                "version": 3,
                "nodes": [1, 2, 3, 4, 1],
            },
        ],
    }

    resp = MagicMock(status_code=200, headers={}, content=json.dumps(full_payload).encode("utf-8"))
    resp.json.return_value = full_payload

    out_p, _entry = fetch_overpass_buildings(
        0.0, 0.0, 0.004, 0.004, tmp_path / "cache", http_post=lambda *a, **k: resp
    )
    merged = json.loads(out_p.read_text(encoding="utf-8"))["elements"]
    by_id = {int(e["id"]): e for e in merged if e["type"] == "way"}
    assert by_id[102]["tags"]["height"] == "60"
    assert by_id[103]["tags"]["height"] == "45"


@pytest.mark.parametrize("drop_way_id,expect_quarantine", [(101, False), (102, False), (202, True)])
def test_p0_3_partial_missing_osm_relation_members_detected_and_fail_verify(
    tmp_path: pathlib.Path, drop_way_id: int, expect_quarantine: bool
) -> None:
    proj_dir = tmp_path / f"drop_{drop_way_id}"
    yp = _copy_quickstart(proj_dir)
    osm_p = proj_dir / "synthetic_osm.json"
    data = json.loads(osm_p.read_text(encoding="utf-8"))
    data["elements"] = [
        e for e in data["elements"] if not (e.get("type") == "way" and int(e.get("id", -1)) == drop_way_id)
    ]
    osm_p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    lock_p = proj_dir / "synthetic_lock.json"
    lock = json.loads(lock_p.read_text(encoding="utf-8"))
    lock["inputs"]["osm"]["sha256"] = _sha256(osm_p)
    lock_p.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")

    res = build_project(ProjectConfig.from_yaml(yp), offline=True)
    assert res.manifest["source_integrity"]["incomplete_relations_in_domain"] >= 1
    if expect_quarantine:
        assert res.groups_quarantined >= 1
    else:
        assert res.audits["fusion"]["ingest_stats"]["osm"]["incomplete_building_relations_fallback_to_outline"] == 1

    rep = verify_artifact_directory(res.output_dir, level=VerificationLevel.FULL)
    assert rep.overall_acceptance == VerificationStatus.FAIL
    src_chk = next(c for c in rep.checks if c.check == "source_relation_integrity")
    assert src_chk.status == VerificationStatus.FAIL


def test_p0_4_manifest_hash_coverage_parquets_audits_and_semantics(tmp_path: pathlib.Path) -> None:
    yp = _copy_quickstart(tmp_path / "base")
    base_res = build_project(ProjectConfig.from_yaml(yp), offline=True)
    assert verify_artifact_directory(base_res.output_dir, level=VerificationLevel.FULL).overall_acceptance == VerificationStatus.PASS

    # 1. Wipe building_members.parquet AND remove its hash key -> FAIL
    d1 = tmp_path / "wipe_members"
    shutil.copytree(base_res.output_dir, d1)
    (d1 / CANONICAL_FILES["building_members"]).write_bytes(b"")
    mp = d1 / CANONICAL_FILES["manifest"]
    m = json.loads(mp.read_text(encoding="utf-8"))
    del m["artifacts_sha256"][CANONICAL_FILES["building_members"]]
    mp.write_text(json.dumps(m, indent=2), encoding="utf-8")
    r1 = verify_artifact_directory(d1, level=VerificationLevel.FULL)
    assert r1.overall_acceptance == VerificationStatus.FAIL
    assert next(c for c in r1.checks if c.check == "manifest_artifacts_integrity").status == VerificationStatus.FAIL

    # 2. Delete a pipeline audit JSON and drop its hash -> FAIL
    d2 = tmp_path / "drop_audit"
    shutil.copytree(base_res.output_dir, d2)
    (d2 / "quarantine_audit.json").unlink()
    mp2 = d2 / CANONICAL_FILES["manifest"]
    m2 = json.loads(mp2.read_text(encoding="utf-8"))
    del m2["artifacts_sha256"]["quarantine_audit.json"]
    mp2.write_text(json.dumps(m2, indent=2), encoding="utf-8")
    assert verify_artifact_directory(d2, level=VerificationLevel.FULL).overall_acceptance == VerificationStatus.FAIL

    # 3. Mutate length_unit="ft", groups=999, triangles=0 -> FAIL
    d3 = tmp_path / "bad_sem"
    shutil.copytree(base_res.output_dir, d3)
    mp3 = d3 / CANONICAL_FILES["manifest"]
    m3 = json.loads(mp3.read_text(encoding="utf-8"))
    m3["length_unit"] = "ft"
    m3["buildings"]["groups"] = 999
    m3["buildings"]["triangles"] = 0
    mp3.write_text(json.dumps(m3, indent=2), encoding="utf-8")
    r3 = verify_artifact_directory(d3, level=VerificationLevel.FULL)
    assert r3.overall_acceptance == VerificationStatus.FAIL
    assert next(c for c in r3.checks if c.check == "geometry_contract_manifest").status == VerificationStatus.FAIL
    assert next(c for c in r3.checks if c.check == "manifest_semantic_counts").status == VerificationStatus.FAIL


def test_p0_5_regional_outputs_verified_by_main_runner(tmp_path: pathlib.Path) -> None:
    yp = _copy_quickstart(tmp_path / "reg_proj")
    yp.write_text(
        yp.read_text(encoding="utf-8")
        + "\nregional_experimental:\n  enabled: true\n  soft_triangle_target: 500\n  perimeter_clearance_m: 10.0\n  tile_size_m: 200.0\n",
        encoding="utf-8",
    )
    res = build_project(ProjectConfig.from_yaml(yp), offline=True)
    assert res.manifest["regional_experimental"]["enabled"] is True
    assert "regional_experimental/buildings_retained.stl" in res.manifest["artifacts_sha256"]
    rep_ok = verify_artifact_directory(res.output_dir, level=VerificationLevel.FULL)
    assert rep_ok.overall_acceptance == VerificationStatus.PASS, [c.findings for c in rep_ok.checks if c.findings]

    # Truncate buildings_retained.stl to 0 bytes -> main verifier MUST FAIL
    (res.output_dir / "regional_experimental" / "buildings_retained.stl").write_bytes(b"")
    rep_bad = verify_artifact_directory(res.output_dir, level=VerificationLevel.FULL)
    assert rep_bad.overall_acceptance == VerificationStatus.FAIL
    assert next(c for c in rep_bad.checks if c.check == "regional_disjoint_inventory").status == VerificationStatus.FAIL


def test_p0_6_dsm_override_requires_and_boolean_true(tmp_path: pathlib.Path) -> None:
    x = np.linspace(0.0, 100.0, 11)
    y = np.linspace(0.0, 100.0, 11)
    z = np.zeros((11, 11))
    z[5, 5] = 27.0  # Pierces 20 m roof by 7 m
    tris, roles = make_prism_mesh(40, 40, 60, 60, -4.0, 20.0)
    groups = [
        {
            "group_id": "g1",
            "tris": tris,
            "roles": roles,
            "expected_volume_m3": 400.0 * 24.0,
            "z_bot_m": -4.0,
            "footprint_poly": box(40, 40, 60, 60),
            "planar_evidence": [{"area_m2": 400.0, "intervals": [[-4.0, 20.0]]}],
        }
    ]

    for label, mode, override, expect_pass in [
        ("dtm_false", "dtm", False, False),
        ("dsm_false", "dsm", False, False),
        ("dsm_str_true", "dsm", "true", False),
        ("dtm_true", "dtm", True, False),
        ("dsm_true", "dsm", True, True),
    ]:
        d = write_canonical_artifact_dir(
            tmp_path / label,
            groups=groups,
            terrain_x=x,
            terrain_y=y,
            terrain_z=z,
            manifest_overrides={
                "terrain": {
                    "mode": mode,
                    "suitability": "unvalidated" if mode == "dsm" else "metadata_supported_dtm",
                    "experimental_dsm_override": override,
                }
            },
        )
        rep = verify_artifact_directory(d, level=VerificationLevel.FULL)
        gnd = next(c for c in rep.checks if c.check == "buildings_grounding_exact_overlay")
        assert (gnd.status == VerificationStatus.PASS) is expect_pass, (label, gnd.findings)
        assert "affected_roof_triangle_area_m2" in gnd.metrics
        assert "upper bound" in " ".join(gnd.findings)


def test_p1_1_strict_lockfile_schema_and_overture_release_pinning(tmp_path: pathlib.Path) -> None:
    proj = tmp_path / "lock_strict"
    yp = _copy_quickstart(proj)
    lock_p = proj / "synthetic_lock.json"
    orig_lock = json.loads(lock_p.read_text(encoding="utf-8"))

    # Missing aoi_lonlat
    l1 = json.loads(json.dumps(orig_lock))
    del l1["aoi_lonlat"]
    lock_p.write_text(json.dumps(l1), encoding="utf-8")
    with pytest.raises(LockfileVerificationError, match="aoi_lonlat"):
        build_project(ProjectConfig.from_yaml(yp), offline=True)

    # AOI drift > 1e-6 deg
    l2 = json.loads(json.dumps(orig_lock))
    l2["aoi_lonlat"][0] = 5e-5
    lock_p.write_text(json.dumps(l2), encoding="utf-8")
    with pytest.raises(LockfileVerificationError, match="AOI"):
        build_project(ProjectConfig.from_yaml(yp), offline=True)

    # Missing completeness
    l3 = json.loads(json.dumps(orig_lock))
    del l3["inputs"]["osm"]["completeness"]
    lock_p.write_text(json.dumps(l3), encoding="utf-8")
    with pytest.raises(LockfileVerificationError, match="completeness"):
        build_project(ProjectConfig.from_yaml(yp), offline=True)

    # Missing completeness.status
    l4 = json.loads(json.dumps(orig_lock))
    l4["inputs"]["osm"]["completeness"] = {}
    lock_p.write_text(json.dumps(l4), encoding="utf-8")
    with pytest.raises(LockfileVerificationError, match="completeness"):
        build_project(ProjectConfig.from_yaml(yp), offline=True)

    # Unpinned YAML explicit path when lockfile is active
    lock_p.write_text(json.dumps(orig_lock), encoding="utf-8")
    (proj / "extra.parquet").write_bytes(b"x")
    yp.write_text(yp.read_text(encoding="utf-8") + "  overture_buildings: extra.parquet\n", encoding="utf-8")
    with pytest.raises(LockfileVerificationError, match="not pinned"):
        build_project(ProjectConfig.from_yaml(yp), offline=True)

    # Overture explicit missing release refuses silent fallback
    root_cat = {
        "latest": "2026-10-01.0",
        "links": [{"rel": "child", "title": "2026-10-01.0", "href": "2026-10-01.0/catalog.json"}],
    }
    resp = MagicMock()
    resp.json.return_value = root_cat
    with pytest.raises(RuntimeError, match="Refusing to silently substitute"):
        discover_overture_stac_assets("building", (0, 0, 1, 1), release="2099-12-01.0", http_get=lambda *a, **k: resp)


def test_p1_2_and_p1_3_all_example_yamls_and_strict_schema(tmp_path: pathlib.Path) -> None:
    yamls = sorted((REPO_ROOT / "examples").rglob("*.yaml"))
    assert len(yamls) >= 7
    loaded = {yp.name if yp.name != "project.yaml" else yp.parent.name: ProjectConfig.from_yaml(yp) for yp in yamls}

    assert len(loaded["shenzhen_90km_regional.yaml"].regional_experimental.anchors) == 7
    assert loaded["regional_15km_experimental"].regional_experimental.enabled is True
    assert len(loaded["regional_15km_experimental"].regional_experimental.anchors) == 1

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("name: bad\nregional_experimental:\n  anchors_local_xy_r_m: {}\n", encoding="utf-8")
    with pytest.raises(ConfigValidationError, match="Unknown configuration key"):
        ProjectConfig.from_yaml(bad_yaml)


def test_p1_4_hard_triangle_budget_infeasible_raises(tmp_path: pathlib.Path) -> None:
    yp = _copy_quickstart(tmp_path / "budget")
    res = build_project(ProjectConfig.from_yaml(yp), offline=True)
    dl = res.manifest["domain"]["delivered_domain_local"]
    ext = Extent2D(dl["xmin"], dl["ymin"], dl["xmax"], dl["ymax"])
    t_surf, _ = build_flat_terrain(ext, resolution_m=20.0)
    cfg = RegionalThinningConfig(
        hard_triangle_budget=1,
        perimeter_clearance_m=0.0,
        anchors=(ProtectionAnchor("all", 0.0, 0.0, 5000.0),),
    )
    with pytest.raises(RegionalBudgetInfeasibleError) as exc_info:
        run_experimental_regional_thinning(
            res.output_dir / CANONICAL_FILES["buildings_stl"],
            res.output_dir / CANONICAL_FILES["buildings_roles"],
            res.output_dir / CANONICAL_FILES["buildings_catalog"],
            t_surf,
            ext,
            tmp_path / "reg_out",
            config=cfg,
        )
    assert exc_info.value.mandatory_triangles == res.total_triangles
    assert str(res.total_triangles) in str(exc_info.value)


def test_p1_5_water_geojson_wiring_and_area_weighted_fraction(tmp_path: pathlib.Path) -> None:
    proj = tmp_path / "water_proj"
    yp = _copy_quickstart(proj)
    # Local GeoJSON marking western half x < -100 as ocean
    w_gj = {
        "type": "FeatureCollection",
        "crs": "local",
        "features": [
            {
                "type": "Feature",
                "properties": {"water_kind": "ocean"},
                "geometry": {"type": "Polygon", "coordinates": [[[-300, -300], [-100, -300], [-100, 300], [-300, 300], [-300, -300]]]},
            }
        ],
    }
    wp = proj / "water.geojson"
    wp.write_text(json.dumps(w_gj), encoding="utf-8")
    lp = proj / "synthetic_lock.json"
    lock_d = json.loads(lp.read_text(encoding="utf-8"))
    lock_d["inputs"]["water_polygons"] = {
        "provider": "synthetic_original",
        "path": "water.geojson",
        "sha256": _sha256(wp),
        "completeness": {"status": "complete", "failures": []},
    }
    lp.write_text(json.dumps(lock_d, indent=2) + "\n", encoding="utf-8")
    txt = yp.read_text(encoding="utf-8").replace(
        "  nodata_policy: error\n",
        "  nodata_policy: error\n  water_polygons_geojson: water.geojson\n",
    )
    txt += "\nregional_experimental:\n  enabled: true\n  soft_triangle_target: 1000\n  perimeter_clearance_m: 10.0\n  tile_size_m: 200.0\n"
    yp.write_text(txt, encoding="utf-8")
    res = build_project(ProjectConfig.from_yaml(yp), offline=True)
    assert res.audits["fusion"]["terrain_metrics"]["water_source"] == "water_polygons_geojson"
    tiles = pq.read_table(res.output_dir / "regional_experimental" / "z0_residual_tiles.parquet")
    assert max(tiles["water_frac"].to_pylist()) > 0.25

    # Exact area-weighted check: x nodes [0, 50, 100], tile [0, 60] (Voronoi cells: [0,25]=25m, [25,75]=50m, [75,100]=25m)
    # Only node 0 (x=0) is water -> true overlap = 25/60, NOT 1/2!
    x = np.array([0.0, 50.0, 100.0], dtype=np.float32)
    y = np.array([0.0, 50.0, 100.0], dtype=np.float32)
    z = np.zeros((3, 3), dtype=np.float32)
    ws = np.full((3, 3), np.uint8(WaterState.LAND), dtype=np.uint8)
    ws[:, 0] = np.uint8(WaterState.WATER_OCEAN)
    tsurf = TerrainSurface(x, y, z, water_state=ws)
    tris, roles = make_prism_mesh(65, 40, 75, 50, -4.0, 10.0)
    d = write_canonical_artifact_dir(
        tmp_path / "aw_full",
        groups=[{
            "group_id": "g1", "tris": tris, "roles": roles,
            "expected_volume_m3": 1400.0, "z_bot_m": -4.0,
            "footprint_poly": box(65, 40, 75, 50),
            "planar_evidence": [{"area_m2": 100.0, "intervals": [[-4.0, 10.0]]}],
        }],
        terrain_x=x, terrain_y=y, terrain_z=z,
    )
    reg_res = run_experimental_regional_thinning(
        d / CANONICAL_FILES["buildings_stl"],
        d / CANONICAL_FILES["buildings_roles"],
        d / CANONICAL_FILES["buildings_catalog"],
        tsurf,
        Extent2D(0.0, 0.0, 100.0, 100.0),
        tmp_path / "aw_reg",
        config=RegionalThinningConfig(tile_size_m=60.0, perimeter_clearance_m=0.0, soft_triangle_target=0),
    )
    t_tbl = pq.read_table(reg_res.residual_tiles_path).to_pylist()
    t00 = next(r for r in t_tbl if r["tx_idx"] == 0 and r["ty_idx"] == 0)
    assert t00["water_frac"] == pytest.approx(25.0 / 60.0, abs=1e-4)


def test_p1_6_feature_segment_chord_and_duplicates_rejected(tmp_path: pathlib.Path) -> None:
    yp = _copy_quickstart(tmp_path / "feat")
    res = build_project(ProjectConfig.from_yaml(yp), offline=True)
    obj_p = res.output_dir / CANONICAL_FILES["features_obj"]
    lines = obj_p.read_text(encoding="ascii").splitlines()
    v_lines = [ln for ln in lines if ln.startswith("v ")]
    l_lines = [ln for ln in lines if ln.startswith("l ")]
    verts = np.array([[float(tok) for tok in ln.split()[1:4]] for ln in v_lines])
    # Pick the two farthest vertices (cross-building interior chord!)
    dmat = np.linalg.norm(verts[:, None, :] - verts[None, :, :], axis=2)
    i_max, j_max = np.unravel_index(int(np.argmax(dmat)), dmat.shape)

    # Case 1: duplicate chord
    d_dup = tmp_path / "feat_dup"
    shutil.copytree(res.output_dir, d_dup)
    (d_dup / CANONICAL_FILES["features_obj"]).write_text(
        "\n".join(v_lines + [f"l {i_max + 1} {j_max + 1}"] * len(l_lines)) + "\n", encoding="ascii"
    )
    _rehash_manifest(d_dup, [CANONICAL_FILES["features_obj"]])
    r_dup = verify_artifact_directory(d_dup, level=VerificationLevel.FULL)
    assert r_dup.overall_acceptance == VerificationStatus.FAIL
    fc_dup = next(c for c in r_dup.checks if c.check == "above_ground_features_exact")
    assert fc_dup.metrics["duplicate_segments"] == len(l_lines) - 1
    assert fc_dup.metrics["detached_from_buildings_segments"] >= 1

    # Case 2: single unique cross-building chord
    d_one = tmp_path / "feat_one"
    shutil.copytree(res.output_dir, d_one)
    (d_one / CANONICAL_FILES["features_obj"]).write_text(
        "\n".join(v_lines + [f"l {i_max + 1} {j_max + 1}"]) + "\n", encoding="ascii"
    )
    mp = d_one / CANONICAL_FILES["manifest"]
    m = json.loads(mp.read_text(encoding="utf-8"))
    m["features"]["segments"] = 1
    m["artifacts_sha256"][CANONICAL_FILES["features_obj"]] = _sha256(d_one / CANONICAL_FILES["features_obj"])
    mp.write_text(json.dumps(m, indent=2), encoding="utf-8")
    r_one = verify_artifact_directory(d_one, level=VerificationLevel.FULL)
    fc_one = next(c for c in r_one.checks if c.check == "above_ground_features_exact")
    assert fc_one.status == VerificationStatus.FAIL
    assert fc_one.metrics["detached_from_buildings_segments"] == 1


def test_p1_7_catalog_grounding_reports_honest_skipped_coverage(tmp_path: pathlib.Path) -> None:
    yp = _copy_quickstart(tmp_path / "cov")
    res = build_project(ProjectConfig.from_yaml(yp), offline=True)
    rep = verify_artifact_directory(res.output_dir, level=VerificationLevel.FULL)
    cat_gnd = next(c for c in rep.checks if c.check == "catalog_footprint_grounding_exact")
    assert cat_gnd.coverage.tested == 0
    assert cat_gnd.coverage.total == 1
    assert cat_gnd.metrics["skipped_groups"] == 1
    assert cat_gnd.metrics["skip_reasons"] == {"has_elevated_soffit": 1}
    assert cat_gnd.status == VerificationStatus.NOT_APPLICABLE


def test_p1_8_ascii_stl_export_rejects_invalid_and_missing_roles(tmp_path: pathlib.Path) -> None:
    yp = _copy_quickstart(tmp_path / "exp")
    res = build_project(ProjectConfig.from_yaml(yp), offline=True)
    roles_p = res.output_dir / CANONICAL_FILES["buildings_roles"]
    arr = bytearray(roles_p.read_bytes())
    arr[0] = 255
    roles_p.write_bytes(bytes(arr))

    with pytest.raises(ValueError, match="unknown role byte"):
        export_named_ascii_stl(res.output_dir, tmp_path / "out.ascii.stl", split_by_role=True)

    roles_p.unlink()
    with pytest.raises(FileNotFoundError, match="buildings.roles.uint8"):
        export_named_ascii_stl(res.output_dir, tmp_path / "out.ascii.stl", split_by_role=True)


def test_sec6_planar_index_error_mit_attribution_cli_and_atomic_commit(tmp_path: pathlib.Path) -> None:
    proj = tmp_path / "eng"
    yp = _copy_quickstart(proj)
    res = build_project(ProjectConfig.from_yaml(yp), offline=True)

    # Synthetic MIT quickstart must NOT emit OSM ODbL attribution
    attr = json.loads((res.output_dir / "attribution_report.json").read_text(encoding="utf-8"))
    assert all("ODbL" not in str(item.get("license", "")) for item in attr)
    assert any(item.get("license") == "MIT" for item in attr)

    # Atomic commit: stale file in output dir is removed after clean rebuild
    stale = res.output_dir / "stale_leftover.txt"
    stale.write_text("old", encoding="utf-8")
    res2 = build_project(ProjectConfig.from_yaml(yp), offline=True)
    assert not (res2.output_dir / "stale_leftover.txt").exists()

    # Malformed planar_evidence_json interval `[1]` produces FAIL (no unhandled IndexError)
    cat_p = res2.output_dir / CANONICAL_FILES["buildings_catalog"]
    tbl = pq.read_table(cat_p).to_pydict()
    tbl["planar_evidence_json"] = [json.dumps([{"area_m2": 100.0, "intervals": [[1]]}])]
    pq.write_table(pa.Table.from_pydict(tbl), cat_p)
    _rehash_manifest(res2.output_dir, [CANONICAL_FILES["buildings_catalog"]])
    rep = verify_artifact_directory(res2.output_dir, level=VerificationLevel.FULL)
    assert rep.overall_acceptance == VerificationStatus.FAIL
    cat_chk = next(c for c in rep.checks if c.check == "buildings_catalog_byte_spans_and_volumes")
    assert cat_chk.metrics["planar_evidence_parse_errors"] == 1

    # CLI verify: internal ValueError is NOT blamed on --profile
    runner = CliRunner()
    r_prof = runner.invoke(cli_main, ["verify", str(res2.output_dir), "--profile", "bogus"])
    assert r_prof.exit_code == 2
    assert "--profile" in r_prof.output
