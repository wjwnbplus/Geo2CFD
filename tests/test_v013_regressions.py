"""Adversarial regression suite locking down every v0.1.3 output-safety and correctness fix."""
from __future__ import annotations

import hashlib
import json
import pathlib
import shutil
from unittest.mock import MagicMock, patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Polygon, box

from geo2cfd import pipeline as pipeline_mod
from geo2cfd.config import ConfigValidationError, ProjectConfig
from geo2cfd.constants import CANONICAL_FILES, OUTPUT_DIR_MARKER, ROLE_SOFFIT
from geo2cfd.contracts.audit import VerificationLevel, VerificationStatus
from geo2cfd.fetch.overture import discover_overture_stac_assets
from geo2cfd.geometry.primitives import prepare_clean_polygon
from geo2cfd.pipeline import LockfileVerificationError, OutputDirectorySafetyError, build_project
from geo2cfd.policies.repair import GeometryRepairPolicy
from geo2cfd.verify.runner import verify_artifact_directory
from geo2cfd.verify.stl import read_binary_stl
from tests.fixtures.synthetic import make_prism_mesh, write_canonical_artifact_dir

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
QUICKSTART_DIR = REPO_ROOT / "examples" / "synthetic_quickstart"


def _sha256(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _copy_quickstart(dst: pathlib.Path) -> pathlib.Path:
    shutil.copytree(QUICKSTART_DIR, dst, ignore=shutil.ignore_patterns("output"))
    return dst / "project.yaml"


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


def _pin_in_lock(proj: pathlib.Path, key: str, rel_file: str) -> None:
    lp = proj / "synthetic_lock.json"
    lock = json.loads(lp.read_text(encoding="utf-8"))
    lock["inputs"][key] = {
        "provider": "synthetic_original",
        "dataset": key,
        "release": "v0.1.3",
        "path": rel_file,
        "sha256": _sha256(proj / rel_file),
        "license": "MIT",
        "completeness": {"status": "complete", "failures": []},
    }
    lp.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")


def test_p0_01_output_dir_safety_blocks_project_input_and_unowned_dirs(tmp_path: pathlib.Path) -> None:
    # 1. output_dir: . must NOT wipe project.yaml or synthetic_lock.json
    proj = tmp_path / "dot_out"
    yp = _copy_quickstart(proj)
    yp.write_text(yp.read_text(encoding="utf-8").replace("output_dir: output", "output_dir: ."), encoding="utf-8")
    with pytest.raises(OutputDirectorySafetyError):
        build_project(ProjectConfig.from_yaml(yp), offline=True)
    assert (proj / "project.yaml").exists()
    assert (proj / "synthetic_lock.json").exists()

    # 2. Existing non-empty unowned directory refused
    proj2 = tmp_path / "unowned"
    yp2 = _copy_quickstart(proj2)
    unowned = proj2 / "output"
    unowned.mkdir()
    (unowned / "user_notes.txt").write_text("keep me", encoding="utf-8")
    with pytest.raises(OutputDirectorySafetyError):
        build_project(ProjectConfig.from_yaml(yp2), offline=True)
    assert (unowned / "user_notes.txt").read_text(encoding="utf-8") == "keep me"


def test_p0_02_atomic_commit_failure_preserves_previous_output_with_rollback(tmp_path: pathlib.Path) -> None:
    proj = tmp_path / "atomic"
    yp = _copy_quickstart(proj)
    res1 = build_project(ProjectConfig.from_yaml(yp), offline=True)
    orig_manifest = (res1.output_dir / "manifest.json").read_bytes()
    assert (res1.output_dir / OUTPUT_DIR_MARKER).is_file()

    # Case A: First rename (out -> backup) fails
    with patch.object(pipeline_mod, "_rename_with_retry", return_value=False):
        with pytest.raises(OSError):
            build_project(ProjectConfig.from_yaml(yp), offline=True)
    assert (res1.output_dir / "manifest.json").read_bytes() == orig_manifest

    # Case B: out -> backup succeeds, stage -> out fails, backup -> out rollback succeeds
    real_rename = pipeline_mod._rename_with_retry
    calls = {"n": 0}

    def _flaky_rename(src: pathlib.Path, dst: pathlib.Path, retries: int = 12) -> bool:
        calls["n"] += 1
        if calls["n"] == 2:
            return False
        return real_rename(src, dst, retries=retries)

    with patch.object(pipeline_mod, "_rename_with_retry", side_effect=_flaky_rename):
        with pytest.raises(OSError, match="restored"):
            build_project(ProjectConfig.from_yaml(yp), offline=True)
    assert (res1.output_dir / "manifest.json").read_bytes() == orig_manifest


def test_p1_01_missing_manifest_sections_fail_and_report_honest_coverage(tmp_path: pathlib.Path) -> None:
    yp = _copy_quickstart(tmp_path / "strip")
    res = build_project(ProjectConfig.from_yaml(yp), offline=True)
    mp = res.output_dir / "manifest.json"
    m = json.loads(mp.read_text(encoding="utf-8"))
    for k in ("source_integrity", "buildings", "assembly", "embedding", "terrain", "domain"):
        m.pop(k, None)
    mp.write_text(json.dumps(m, indent=2), encoding="utf-8")

    rep = verify_artifact_directory(res.output_dir, level=VerificationLevel.FULL)
    assert rep.overall_acceptance == VerificationStatus.FAIL
    src_chk = next(c for c in rep.checks if c.check == "source_relation_integrity")
    assert src_chk.status == VerificationStatus.FAIL
    assert src_chk.coverage.tested == 0
    sem_chk = next(c for c in rep.checks if c.check == "manifest_semantic_counts")
    assert sem_chk.status == VerificationStatus.FAIL
    assert sem_chk.coverage.tested == 0


def test_p1_02_nan_embedding_threshold_cannot_bypass_grounding(tmp_path: pathlib.Path) -> None:
    x = np.linspace(0.0, 100.0, 11)
    y = np.linspace(0.0, 100.0, 11)
    z = np.zeros((11, 11))
    # Embedded only 0.01 m below z=0
    tris, roles = make_prism_mesh(40, 40, 60, 60, -0.01, 20.0)
    d = write_canonical_artifact_dir(
        tmp_path / "shallow",
        groups=[{
            "group_id": "g1", "tris": tris, "roles": roles,
            "expected_volume_m3": 400.0 * 20.01, "z_bot_m": -0.01,
            "footprint_poly": box(40, 40, 60, 60),
            "planar_evidence": [{"area_m2": 400.0, "intervals": [[-0.01, 20.0]]}],
        }],
        terrain_x=x, terrain_y=y, terrain_z=z,
        manifest_overrides={"embedding": {"requested_depth_m": 4.0, "min_acceptable_depth_m": "NaN"}},
    )
    rep_full = verify_artifact_directory(d, level=VerificationLevel.FULL)
    assert rep_full.overall_acceptance == VerificationStatus.FAIL
    rep_sz = verify_artifact_directory(d, level=VerificationLevel.PROFILE, profile="shenzhen-v31")
    assert rep_sz.overall_acceptance == VerificationStatus.FAIL


def test_p1_03_redundant_osm_multipolygon_outer_tag_preserves_courtyard(tmp_path: pathlib.Path) -> None:
    p_ref = tmp_path / "ref"
    yp_ref = _copy_quickstart(p_ref)
    r_ref = build_project(ProjectConfig.from_yaml(yp_ref), offline=True)
    vol_ref = sum(pq.read_table(r_ref.output_dir / "buildings_catalog.parquet")["signed_volume_m3"].to_pylist())

    p_dup = tmp_path / "dup_outer"
    yp_dup = _copy_quickstart(p_dup)
    osm_p = p_dup / "synthetic_osm.json"
    data = json.loads(osm_p.read_text(encoding="utf-8"))
    for el in data["elements"]:
        if el.get("type") == "way" and el.get("id") == 201:
            el["tags"] = {"building": "residential", "height": "75 ft"}
    osm_p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    _pin_in_lock(p_dup, "osm", "synthetic_osm.json")

    r_dup = build_project(ProjectConfig.from_yaml(yp_dup), offline=True)
    vol_dup = sum(pq.read_table(r_dup.output_dir / "buildings_catalog.parquet")["signed_volume_m3"].to_pylist())
    assert vol_dup == pytest.approx(vol_ref, rel=1e-4)
    assert r_dup.audits["fusion"]["ingest_stats"]["osm"]["mp_outer_ways_superseded"] == 1


def test_p1_04_symmetric_difference_not_bypassed_when_net_area_cancels() -> None:
    poly = Polygon([(0, 0), (20, 0), (20, 1), (15, 1.2), (10, 1), (5, 0.8), (0, 1)])
    rp = GeometryRepairPolicy.urban_explicit()
    prep = prepare_clean_polygon(
        poly,
        min_area=rp.min_member_area_m2,
        min_edge=rp.min_edge_len_m,
        min_hole_area=rp.min_hole_area_m2,
        max_simplify_area_drift_frac=rp.max_simplify_area_drift_frac,
    )
    assert prep is not None
    ext, holes, _net, _nd, _mod = prep
    clean = Polygon(ext, holes)
    sym_frac = clean.symmetric_difference(poly).area / poly.area
    assert sym_frac <= 0.015  # Previously 0.10 (10%) due to area_diff <= 0.15 bypass


def test_p1_05_thin_elevated_skybridge_not_silently_grounded(tmp_path: pathlib.Path) -> None:
    p_ref = tmp_path / "ref"
    r_ref = build_project(ProjectConfig.from_yaml(_copy_quickstart(p_ref)), offline=True)
    vol_ref = sum(pq.read_table(r_ref.output_dir / "buildings_catalog.parquet")["signed_volume_m3"].to_pylist())

    # 1.0 m thick skybridge (min_height=15, height=16) stays elevated (smaller volume than 6 m thick)
    p_thin = tmp_path / "thin_1m"
    yp_thin = _copy_quickstart(p_thin)
    osm_p = p_thin / "synthetic_osm.json"
    d = json.loads(osm_p.read_text(encoding="utf-8"))
    for el in d["elements"]:
        if el.get("type") == "way" and el.get("id") == 301:
            el["tags"]["min_height"] = "15"
    osm_p.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
    _pin_in_lock(p_thin, "osm", "synthetic_osm.json")
    r_thin = build_project(ProjectConfig.from_yaml(yp_thin), offline=True)
    vol_thin = sum(pq.read_table(r_thin.output_dir / "buildings_catalog.parquet")["signed_volume_m3"].to_pylist())
    assert vol_thin < vol_ref
    roles = np.frombuffer((r_thin.output_dir / "buildings.roles.uint8").read_bytes(), dtype=np.uint8)
    assert int(np.sum(roles == ROLE_SOFFIT)) > 0
    # Verify exact 1.0 m thickness on skybridge (z_soffit=15.0, z_top=16.0) without silent thickening
    from geo2cfd.verify.stl import read_binary_stl
    stl_thin = read_binary_stl(r_thin.output_dir / "buildings.stl")
    try:
        soffit_z = stl_thin.records["vertices"][roles == ROLE_SOFFIT, :, 2]
        assert np.allclose(soffit_z, 15.0, atol=1e-3)
    finally:
        stl_thin.close()

    # 0.2 m ultra-thin skybridge (< 0.5 m) is quarantined in urban_explicit instead of grounded into a 16 m wall
    p_ultra = tmp_path / "thin_02m"
    yp_ultra = _copy_quickstart(p_ultra)
    osm_u = p_ultra / "synthetic_osm.json"
    du = json.loads(osm_u.read_text(encoding="utf-8"))
    for el in du["elements"]:
        if el.get("type") == "way" and el.get("id") == 301:
            el["tags"]["min_height"] = "15.8"
    osm_u.write_text(json.dumps(du, indent=2) + "\n", encoding="utf-8")
    _pin_in_lock(p_ultra, "osm", "synthetic_osm.json")
    r_ultra = build_project(ProjectConfig.from_yaml(yp_ultra), offline=True)
    qa = json.loads((r_ultra.output_dir / "quarantine_audit.json").read_text(encoding="utf-8"))
    assert [g["src_ids"] for g in qa["quarantined_groups"]] == [["osm_part:way/301"]]
    ids = pq.read_table(r_ultra.output_dir / "building_members.parquet")["src_id"].to_pylist()
    assert {sid.split(":")[-1] for sid in ids} == {"way/101", "way/102", "relation/2000"}


def test_p1_06_strictly_nested_closed_shell_rejected(tmp_path: pathlib.Path) -> None:
    x = np.linspace(0.0, 50.0, 6)
    y = np.linspace(0.0, 50.0, 6)
    z = np.zeros((6, 6))
    ta, ra = make_prism_mesh(5, 5, 25, 25, -4.0, 20.0)
    tb, rb = make_prism_mesh(10, 10, 20, 20, -3.0, 10.0)
    d = write_canonical_artifact_dir(
        tmp_path / "nested",
        groups=[
            {
                "group_id": "A", "tris": ta, "roles": ra,
                "expected_volume_m3": 400.0 * 24.0, "z_bot_m": -4.0,
                "footprint_poly": box(5, 5, 25, 25),
                "planar_evidence": [{"area_m2": 400.0, "intervals": [[-4.0, 20.0]]}],
            },
            {
                "group_id": "B", "tris": tb, "roles": rb,
                "expected_volume_m3": 100.0 * 13.0, "z_bot_m": -3.0,
                "footprint_poly": box(10, 10, 20, 20),
                "planar_evidence": [{"area_m2": 100.0, "intervals": [[-3.0, 10.0]]}],
            },
        ],
        terrain_x=x, terrain_y=y, terrain_z=z,
    )
    rep = verify_artifact_directory(d, level=VerificationLevel.FULL)
    assert rep.overall_acceptance == VerificationStatus.FAIL
    si = next(c for c in rep.checks if c.check == "buildings_self_intersection")
    assert si.status == VerificationStatus.FAIL
    assert si.metrics["nested_shell_pairs"] == 1


def test_p1_07_missing_building_relation_outline_reported_and_fails(tmp_path: pathlib.Path) -> None:
    proj = tmp_path / "no_outline"
    yp = _copy_quickstart(proj)
    osm_p = proj / "synthetic_osm.json"
    d = json.loads(osm_p.read_text(encoding="utf-8"))
    d["elements"] = [e for e in d["elements"] if not (e.get("type") == "way" and e.get("id") == 100)]
    osm_p.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
    _pin_in_lock(proj, "osm", "synthetic_osm.json")

    res = build_project(ProjectConfig.from_yaml(yp), offline=True)
    assert res.manifest["source_integrity"]["incomplete_relations_in_domain"] == 1
    assert res.manifest["source_integrity"]["incomplete_relations"][0]["decision"] == "missing_outline_parts_kept"
    rep = verify_artifact_directory(res.output_dir, level=VerificationLevel.FULL)
    assert rep.overall_acceptance == VerificationStatus.FAIL


def test_sec6_1_water_lockfile_and_terrain_content_hash(tmp_path: pathlib.Path) -> None:
    proj = tmp_path / "water_lock"
    yp = _copy_quickstart(proj)
    (proj / "w.geojson").write_text(json.dumps({"type": "FeatureCollection", "crs": "local", "features": []}), encoding="utf-8")
    yp.write_text(
        yp.read_text(encoding="utf-8").replace("  nodata_policy: error\n", "  nodata_policy: error\n  water_polygons_geojson: w.geojson\n"),
        encoding="utf-8",
    )
    # Unpinned water file fails under active lockfile
    with pytest.raises(LockfileVerificationError, match="water_polygons"):
        build_project(ProjectConfig.from_yaml(yp), offline=True)

    _pin_in_lock(proj, "water_polygons", "w.geojson")
    r_dry = build_project(ProjectConfig.from_yaml(yp), offline=True)

    # Change water to 100% ocean and re-pin -> terrain content_sha256 MUST change
    (proj / "w.geojson").write_text(
        json.dumps({
            "type": "FeatureCollection", "crs": "local",
            "features": [{"type": "Feature", "properties": {"water_kind": "ocean"},
                          "geometry": {"type": "Polygon", "coordinates": [[[-500, -500], [500, -500], [500, 500], [-500, 500], [-500, -500]]]}}],
        }),
        encoding="utf-8",
    )
    _pin_in_lock(proj, "water_polygons", "w.geojson")
    r_wet = build_project(ProjectConfig.from_yaml(yp), offline=True)
    assert r_dry.manifest["terrain"]["content_sha256"] != r_wet.manifest["terrain"]["content_sha256"]
    assert "water_polygons" in r_wet.audits["fusion"]["verified_input_sha256"]


def test_sec6_2_overture_release_exact_segment_match() -> None:
    root_cat = {
        "latest": "2026-01-21.10",
        "links": [{"rel": "child", "title": "2026-01-21.10", "href": "2026-01-21.10/catalog.json"}],
    }
    resp = MagicMock()
    resp.json.return_value = root_cat
    with pytest.raises(RuntimeError, match="not found"):
        discover_overture_stac_assets("building", (0, 0, 1, 1), release="2026-01-21.1", http_get=lambda *a, **k: resp)


def test_sec7_2_3_4_tall_support_tile_schema_and_zero_retained(tmp_path: pathlib.Path) -> None:
    # 1,000 m flagged building must NOT be marked tall_height_supported -> budget=0 is feasible and passes verify!
    proj = tmp_path / "tall_flag"
    yp = _copy_quickstart(proj)
    osm_p = proj / "synthetic_osm.json"
    d = json.loads(osm_p.read_text(encoding="utf-8"))
    for el in d["elements"]:
        if el.get("type") == "way" and el.get("id") == 102:
            el["tags"]["height"] = "1000"
    osm_p.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
    _pin_in_lock(proj, "osm", "synthetic_osm.json")
    yp.write_text(
        yp.read_text(encoding="utf-8")
        + "\nregional_experimental:\n  enabled: true\n  hard_triangle_budget: 0\n  perimeter_clearance_m: 0.0\n  tile_size_m: 200.0\n",
        encoding="utf-8",
    )
    res = build_project(ProjectConfig.from_yaml(yp), offline=True)
    cat = pq.read_table(res.output_dir / "buildings_catalog.parquet").to_pylist()
    assert cat[0]["tall_height_supported"] is False
    assert res.manifest["regional_experimental"]["retained_groups"] == 0
    assert res.manifest["regional_experimental"]["retained_triangles"] == 0
    rep_ok = verify_artifact_directory(res.output_dir, level=VerificationLevel.FULL)
    assert rep_ok.overall_acceptance == VerificationStatus.PASS, [c.findings for c in rep_ok.checks if c.findings]

    # Replace z0_residual_tiles.parquet with dummy 1-col table & update BOTH manifests -> MUST FAIL
    reg_dir = res.output_dir / "regional_experimental"
    tp = reg_dir / "z0_residual_tiles.parquet"
    pq.write_table(pa.table({"other": [42]}), tp)
    rmp = reg_dir / "regional_manifest.json"
    rm = json.loads(rmp.read_text(encoding="utf-8"))
    rm["artifacts_sha256"]["z0_residual_tiles.parquet"] = _sha256(tp)
    rmp.write_text(json.dumps(rm, indent=2) + "\n", encoding="utf-8")
    _rehash_manifest(res.output_dir, ["regional_experimental/z0_residual_tiles.parquet", "regional_experimental/regional_manifest.json"])
    rep_bad = verify_artifact_directory(res.output_dir, level=VerificationLevel.FULL)
    assert rep_bad.overall_acceptance == VerificationStatus.FAIL


def test_sec9_2_3_4_config_enums_audit_json_fk_and_dsm_attribution(tmp_path: pathlib.Path) -> None:
    # 9.2 Invalid enum & negative tile_size_m
    bad_y = tmp_path / "bad.yaml"
    bad_y.write_text("name: b\nheights:\n  unresolved_policy: bogus\n", encoding="utf-8")
    with pytest.raises(ConfigValidationError, match="unresolved_policy"):
        ProjectConfig.from_yaml(bad_y)
    bad_y.write_text("name: b\nregional_experimental:\n  tile_size_m: -10\n", encoding="utf-8")
    with pytest.raises(ConfigValidationError, match="tile_size_m"):
        ProjectConfig.from_yaml(bad_y)

    # 9.3 Orphan group_id in geometry_changes.parquet + corrupt quarantine_audit.json
    proj = tmp_path / "fk"
    res = build_project(ProjectConfig.from_yaml(_copy_quickstart(proj)), offline=True)
    cp = res.output_dir / CANONICAL_FILES["geometry_changes"]
    ct = pq.read_table(cp).to_pydict()
    if ct["group_id"]:
        ct["group_id"][0] = "NONEXISTENT_GROUP_999"
        pq.write_table(pa.Table.from_pydict(ct, schema=pq.read_schema(cp)), cp)
    else:
        row = {f.name: [None] for f in pq.read_schema(cp)}
        row.update({"group_id": ["NONEXISTENT_GROUP_999"], "operation": ["x"], "reason": ["x"], "threshold": ["x"],
                    "affected_source_ids": [[]], "area_before_m2": [1.0], "area_after_m2": [1.0],
                    "volume_before_m3": [1.0], "volume_after_m3": [1.0], "holes_before": [0], "holes_after": [0],
                    "elevation_delta_m": [0.0], "changes_physical_connectivity": [False],
                    "original_wkb": [b""], "resulting_wkb": [b""]})
        pq.write_table(pa.Table.from_pydict(row, schema=pq.read_schema(cp)), cp)
    mp = res.output_dir / "manifest.json"
    m = json.loads(mp.read_text(encoding="utf-8"))
    m["buildings"]["geometry_changes_count"] = len(pq.read_table(cp))
    m["artifacts_sha256"][CANONICAL_FILES["geometry_changes"]] = _sha256(cp)
    mp.write_text(json.dumps(m, indent=2), encoding="utf-8")
    rep_fk = verify_artifact_directory(res.output_dir, level=VerificationLevel.FULL)
    assert rep_fk.overall_acceptance == VerificationStatus.FAIL

    qp = res.output_dir / "quarantine_audit.json"
    qp.write_text("not valid json!!!", encoding="utf-8")
    _rehash_manifest(res.output_dir, ["quarantine_audit.json"])
    rep_q = verify_artifact_directory(res.output_dir, level=VerificationLevel.FULL)
    assert next(c for c in rep_q.checks if c.check == "pipeline_audit_json_validity").status == VerificationStatus.FAIL

    # 9.4 Non-Copernicus DSM must NOT emit Copernicus attribution
    pdsm = tmp_path / "custom_dsm"
    yd = _copy_quickstart(pdsm)
    tif = pdsm / "drone_dsm.tif"
    with rasterio.open(
        tif, "w", driver="GTiff", height=20, width=20, count=1, dtype="float32",
        crs="EPSG:4326", transform=from_origin(-0.001, 0.005, 0.0005, 0.0005),
    ) as dst:
        dst.write(np.zeros((20, 20), dtype=np.float32), 1)
    _pin_in_lock(pdsm, "terrain", "drone_dsm.tif")
    yd.write_text(
        yd.read_text(encoding="utf-8").replace(
            "  mode: flat\n",
            "  mode: dsm\n  path: drone_dsm.tif\n  experimental_dsm_override: true\n",
        ),
        encoding="utf-8",
    )
    rd = build_project(ProjectConfig.from_yaml(yd), offline=True)
    attr = json.loads((rd.output_dir / "attribution_report.json").read_text(encoding="utf-8"))
    assert all("copernicus" not in json.dumps(item).lower() for item in attr)
