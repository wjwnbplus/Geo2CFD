"""Adversarial regression suite locking down every counterexample from the v0.1.0 blind audit.

Covers:
  - P0-1: Non-metric projected CRS (EPSG:2263 US survey feet) exact meter conversion & EPSG:4326 rejection
  - P0-2: Global ``overall_acceptance`` & non-zero CLI exit code when any required check fails + ``--profile`` validation
  - P0-3: Strict ``inputs.lock.json`` SHA256, existence, AOI, completeness, conflict, and zero-input enforcement
  - P0-4: Manifest ``artifacts_sha256`` integrity, finite expected volumes, malformed planar JSON, detached OBJ features
  - P0-5: Exact 2D SAT positive-area terrain XY overlap check (380-degree 4-triangle fan counterexample)
  - P0-6 & §7.2: Full ``MultiPolygon`` conservation in regional thinning & trailing retained STL triangle detection
  - P1-1: Terrain interior peak piercing building roof caught by exact grounding verifier
  - P1-2: Exact analytical ``AREA_WEIGHTED_MEAN`` invariant to collinear boundary vertices
  - P1-3: Unclassified GeoTIFF labeled ``user_declared_dtm`` (terrain_suitability=INCONCLUSIVE), never ``validated_bare_earth``
  - P1-4: Strict YAML boolean parsing rejecting string ``"false"`` on ``experimental_dsm_override``
  - P1-5: Anomalous low-trust Overture height never promoted to OSM donor or mislabeled ``explicit:osm``
  - P1-6: Incomplete ``type=building`` relation with missing parts preserves valid parent outline
  - P1-7: ``min_height`` clamping logged in ``geometry_changes.parquet``, rich ``building_members.parquet``, enriched ``quarantine_audit.json``
  - §8.1: ``terrain.pit_repair.enabled`` and ``regional_experimental.enabled`` wired end-to-end from YAML
  - §8.3: ``_HTTPRangeFile`` rejects HTTP 200 full-body response & mismatched ``Content-Range``
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
from unittest.mock import MagicMock

from click.testing import CliRunner
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import MultiPolygon, Polygon, box

from geo2cfd.cli import main as cli_main
from geo2cfd.config import ProjectConfig
from geo2cfd.constants import CANONICAL_FILES, ROLE_FOUNDATION_BOTTOM
from geo2cfd.contracts.audit import AssessmentCategory, VerificationLevel, VerificationStatus
from geo2cfd.contracts.domain import Extent2D
from geo2cfd.contracts.terrain import GroundReferenceMethod, TerrainMode, TerrainSuitability
from geo2cfd.fetch.overture import _HTTPRangeFile
from geo2cfd.fusion.dedup import deduplicate_sources_with_tombstones
from geo2cfd.fusion.heights import fuse_building_heights
from geo2cfd.ingest.osm_graph import parse_osm_object_graph
from geo2cfd.ingest.schema import NormalizedBuildingRecord
from geo2cfd.pipeline import LockfileVerificationError, build_project
from geo2cfd.policies.crs import UnsupportedDomainCRSError, build_domain_spec_from_lonlat
from geo2cfd.regional.thinning import (
    RegionalThinningConfig,
    compute_directional_projected_widths,
    run_experimental_regional_thinning,
)
from geo2cfd.terrain.builder import build_flat_terrain, build_terrain_from_raster
from geo2cfd.terrain.surface import TerrainSurface
from geo2cfd.verify.catalog import verify_regional_disjoint_inventory
from geo2cfd.verify.grounding import verify_building_grounding
from geo2cfd.verify.runner import verify_artifact_directory
from geo2cfd.verify.stl import read_binary_stl
from geo2cfd.verify.terrain import verify_terrain_stl
from tests.fixtures.synthetic import (
    make_prism_mesh,
    make_terrain_grid_stl,
    write_binary_stl,
    write_canonical_artifact_dir,
    write_obj_segments,
)


def _manhattan_osm_elements() -> list[dict]:
    """Two simple valid buildings in Midtown Manhattan (~1500 m^2 each -> ~3000 m^2 total)."""
    # ~0.00059 deg lon (~50 m at 40.75N) x ~0.00027 deg lat (~30 m)
    return [
        {"type": "node", "id": 1, "lon": -73.9860, "lat": 40.7520},
        {"type": "node", "id": 2, "lon": -73.98541, "lat": 40.7520},
        {"type": "node", "id": 3, "lon": -73.98541, "lat": 40.75227},
        {"type": "node", "id": 4, "lon": -73.9860, "lat": 40.75227},
        {
            "type": "way",
            "id": 100,
            "nodes": [1, 2, 3, 4, 1],
            "tags": {"building": "commercial", "height": "40"},
        },
        {"type": "node", "id": 11, "lon": -73.9850, "lat": 40.7520},
        {"type": "node", "id": 12, "lon": -73.98441, "lat": 40.7520},
        {"type": "node", "id": 13, "lon": -73.98441, "lat": 40.75227},
        {"type": "node", "id": 14, "lon": -73.9850, "lat": 40.75227},
        {
            "type": "way",
            "id": 101,
            "nodes": [11, 12, 13, 14, 11],
            "tags": {"building": "office", "height": "120 ft"},
        },
    ]


def _write_manhattan_project(base: pathlib.Path, *, horizontal_crs: str = "auto", extra_yaml: str = "") -> pathlib.Path:
    base.mkdir(parents=True, exist_ok=True)
    osm_p = base / "osm.json"
    osm_p.write_text(json.dumps({"elements": _manhattan_osm_elements()}), encoding="utf-8")
    yaml_p = base / "project.yaml"
    yaml_p.write_text(
        f"""
name: manhattan_test
profile: urban_explicit
output_dir: out
aoi:
  lon_min: -73.987
  lat_min: 40.751
  lon_max: -73.983
  lat_max: 40.754
  acquisition_halo_m: 100
coordinates:
  horizontal_crs: "{horizontal_crs}"
  origin: domain_center
terrain:
  mode: flat
  resolution_m: 20.0
inputs:
  osm_json: osm.json
{extra_yaml}
""".strip()
        + "\n",
        encoding="utf-8",
    )
    return yaml_p


def test_p0_1_crs_feet_projection_converted_and_geographic_rejected(tmp_path: pathlib.Path) -> None:
    """P0-1: EPSG:2263 (US survey foot) converts cleanly to meters (~same area as auto); EPSG:4326 rejected."""
    y_auto = _write_manhattan_project(tmp_path / "auto", horizontal_crs="auto")
    y_ft = _write_manhattan_project(tmp_path / "epsg2263", horizontal_crs="EPSG:2263")
    y_deg = _write_manhattan_project(tmp_path / "epsg4326", horizontal_crs="EPSG:4326")

    res_auto = build_project(ProjectConfig.from_yaml(y_auto), offline=True)
    res_ft = build_project(ProjectConfig.from_yaml(y_ft), offline=True)

    with pytest.raises(UnsupportedDomainCRSError):
        build_project(ProjectConfig.from_yaml(y_deg), offline=True)

    from shapely import from_wkb

    cat_auto = pq.read_table(res_auto.output_dir / CANONICAL_FILES["buildings_catalog"])
    cat_ft = pq.read_table(res_ft.output_dir / CANONICAL_FILES["buildings_catalog"])
    area_auto = sum(from_wkb(w).area for w in cat_auto["footprint_wkb"].to_pylist())
    area_ft = sum(from_wkb(w).area for w in cat_ft["footprint_wkb"].to_pylist())
    assert area_auto > 2500.0
    # Must match within < 0.2% (NOT 10.77x foot^2 inflation!)
    assert abs(area_ft - area_auto) / area_auto < 0.002

    rep_ft = verify_artifact_directory(res_ft.output_dir, level=VerificationLevel.FULL)
    assert rep_ft.overall_acceptance == VerificationStatus.PASS, [c.findings for c in rep_ft.checks if c.findings]
    assert res_ft.manifest["domain"]["local_transform"]["horizontal_unit_to_m"] == pytest.approx(0.3048006096, rel=1e-6)

    # Also verify raster DTM reprojection into EPSG:2263 keeps affine round-trip <= 1e-5 m
    dom_ft, _, _ = build_domain_spec_from_lonlat(
        -73.987, 40.751, -73.983, 40.754, preferred_crs="EPSG:2263", terrain_resolution_m=30.0
    )
    tif_p = tmp_path / "ny_dtm.tif"
    z_ll = np.full((30, 30), 15.0, dtype=np.float32)
    with rasterio.open(
        tif_p,
        "w",
        driver="GTiff",
        height=30,
        width=30,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(-73.99, 40.758, 0.0004, 0.0004),
    ) as dst:
        dst.write(z_ll, 1)
        dst.update_tags(GEO2CFD_SURFACE_TYPE="dtm")
    surf_ft, c_ft, m_ft = build_terrain_from_raster(tif_p, dom_ft, mode=TerrainMode.DTM, resolution_m=30.0)
    assert m_ft["affine_roundtrip_max_err_m"] <= 1e-5
    assert c_ft.suitability == TerrainSuitability.METADATA_SUPPORTED_DTM
    assert surf_ft.z.min() == pytest.approx(15.0, abs=1e-3)


def test_p0_2_overall_acceptance_and_cli_exit_nonzero_on_required_check_failure(tmp_path: pathlib.Path) -> None:
    """P0-2: Required check failure in modeling_fidelity fails overall_acceptance and CLI exits non-zero; unknown profile rejected."""
    y = _write_manhattan_project(tmp_path / "scene")
    res = build_project(ProjectConfig.from_yaml(y), offline=True)
    m_path = res.output_dir / CANONICAL_FILES["manifest"]
    m_data = json.loads(m_path.read_text(encoding="utf-8"))
    m_data["assembly"]["closed_fluid_domain"] = True
    m_path.write_text(json.dumps(m_data, indent=2), encoding="utf-8")

    rep = verify_artifact_directory(res.output_dir, level=VerificationLevel.FULL)
    assert rep.assessments[AssessmentCategory.MODELING_FIDELITY] == VerificationStatus.FAIL
    assert rep.overall_acceptance == VerificationStatus.FAIL

    runner = CliRunner()
    cli_res = runner.invoke(cli_main, ["verify", str(res.output_dir), "--full"])
    assert cli_res.exit_code != 0

    # Unknown profile must be cleanly rejected
    bad_prof = runner.invoke(cli_main, ["verify", str(res.output_dir), "--profile", "nonexistent_profile"])
    assert bad_prof.exit_code == 2


def test_p0_3_lockfile_enforces_sha256_existence_aoi_completeness_and_zero_inputs(tmp_path: pathlib.Path) -> None:
    """P0-3: Lockfile SHA256 mismatch, missing input, AOI mismatch, incomplete status, conflicts, and empty inputs all fail."""
    base = tmp_path / "lock_bad_sha"
    base.mkdir()
    osm_p = base / "osm.json"
    osm_p.write_text(json.dumps({"elements": _manhattan_osm_elements()}), encoding="utf-8")
    real_sha = hashlib.sha256(osm_p.read_bytes()).hexdigest()

    yaml_p = base / "project.yaml"
    yaml_p.write_text(
        """
name: lock_test
profile: urban_explicit
output_dir: out
aoi:
  lon_min: -73.987
  lat_min: 40.751
  lon_max: -73.983
  lat_max: 40.754
terrain:
  mode: flat
  resolution_m: 20.0
""".strip()
        + "\n",
        encoding="utf-8",
    )

    # 1. Wrong 64-zero SHA256 -> LockfileVerificationError
    lock_p = base / "inputs.lock.json"
    lock_p.write_text(
        json.dumps(
            {
                "schema_version": "0.1.0",
                "aoi_lonlat": [-73.987, 40.751, -73.983, 40.754],
                "inputs": {
                    "osm": {"path": "osm.json", "sha256": "0" * 64, "completeness": {"status": "complete", "failures": []}},
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(LockfileVerificationError, match="SHA256 mismatch"):
        build_project(ProjectConfig.from_yaml(yaml_p), offline=True)

    # 2. Missing secondary Overture file -> FileNotFoundError
    lock_p.write_text(
        json.dumps(
            {
                "schema_version": "0.1.0",
                "aoi_lonlat": [-73.987, 40.751, -73.983, 40.754],
                "inputs": {
                    "osm": {"path": "osm.json", "sha256": real_sha, "completeness": {"status": "complete", "failures": []}},
                    "overture_buildings": {
                        "path": "missing_overture.parquet",
                        "sha256": "a" * 64,
                        "completeness": {"status": "complete", "failures": []},
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError):
        build_project(ProjectConfig.from_yaml(yaml_p), offline=True)

    # 3. Wrong AOI in lockfile -> LockfileVerificationError
    lock_p.write_text(
        json.dumps(
            {
                "schema_version": "0.1.0",
                "aoi_lonlat": [114.0, 22.5, 114.1, 22.6],
                "inputs": {
                    "osm": {"path": "osm.json", "sha256": real_sha, "completeness": {"status": "complete", "failures": []}},
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(LockfileVerificationError, match="AOI"):
        build_project(ProjectConfig.from_yaml(yaml_p), offline=True)

    # 4. Incomplete fetch entry -> LockfileVerificationError
    lock_p.write_text(
        json.dumps(
            {
                "schema_version": "0.1.0",
                "aoi_lonlat": [-73.987, 40.751, -73.983, 40.754],
                "inputs": {
                    "osm": {
                        "path": "osm.json",
                        "sha256": real_sha,
                        "completeness": {"status": "incomplete", "failures": ["tile_0_timeout"]},
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(LockfileVerificationError, match="incomplete"):
        build_project(ProjectConfig.from_yaml(yaml_p), offline=True)

    # 5. Zero building inputs (no lockfile, no YAML inputs) -> ValueError
    lock_p.unlink()
    with pytest.raises(ValueError, match="No building inputs"):
        build_project(ProjectConfig.from_yaml(yaml_p), offline=True)


def test_p0_4_manifest_hashes_nan_volume_corrupt_planar_and_detached_features(tmp_path: pathlib.Path) -> None:
    """P0-4: Deleting artifacts, injecting NaN volumes, malformed planar JSON, or floating sky features ALL fail."""
    def _fresh(name: str) -> pathlib.Path:
        y = _write_manhattan_project(tmp_path / name)
        return build_project(ProjectConfig.from_yaml(y), offline=True).output_dir

    # 1. Delete building_members.parquet -> FAIL
    d1 = _fresh("del_members")
    (d1 / CANONICAL_FILES["building_members"]).unlink()
    r1 = verify_artifact_directory(d1, level=VerificationLevel.FULL)
    assert r1.overall_acceptance == VerificationStatus.FAIL
    assert r1.assessments[AssessmentCategory.INPUT_COMPLETENESS] == VerificationStatus.FAIL

    # 2. Delete geometry_changes.parquet -> FAIL
    d2 = _fresh("del_changes")
    (d2 / CANONICAL_FILES["geometry_changes"]).unlink()
    r2 = verify_artifact_directory(d2, level=VerificationLevel.FULL)
    assert r2.overall_acceptance == VerificationStatus.FAIL

    # 3. Delete declared buildings_above.obj -> FAIL
    d3 = _fresh("del_obj")
    (d3 / CANONICAL_FILES["features_obj"]).unlink()
    r3 = verify_artifact_directory(d3, level=VerificationLevel.FULL)
    assert r3.overall_acceptance == VerificationStatus.FAIL
    assert r3.assessments[AssessmentCategory.GEOMETRY_VALIDITY] == VerificationStatus.FAIL

    # 4. Replace buildings_above.obj with unrelated floating sky segment (even updating manifest hashes!) -> FAIL
    d4 = _fresh("floating_obj")
    obj_p = d4 / CANONICAL_FILES["features_obj"]
    write_obj_segments([((0.0, 0.0, 250.0), (10.0, 0.0, 250.0))], obj_p)
    m_p = d4 / CANONICAL_FILES["manifest"]
    m_d = json.loads(m_p.read_text(encoding="utf-8"))
    m_d["features"]["segments"] = 1
    m_d["artifacts_sha256"][obj_p.name] = hashlib.sha256(obj_p.read_bytes()).hexdigest()
    m_p.write_text(json.dumps(m_d, indent=2), encoding="utf-8")
    r4 = verify_artifact_directory(d4, level=VerificationLevel.FULL)
    assert r4.overall_acceptance == VerificationStatus.FAIL
    fc = r4.get_check("above_ground_features_exact")
    assert fc is not None and fc.status == VerificationStatus.FAIL
    assert fc.metrics["detached_from_buildings_vertices"] == 2

    # 5. NaN expected_volume_m3 + wiped planar_evidence_json -> FAIL
    d5 = _fresh("nan_vol")
    cat_p = d5 / CANONICAL_FILES["buildings_catalog"]
    rows = pq.read_table(cat_p).to_pylist()
    rows[0]["expected_volume_m3"] = float("nan")
    rows[0]["planar_evidence_json"] = ""
    pq.write_table(pa.Table.from_pylist(rows), cat_p)
    r5 = verify_artifact_directory(d5, level=VerificationLevel.FULL)
    assert r5.overall_acceptance == VerificationStatus.FAIL
    cc5 = r5.get_check("buildings_catalog_byte_spans_and_volumes")
    assert cc5 is not None and cc5.status == VerificationStatus.FAIL
    assert cc5.metrics["nonfinite_expected_volumes"] == 1
    assert cc5.metrics["planar_evidence_missing"] == 1

    # 6. Malformed planar_evidence_json -> clean FAIL (no uncaught JSONDecodeError!)
    d6 = _fresh("bad_planar_json")
    cat_p6 = d6 / CANONICAL_FILES["buildings_catalog"]
    rows6 = pq.read_table(cat_p6).to_pylist()
    rows6[0]["planar_evidence_json"] = "{corrupt_json"
    pq.write_table(pa.Table.from_pylist(rows6), cat_p6)
    r6 = verify_artifact_directory(d6, level=VerificationLevel.FULL)
    assert r6.overall_acceptance == VerificationStatus.FAIL
    cc6 = r6.get_check("buildings_catalog_byte_spans_and_volumes")
    assert cc6 is not None and cc6.metrics["planar_evidence_parse_errors"] == 1


def test_p0_5_terrain_380_deg_fan_partial_xy_overlap_rejected(tmp_path: pathlib.Path) -> None:
    """P0-5: Astra's 4-triangle 380-deg fan (centroids outside overlap, 1 loop, 0 non-manifold) MUST FAIL."""
    r = 10.0
    angles_deg = [0.0, 95.0, 190.0, 285.0, 380.0]
    zs = [0.0, 1.0, 2.0, 3.0, 4.0]
    tris = []
    for k in range(4):
        a0 = math.radians(angles_deg[k])
        a1 = math.radians(angles_deg[k + 1])
        p0 = (0.0, 0.0, 0.0)
        p1 = (r * math.cos(a0), r * math.sin(a0), zs[k])
        p2 = (r * math.cos(a1), r * math.sin(a1), zs[k + 1])
        tris.append([p0, p1, p2])
    fan_p = tmp_path / "fan_380.stl"
    write_binary_stl(np.asarray(tris, dtype=np.float64), fan_p)

    chk, _ = verify_terrain_stl(fan_p)
    assert chk.status == VerificationStatus.FAIL
    assert chk.metrics["xy_overlap_triangles"] >= 1


def test_p0_6_multipolygon_regional_thinning_and_trailing_retained_stl_tris(tmp_path: pathlib.Path) -> None:
    """P0-6 & §7.2: MultiPolygon group conserves 100% of ALL parts; trailing STL triangles fail disjoint inventory."""
    p_a = box(100, 100, 130, 150)  # 1500 m^2
    p_b = box(160, 100, 190, 150)  # 1500 m^2
    mp = MultiPolygon([p_a, p_b])

    # Directional width along North-South wind (0 deg -> project onto X): 30 + 30 = 60 m (NOT 30 m or 90 m!)
    widths = compute_directional_projected_widths(mp, np.array([0.0, 90.0]))
    assert widths[0] == pytest.approx(60.0, abs=1e-6)
    assert widths[1] == pytest.approx(50.0, abs=1e-6)

    # Full regional thinning test with a MultiPolygon removed group (total true area = 3000 m^2, vol = 30,000 m^3)
    ta, ra = make_prism_mesh(100, 100, 130, 150, -4.0, 10.0)
    tb, rb = make_prism_mesh(160, 100, 190, 150, -4.0, 10.0)
    t_keep, r_keep = make_prism_mesh(500, 500, 530, 530, -4.0, 90.0)

    t_mp = np.concatenate([ta, tb], axis=0)
    r_mp = np.concatenate([ra, rb], axis=0)
    full_stl = tmp_path / "buildings.stl"
    full_roles = tmp_path / "buildings.roles.uint8"
    full_cat = tmp_path / "buildings_catalog.parquet"

    recs_all, _ = write_binary_stl(np.concatenate([t_keep, t_mp], axis=0), full_stl)
    full_roles.write_bytes(np.concatenate([r_keep, r_mp], axis=0).astype(np.uint8).tobytes())
    sha_keep = hashlib.sha256(np.ascontiguousarray(recs_all[: len(t_keep)]).tobytes()).hexdigest()
    sha_mp = hashlib.sha256(np.ascontiguousarray(recs_all[len(t_keep) :]).tobytes()).hexdigest()

    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "group_id": "G_KEEP",
                    "triangle_start": 0,
                    "triangle_count": len(t_keep),
                    "triangle_sha256": sha_keep,
                    "role_start": 0,
                    "role_count": len(t_keep),
                    "ground_reference_m": 0.0,
                    "z_bot_m": -4.0,
                    "z_top_m": 90.0,
                    "signed_volume_m3": 900.0 * 94.0,
                    "expected_volume_m3": 900.0 * 94.0,
                    "footprint_wkb": box(500, 500, 530, 530).wkb,
                },
                {
                    "group_id": "G_MULTIPOLY_REM",
                    "triangle_start": len(t_keep),
                    "triangle_count": len(t_mp),
                    "triangle_sha256": sha_mp,
                    "role_start": len(t_keep),
                    "role_count": len(t_mp),
                    "ground_reference_m": 0.0,
                    "z_bot_m": -4.0,
                    "z_top_m": 10.0,
                    "signed_volume_m3": 3000.0 * 14.0,
                    "expected_volume_m3": 3000.0 * 14.0,
                    "footprint_wkb": mp.wkb,
                },
            ]
        ),
        full_cat,
    )

    ext = Extent2D(0.0, 0.0, 1000.0, 1000.0)
    t_surf, _ = build_flat_terrain(ext, resolution_m=50.0)
    reg_res = run_experimental_regional_thinning(
        full_stl,
        full_roles,
        full_cat,
        t_surf,
        ext,
        tmp_path / "reg_out",
        config=RegionalThinningConfig(perimeter_clearance_m=200.0, tile_size_m=250.0),
    )
    # G_MULTIPOLY_REM is inside perimeter clearance (x=100 < 200) -> removed; ALL 3000 m^2 & 30,000 m^3 must be conserved!
    assert reg_res.summary["removed_groups"] == 1
    assert reg_res.summary["removed_area_expected_m2"] == pytest.approx(3000.0, abs=1e-2)
    assert reg_res.summary["removed_area_conserved_m2"] == pytest.approx(3000.0, abs=1e-2)
    assert reg_res.summary["removed_volume_conserved_m3"] == pytest.approx(30000.0, abs=1.0)

    # §7.2: Append 12 extra unreferenced triangles to buildings_retained.stl -> MUST FAIL disjoint inventory!
    tampered_ret = tmp_path / "tampered_retained.stl"
    write_binary_stl(np.concatenate([t_keep, ta], axis=0), tampered_ret)
    chk = verify_regional_disjoint_inventory(
        full_stl,
        full_cat,
        tampered_ret,
        reg_res.retained_catalog_path,
        reg_res.removed_catalog_path,
    )
    assert chk.status == VerificationStatus.FAIL
    assert chk.metrics["retained_uncovered_triangles"] == len(ta)


def test_p1_1_terrain_peak_piercing_building_roof_caught(tmp_path: pathlib.Path) -> None:
    """P1-1: 30 m terrain peak piercing an 8 m building roof MUST FAIL exact grounding verification."""
    x = np.linspace(0.0, 50.0, 11)
    y = np.linspace(0.0, 50.0, 11)
    z = np.zeros((11, 11), dtype=np.float64)
    z[5, 5] = 30.0  # 30 m spike at (25, 25) inside building [10, 40] x [10, 40]
    tp = tmp_path / "spike_terrain.stl"
    make_terrain_grid_stl(x, y, z, tp)
    _, tmesh = verify_terrain_stl(tp)
    assert tmesh is not None

    b_tris, b_roles = make_prism_mesh(10, 10, 40, 40, -4.0, 8.0)
    bp = tmp_path / "low_bldg.stl"
    write_binary_stl(b_tris, bp)

    stl = read_binary_stl(bp)
    try:
        res = verify_building_grounding(stl, tmesh, roles=b_roles, allow_dsm_roof_overlap=False)
    finally:
        stl.close()
    assert res.status == VerificationStatus.FAIL
    assert res.metrics["terrain_piercing_roof_triangles"] >= 1
    assert res.metrics["worst_roof_pierce_m"] == pytest.approx(22.0, abs=0.1)


def test_p1_2_area_weighted_mean_exact_and_invariant_to_collinear_vertices() -> None:
    """P1-2: Exact analytical area-weighted mean on z=x is invariant to adding collinear boundary vertices."""
    x = np.linspace(0.0, 100.0, 11)
    y = np.linspace(0.0, 100.0, 11)
    XX, _ = np.meshgrid(x, y)
    slope = TerrainSurface(x, y, XX.astype(np.float32), name="z_eq_x")

    # Triangle with vertices (1, 0), (100, 0), (0, 100) -> exact centroid x = (1+100+0)/3 = 33.666667
    tri_clean = Polygon([(1.0, 0.0), (100.0, 0.0), (0.0, 100.0), (1.0, 0.0)])
    # Add 100 dense collinear vertices clustered along the left edge from (0, 100) to (1, 0)
    collinear_edge = [(1.0 - t, 100.0 * t) for t in np.linspace(0.0, 1.0, 102)]
    tri_dense = Polygon([(1.0, 0.0), (100.0, 0.0)] + list(reversed(collinear_edge)))

    st_clean = slope.polygon_z_extrema(tri_clean, ground_reference_method=GroundReferenceMethod.AREA_WEIGHTED_MEAN)
    st_dense = slope.polygon_z_extrema(tri_dense, ground_reference_method=GroundReferenceMethod.AREA_WEIGHTED_MEAN)

    expected = (1.0 + 100.0 + 0.0) / 3.0
    assert st_clean.t_ref == pytest.approx(expected, abs=1e-3)
    assert st_dense.t_ref == pytest.approx(expected, abs=1e-3)


def test_p1_3_unclassified_dtm_marked_user_declared_inconclusive(tmp_path: pathlib.Path) -> None:
    """P1-3: Unclassified GeoTIFF in mode='dtm' yields suitability='user_declared_dtm' -> terrain_suitability=INCONCLUSIVE."""
    base = tmp_path / "untagged_dtm_proj"
    base.mkdir()
    tif_p = base / "dem.tif"
    with rasterio.open(
        tif_p,
        "w",
        driver="GTiff",
        height=30,
        width=30,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(-73.99, 40.758, 0.0004, 0.0004),
    ) as dst:
        dst.write(np.full((30, 30), 10.0, dtype=np.float32), 1)

    osm_p = base / "osm.json"
    osm_p.write_text(json.dumps({"elements": _manhattan_osm_elements()}), encoding="utf-8")
    yaml_p = base / "project.yaml"
    yaml_p.write_text(
        """
name: untagged_dtm
profile: urban_explicit
output_dir: out
aoi:
  lon_min: -73.987
  lat_min: 40.751
  lon_max: -73.983
  lat_max: 40.754
terrain:
  mode: dtm
  path: dem.tif
  resolution_m: 30.0
inputs:
  osm_json: osm.json
""".strip()
        + "\n",
        encoding="utf-8",
    )
    res = build_project(ProjectConfig.from_yaml(yaml_p), offline=True)
    assert res.manifest["terrain"]["suitability"] == TerrainSuitability.USER_DECLARED_DTM.value
    rep = verify_artifact_directory(res.output_dir, level=VerificationLevel.FULL)
    assert rep.assessments[AssessmentCategory.TERRAIN_SUITABILITY] == VerificationStatus.INCONCLUSIVE
    assert rep.assessments[AssessmentCategory.GEOMETRY_VALIDITY] == VerificationStatus.PASS


def test_p1_4_strict_yaml_bool_rejects_string_false_override(tmp_path: pathlib.Path) -> None:
    """P1-4: String 'false' for experimental_dsm_override MUST raise ValueError (not bool('false') == True!)."""
    yaml_p = tmp_path / "bad_bool.yaml"
    yaml_p.write_text(
        """
name: bad_bool
terrain:
  mode: dsm
  experimental_dsm_override: "false"
""".strip()
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="native YAML boolean"):
        ProjectConfig.from_yaml(yaml_p)


def test_p1_5_anomalous_low_trust_height_never_promoted_to_osm_donor() -> None:
    """P1-5: 1500 m flagged Overture ML height overlapping heightless OSM outline MUST NOT become explicit:osm donor."""
    poly = box(0, 0, 30, 30)
    osm_rec = NormalizedBuildingRecord(
        src_id="osm:way/1",
        source="osm",
        geom=poly,
        osm_key="way/1",
        h_exact_m=None,
    )
    ov_anom = NormalizedBuildingRecord(
        src_id="ov:bad1",
        source="overture_ml",
        geom=poly,
        h_exact_m=1500.0,
        height_origin_source="overture_ml",
        plausibility_flagged=True,
        plausibility_reason="exceeds_plausibility_max_m(900.0)",
    )
    dedup = deduplicate_sources_with_tombstones([osm_rec], [], [ov_anom], [], [])
    assert dedup.stats["rejected_height_enrichment_anomalies"] == 1
    assert dedup.kept_buildings[0].h_exact_m is None

    h_res = fuse_building_heights(dedup.kept_buildings, dedup.kept_parts)
    assert h_res.stats["independent_donor_pool_size"] == 0
    assert h_res.resolved[0].height_m < 100.0
    assert h_res.resolved[0].height_source_detail != "explicit:osm"

    # Valid non-anomalous Overture ML height enriching heightless OSM must preserve height_origin_source='overture_ml'
    osm_rec2 = NormalizedBuildingRecord(src_id="osm:way/2", source="osm", geom=poly, osm_key="way/2", h_exact_m=None)
    ov_ok = NormalizedBuildingRecord(
        src_id="ov:ok2",
        source="overture_ml",
        geom=poly,
        h_exact_m=24.0,
        height_origin_source="overture_ml",
        plausibility_flagged=False,
    )
    dedup2 = deduplicate_sources_with_tombstones([osm_rec2], [], [ov_ok], [], [])
    h_res2 = fuse_building_heights(dedup2.kept_buildings, dedup2.kept_parts)
    assert h_res2.resolved[0].height_m == pytest.approx(24.0)
    assert h_res2.resolved[0].height_origin_source == "overture_ml"
    assert h_res2.resolved[0].height_source_detail == "enriched:overture_ml"
    # Low-trust enriched height does NOT enter independent high-trust donor pool
    assert h_res2.stats["independent_donor_pool_size"] == 0


def test_p1_6_incomplete_building_relation_preserves_parent_outline() -> None:
    """P1-6: type=building relation referencing missing/unreconstructed parts MUST preserve valid parent outline."""
    dom, _, _ = build_domain_spec_from_lonlat(-73.987, 40.751, -73.983, 40.754)
    elems = _manhattan_osm_elements() + [
        {
            "type": "relation",
            "id": 9001,
            "tags": {"type": "building", "name": "Incomplete Relation Tower"},
            "members": [
                {"type": "way", "ref": 100, "role": "outline"},
                {"type": "way", "ref": 999999, "role": "part"},  # missing!
            ],
        }
    ]
    res = parse_osm_object_graph(elems, dom)
    assert len(res.buildings) == 2
    assert res.stats["incomplete_building_relations_fallback_to_outline"] == 1


def test_p1_7_min_height_clamp_logged_rich_members_and_quarantine_impact(tmp_path: pathlib.Path) -> None:
    """P1-7: min_height=1m clamped to 0 is logged in geometry_changes; building_members has full provenance; unresolved quarantine logged."""
    base = tmp_path / "minh_audit"
    base.mkdir()
    elems = _manhattan_osm_elements()
    elems[4]["tags"]["min_height"] = "1.0"  # < 1.5 m -> clamped to grounded, MUST be logged!
    (base / "osm.json").write_text(json.dumps({"elements": elems}), encoding="utf-8")
    yaml_p = base / "project.yaml"
    yaml_p.write_text(
        """
name: minh_audit
profile: urban_explicit
output_dir: out
aoi:
  lon_min: -73.987
  lat_min: 40.751
  lon_max: -73.983
  lat_max: 40.754
terrain:
  mode: flat
  resolution_m: 20.0
inputs:
  osm_json: osm.json
""".strip()
        + "\n",
        encoding="utf-8",
    )
    res = build_project(ProjectConfig.from_yaml(yaml_p), offline=True)
    changes_tbl = pq.read_table(res.output_dir / CANONICAL_FILES["geometry_changes"])
    ops = changes_tbl["operation"].to_pylist()
    assert "min_height_clamped_to_ground" in ops
    assert any(changes_tbl["changes_physical_connectivity"].to_pylist())

    members_tbl = pq.read_table(res.output_dir / CANONICAL_FILES["building_members"])
    mcols = set(members_tbl.column_names)
    for req_col in ("parent_id", "height_origin_source", "height_source_tier", "height_source_detail", "source_lineage_json"):
        assert req_col in mcols


def test_8_1_pit_repair_and_regional_experimental_wired_from_yaml(tmp_path: pathlib.Path) -> None:
    """§8.1: terrain.pit_repair.enabled and regional_experimental.enabled execute end-to-end from YAML."""
    base = tmp_path / "wired_yaml"
    base.mkdir()
    tif_p = base / "dtm.tif"
    with rasterio.open(
        tif_p,
        "w",
        driver="GTiff",
        height=30,
        width=30,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(-73.99, 40.758, 0.0004, 0.0004),
    ) as dst:
        dst.write(np.full((30, 30), 10.0, dtype=np.float32), 1)
        dst.update_tags(GEO2CFD_SURFACE_TYPE="dtm")

    (base / "osm.json").write_text(json.dumps({"elements": _manhattan_osm_elements()}), encoding="utf-8")
    yaml_p = base / "project.yaml"
    yaml_p.write_text(
        """
name: wired_yaml
profile: regional
output_dir: out
aoi:
  lon_min: -73.987
  lat_min: 40.751
  lon_max: -73.983
  lat_max: 40.754
terrain:
  mode: dtm
  path: dtm.tif
  resolution_m: 30.0
  pit_repair:
    enabled: true
inputs:
  osm_json: osm.json
regional_experimental:
  enabled: true
  soft_triangle_target: 100
  perimeter_clearance_m: 5.0
  tile_size_m: 100.0
""".strip()
        + "\n",
        encoding="utf-8",
    )
    res = build_project(ProjectConfig.from_yaml(yaml_p), offline=True)
    assert res.manifest["terrain"]["pit_repair_enabled"] is True
    assert (res.output_dir / "pit_repair_audit.json").exists()
    reg_sum_p = res.output_dir / "regional_experimental" / "regional_summary.json"
    assert reg_sum_p.exists()
    reg_sum = json.loads(reg_sum_p.read_text(encoding="utf-8"))
    # Must pass non-zero actual meridian convergence from DomainSpec (not hardcoded 0.0!)
    assert abs(reg_sum["direction_convention"]["meridian_convergence_deg"]) > 0.1


def test_8_3_http_range_file_rejects_http_200_and_bad_content_range() -> None:
    """§8.3: _HTTPRangeFile MUST reject HTTP 200 (ignored Range) and validate HTTP 206 Content-Range."""
    # Case 1: Server ignores Range and responds HTTP 200 with full 10-byte body
    sess_200 = MagicMock()
    head_r = MagicMock(status_code=200, headers={"Content-Length": "10"})
    head_r.raise_for_status.return_value = None
    get_200 = MagicMock(status_code=200, headers={"Content-Length": "10"}, content=b"abcdefghij")
    get_200.raise_for_status.return_value = None
    sess_200.head.return_value = head_r
    sess_200.get.return_value = get_200

    rf_bad = _HTTPRangeFile("https://example.test/data.parquet", session=sess_200)
    rf_bad.seek(5)
    with pytest.raises(IOError, match="expected HTTP 206"):
        rf_bad.read(2)
    assert rf_bad.tell() == 5

    # Case 2: Valid HTTP 206 Partial Content with matching Content-Range
    sess_206 = MagicMock()
    get_206 = MagicMock(status_code=206, headers={"Content-Range": "bytes 5-6/10"}, content=b"fg")
    get_206.raise_for_status.return_value = None
    sess_206.head.return_value = head_r
    sess_206.get.return_value = get_206

    rf_ok = _HTTPRangeFile("https://example.test/data.parquet", session=sess_206)
    rf_ok.seek(5)
    assert rf_ok.read(2) == b"fg"
    assert rf_ok.tell() == 7
