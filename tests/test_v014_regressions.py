"""Exact-ground-truth regression tests for Geo2CFD v0.1.4 structural fixes (F01–F12).

Every geometry/elevation test asserts exact analytical z_bot, z_top, volume, and cross-source
equivalence rather than weak inequality or status-only checks.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import shutil
import time

from click.testing import CliRunner
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Polygon, box

from geo2cfd.cli import main as cli_main
from geo2cfd.config import ConfigValidationError, ProjectConfig
from geo2cfd.constants import CANONICAL_FILES, ROLE_FOUNDATION_BOTTOM, ROLE_SOFFIT
from geo2cfd.contracts.audit import AssessmentCategory, VerificationLevel, VerificationStatus
from geo2cfd.contracts.domain import Extent2D
from geo2cfd.contracts.terrain import TerrainMode
from geo2cfd.policies import build_domain_spec_from_lonlat
from geo2cfd.fetch.lockfile import LockInputEntry, sha256_file
from geo2cfd.fetch.orchestrator import fetch_project_inputs
from geo2cfd.fusion.grouping import build_group_plans
from geo2cfd.fusion.heights import ResolvedBuildingRecord
from geo2cfd.geometry.stepped_shell import build_stepped_shell_group, extrude_isolated_prism
from geo2cfd.ingest.osm_graph import parse_osm_object_graph
from geo2cfd.ingest.schema import NormalizedBuildingRecord
from geo2cfd.pipeline import EmptyBuildError, build_project
from geo2cfd.policies.repair import GeometryRepairPolicy
from geo2cfd.regional.thinning import ProtectionAnchor, RegionalThinningConfig, run_experimental_regional_thinning
from geo2cfd.terrain.builder import TerrainNodataError, build_flat_terrain, build_terrain_from_raster
from geo2cfd.verify.runner import verify_artifact_directory
from geo2cfd.verify.stl import read_binary_stl
from geo2cfd.verify.topology import compute_connected_shell_volumes, reconstruct_mesh_topology
from tests.fixtures.synthetic import make_prism_mesh, write_binary_stl, write_canonical_artifact_dir

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
QUICKSTART_DIR = REPO_ROOT / "examples" / "synthetic_quickstart"


def _copy_quickstart(dst: pathlib.Path) -> pathlib.Path:
    shutil.copytree(QUICKSTART_DIR, dst, ignore=shutil.ignore_patterns("output", "*.tmp"))
    return dst / "project.yaml"


def _update_manifest_hashes(out_dir: pathlib.Path, manifest: dict) -> None:
    hashes = dict(manifest.get("artifacts_sha256") or {})
    for k in list(hashes.keys()):
        fp = out_dir / k
        if fp.exists() and fp.is_file():
            hashes[k] = hashlib.sha256(fp.read_bytes()).hexdigest()
    manifest["artifacts_sha256"] = hashes
    (out_dir / CANONICAL_FILES["manifest"]).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def _write_overture_parquet(path: pathlib.Path, rows: list[dict]) -> None:
    schema = pa.schema(
        [
            ("id", pa.string()),
            ("geometry", pa.binary()),
            ("height", pa.float64()),
            ("min_height", pa.float64()),
            ("num_floors", pa.float64()),
            ("min_floor", pa.float64()),
            ("num_floors_underground", pa.float64()),
            ("is_underground", pa.bool_()),
            ("class", pa.string()),
            ("subtype", pa.string()),
            ("building_id", pa.string()),
            (
                "sources",
                pa.list_(
                    pa.struct(
                        [
                            ("dataset", pa.string()),
                            ("record_id", pa.string()),
                            ("confidence", pa.float64()),
                        ]
                    )
                ),
            ),
        ]
    )
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)


def _make_lonlat_rect_osm(
    lon0: float,
    lat0: float,
    lon1: float,
    lat1: float,
    *,
    way_id: int,
    node_start: int,
    tags: dict[str, str],
) -> list[dict]:
    coords = [(lon0, lat0), (lon1, lat0), (lon1, lat1), (lon0, lat1)]
    elems = [
        {"type": "node", "id": node_start + i, "lon": lon, "lat": lat}
        for i, (lon, lat) in enumerate(coords)
    ]
    nids = [node_start + i for i in range(4)] + [node_start]
    elems.append({"type": "way", "id": way_id, "version": 1, "nodes": nids, "tags": tags})
    return elems


def test_f01_elevated_soffit_exact_thickness_and_volume_both_paths() -> None:
    """F01: 20m x 10m horizontal elevated slab keeps exact z_bot/z_top/volume in BOTH prism and stepped-shell paths."""
    spec, _, _ = build_domain_spec_from_lonlat(0.0, 0.0, 0.002, 0.002, acquisition_halo_m=50.0)
    terrain, _ = build_flat_terrain(spec.delivered_domain_local, resolution_m=20.0, constant_elevation_m=0.0)
    rp = GeometryRepairPolicy.urban_explicit()
    poly = box(-10.0, -5.0, 10.0, 5.0)  # exact 20 m x 10 m = 200 m^2

    cases = [
        (8.5, 10.0, 300.0),
        (9.0, 10.0, 200.0),
        (9.5, 10.0, 100.0),
    ]
    for min_h, top_h, exp_vol in cases:
        member = {
            "src_id": f"slab_{min_h}",
            "source": "osm_part",
            "geom": poly,
            "height_m": top_h,
            "min_height_m": min_h,
            "raw_min_height_m": min_h,
            "is_part": True,
        }
        r_prism = extrude_isolated_prism("g_prism", member, terrain, repair_policy=rp)
        r_shell = build_stepped_shell_group("g_shell", [member], terrain, repair_policy=rp)

        for label, res in (("isolated_prism", r_prism), ("stepped_shell", r_shell)):
            assert res.ok and res.artifact is not None, f"{label} failed for min_h={min_h}: {res.error}"
            art = res.artifact
            assert abs(art.z_bot_m - min_h) < 1e-4, f"{label} z_bot={art.z_bot_m}, expected {min_h}"
            assert abs(art.z_top_m - top_h) < 1e-4, f"{label} z_top={art.z_top_m}, expected {top_h}"
            assert abs(art.signed_volume_m3 - exp_vol) < 1e-2, f"{label} vol={art.signed_volume_m3}, expected {exp_vol}"
            assert abs(art.expected_volume_m3 - exp_vol) < 1e-2
            assert int(np.sum(art.roles == ROLE_SOFFIT)) > 0
            assert int(np.sum(art.roles == ROLE_FOUNDATION_BOTTOM)) == 0
            assert len(art.geometry_changes) == 0
            verts = art.recs["vertices"]
            assert np.isclose(verts[:, :, 2].min(), min_h, atol=1e-4)
            assert np.isclose(verts[:, :, 2].max(), top_h, atol=1e-4)

    # 0.3 m ultra-thin slab (< 0.5 m) must be quarantined in BOTH paths under urban_explicit
    thin_member = {
        "src_id": "slab_9.7",
        "source": "osm_part",
        "geom": poly,
        "height_m": 10.0,
        "min_height_m": 0.0,
        "raw_min_height_m": 9.7,
        "is_part": True,
    }
    r_p_bad = extrude_isolated_prism("g_p_bad", thin_member, terrain, repair_policy=rp)
    r_s_bad = build_stepped_shell_group("g_s_bad", [thin_member], terrain, repair_policy=rp)
    assert not r_p_bad.ok and "thin_elevated_soffit_below_min_thickness" in (r_p_bad.error or "")
    assert not r_s_bad.ok and "thin_elevated_soffit_below_min_thickness" in (r_s_bad.error or "")


def test_f02_osm_and_overture_elevated_skybridge_exact_equivalence(tmp_path: pathlib.Path) -> None:
    """F02: Identical 0.5m elevated part produces identical exact z_bot=9.5, z_top=10.0, volume across OSM & Overture."""
    lon0, lat0, lon1, lat1 = 0.0010, 0.0010, 0.0012, 0.0011

    # 1. OSM part pipeline
    osm_dir = tmp_path / "osm_run"
    osm_dir.mkdir()
    osm_elems = _make_lonlat_rect_osm(
        lon0, lat0, lon1, lat1,
        way_id=101,
        node_start=1,
        tags={"building:part": "yes", "height": "10", "min_height": "9.5"},
    )
    (osm_dir / "osm.json").write_text(json.dumps({"elements": osm_elems}), encoding="utf-8")
    osm_yaml = osm_dir / "project.yaml"
    osm_yaml.write_text(
        "\n".join(
            [
                "name: osm_skybridge",
                "profile: urban_explicit",
                "output_dir: output",
                "aoi: {lon_min: 0.0, lat_min: 0.0, lon_max: 0.003, lat_max: 0.003}",
                "terrain: {mode: flat, constant_elevation_m: 0.0, resolution_m: 30.0}",
                "inputs: {osm_json: osm.json}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    r_osm = build_project(ProjectConfig.from_yaml(osm_yaml), offline=True)
    v_osm = verify_artifact_directory(r_osm.output_dir, level=VerificationLevel.FULL)
    assert v_osm.overall_acceptance == VerificationStatus.PASS, v_osm.to_dict()

    # 2. Overture building_part pipeline with identical footprint and height/min_height
    ov_dir = tmp_path / "ov_run"
    ov_dir.mkdir()
    poly_ll = box(lon0, lat0, lon1, lat1)
    _write_overture_parquet(
        ov_dir / "parts.parquet",
        [
            {
                "id": "ovp1",
                "geometry": poly_ll.wkb,
                "height": 10.0,
                "min_height": 9.5,
                "num_floors": None,
                "min_floor": None,
                "num_floors_underground": 0.0,
                "is_underground": False,
                "class": "commercial",
                "subtype": "commercial",
                "building_id": "ovb1",
                "sources": [{"dataset": "OpenStreetMap", "record_id": "w101", "confidence": None}],
            }
        ],
    )
    ov_yaml = ov_dir / "project.yaml"
    ov_yaml.write_text(
        "\n".join(
            [
                "name: ov_skybridge",
                "profile: urban_explicit",
                "output_dir: output",
                "aoi: {lon_min: 0.0, lat_min: 0.0, lon_max: 0.003, lat_max: 0.003}",
                "terrain: {mode: flat, constant_elevation_m: 0.0, resolution_m: 30.0}",
                "inputs: {overture_parts: parts.parquet}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    r_ov = build_project(ProjectConfig.from_yaml(ov_yaml), offline=True)
    v_ov = verify_artifact_directory(r_ov.output_dir, level=VerificationLevel.FULL)
    assert v_ov.overall_acceptance == VerificationStatus.PASS, v_ov.to_dict()

    cat_osm = pq.read_table(r_osm.output_dir / CANONICAL_FILES["buildings_catalog"]).to_pylist()[0]
    cat_ov = pq.read_table(r_ov.output_dir / CANONICAL_FILES["buildings_catalog"]).to_pylist()[0]
    assert abs(cat_osm["z_bot_m"] - 9.5) < 1e-4
    assert abs(cat_osm["z_top_m"] - 10.0) < 1e-4
    assert abs(cat_ov["z_bot_m"] - 9.5) < 1e-4
    assert abs(cat_ov["z_top_m"] - 10.0) < 1e-4
    assert abs(cat_osm["signed_volume_m3"] - cat_ov["signed_volume_m3"]) < 1e-2

    from shapely import from_wkb
    area_exact = float(from_wkb(cat_ov["footprint_wkb"]).area)
    assert abs(cat_ov["signed_volume_m3"] - area_exact * 0.5) < 1e-1
    ov_roles = np.frombuffer((r_ov.output_dir / CANONICAL_FILES["buildings_roles"]).read_bytes(), dtype=np.uint8)
    assert int(np.sum(ov_roles == ROLE_SOFFIT)) > 0
    assert int(np.sum(ov_roles == ROLE_FOUNDATION_BOTTOM)) == 0

    # 3. Overture 0.3 m ultra-thin slab is quarantined (never grounded to -4 m)
    ov_thin_dir = tmp_path / "ov_thin"
    ov_thin_dir.mkdir()
    _write_overture_parquet(
        ov_thin_dir / "parts.parquet",
        [
            {
                "id": "ovp_thin",
                "geometry": poly_ll.wkb,
                "height": 10.0,
                "min_height": 9.7,
                "num_floors": None,
                "min_floor": None,
                "num_floors_underground": 0.0,
                "is_underground": False,
                "class": "commercial",
                "subtype": "commercial",
                "building_id": "ovb_thin",
                "sources": [{"dataset": "OpenStreetMap", "record_id": "w102", "confidence": None}],
            }
        ],
    )
    ov_thin_yaml = ov_thin_dir / "project.yaml"
    ov_thin_yaml.write_text(ov_yaml.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(EmptyBuildError):
        build_project(ProjectConfig.from_yaml(ov_thin_yaml), offline=True)
    r_thin = build_project(ProjectConfig.from_yaml(ov_thin_yaml), offline=True, allow_empty_build=True)
    assert r_thin.groups_built == 0 and r_thin.groups_quarantined == 1


def test_f03_geotiff_validity_mask_and_band_scale_offset_exact(tmp_path: pathlib.Path) -> None:
    """F03: All-invalid internal mask is rejected; band scale & offset + unit conversion produce exact elevation."""
    spec, _, _ = build_domain_spec_from_lonlat(0.0, 0.0, 0.004, 0.004, acquisition_halo_m=50.0)
    lt = spec.local_transform
    w_xmin = lt.origin_easting_m - 600.0
    w_ymax = lt.origin_northing_m + 600.0
    tf = from_origin(w_xmin, w_ymax, 12.0, 12.0)

    # Counterexample A: all-invalid internal validity mask (raw values = 50.0, mask = 0)
    masked_tif = tmp_path / "all_invalid_mask.tif"
    with rasterio.open(
        masked_tif,
        "w",
        driver="GTiff",
        height=100,
        width=100,
        count=1,
        dtype="float32",
        crs=lt.horizontal_crs,
        transform=tf,
    ) as dst:
        dst.write(np.full((1, 100, 100), 50.0, dtype=np.float32))
        dst.write_mask(np.zeros((100, 100), dtype=np.uint8))
        dst.update_tags(surface_type="dtm")

    with pytest.raises(TerrainNodataError):
        build_terrain_from_raster(
            masked_tif,
            spec,
            mode=TerrainMode.DTM,
            resolution_m=30.0,
            nodata_policy="error",
        )

    # Counterexample B: raw=500, scale=0.1, offset=5.0 -> exact 55.0 m
    scaled_tif = tmp_path / "scaled_dtm.tif"
    with rasterio.open(
        scaled_tif,
        "w",
        driver="GTiff",
        height=100,
        width=100,
        count=1,
        dtype="int16",
        crs=lt.horizontal_crs,
        transform=tf,
        nodata=-32768,
    ) as dst:
        dst.write(np.full((1, 100, 100), 500, dtype=np.int16))
        dst.scales = (0.1,)
        dst.offsets = (5.0,)
        dst.update_tags(surface_type="dtm")

    surf_m, _contract_m, metrics_m = build_terrain_from_raster(
        scaled_tif,
        spec,
        mode=TerrainMode.DTM,
        resolution_m=30.0,
        elevation_units="m",
        nodata_policy="error",
    )
    assert np.allclose(surf_m.z, 55.0, atol=1e-4), f"Expected 55.0 m, got [{surf_m.z.min()}, {surf_m.z.max()}]"
    assert abs(metrics_m["band_scale"] - 0.1) < 1e-9
    assert abs(metrics_m["band_offset"] - 5.0) < 1e-9
    assert abs(metrics_m["source_valid_pixel_fraction"] - 1.0) < 1e-9
    assert abs(metrics_m["domain_valid_pixel_fraction"] - 1.0) < 1e-9

    # Counterexample C: same scaled raster in feet -> exact (500 * 0.1 + 5.0) * 0.3048 = 16.764 m
    surf_ft, _, _ = build_terrain_from_raster(
        scaled_tif,
        spec,
        mode=TerrainMode.DTM,
        resolution_m=30.0,
        elevation_units="ft",
        nodata_policy="error",
    )
    assert np.allclose(surf_ft.z, 55.0 * 0.3048, atol=1e-3)


def test_f04_and_f10_cross_source_vertical_dedup_and_donor_attribution(tmp_path: pathlib.Path) -> None:
    """F04: Vertically separated OSM (0-10m) & Overture (20-30m) parts are BOTH kept.
    F10: Without lockfile, Overture height enrichment is preserved in attribution_report & source_lineage_json.
    """
    lon0, lat0, lon1, lat1 = 0.0010, 0.0010, 0.0012, 0.0012
    poly_ll = box(lon0, lat0, lon1, lat1)

    # --- F04: Vertically disjoint same-footprint parts ---
    f04_dir = tmp_path / "f04"
    f04_dir.mkdir()
    osm_elems = _make_lonlat_rect_osm(
        lon0, lat0, lon1, lat1,
        way_id=201,
        node_start=1,
        tags={"building:part": "yes", "height": "10"},
    )
    (f04_dir / "osm.json").write_text(json.dumps({"elements": osm_elems}), encoding="utf-8")
    _write_overture_parquet(
        f04_dir / "ov_parts.parquet",
        [
            {
                "id": "ov_upper_bridge",
                "geometry": poly_ll.wkb,
                "height": 30.0,
                "min_height": 20.0,
                "num_floors": None,
                "min_floor": None,
                "num_floors_underground": 0.0,
                "is_underground": False,
                "class": "commercial",
                "subtype": "commercial",
                "building_id": "ov_b_upper",
                "sources": [{"dataset": "Microsoft", "record_id": "ms_999", "confidence": 0.9}],
            }
        ],
    )
    f04_yaml = f04_dir / "project.yaml"
    f04_yaml.write_text(
        "\n".join(
            [
                "name: f04_vertical",
                "profile: urban_explicit",
                "output_dir: output",
                "aoi: {lon_min: 0.0, lat_min: 0.0, lon_max: 0.003, lat_max: 0.003}",
                "terrain: {mode: flat, constant_elevation_m: 0.0, resolution_m: 30.0}",
                "inputs: {osm_json: osm.json, overture_parts: ov_parts.parquet}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    r04 = build_project(ProjectConfig.from_yaml(f04_yaml), offline=True)
    v04 = verify_artifact_directory(r04.output_dir, level=VerificationLevel.FULL)
    assert v04.overall_acceptance == VerificationStatus.PASS, v04.to_dict()
    assert r04.audits["fusion"]["dedup_stats"]["secondary_parts_dedup"] == 0

    stl04 = read_binary_stl(r04.output_dir / CANONICAL_FILES["buildings_stl"])
    try:
        z_levels = sorted({round(float(z), 2) for z in stl04.records["vertices"][:, :, 2].ravel()})
    finally:
        stl04.close()
    assert z_levels == [-4.0, 10.0, 20.0, 30.0], f"Expected 4 exact Z levels [-4, 10, 20, 30], got {z_levels}"
    cat04 = pq.read_table(r04.output_dir / CANONICAL_FILES["buildings_catalog"]).to_pylist()
    from shapely import from_wkb
    fp_area = float(from_wkb(cat04[0]["footprint_wkb"]).area)
    total_vol = sum(c["signed_volume_m3"] for c in cat04)
    assert abs(total_vol - fp_area * (14.0 + 10.0)) < 0.2

    # --- F10: No lockfile; OSM missing height enriched by Overture ML height=55m ---
    f10_dir = tmp_path / "f10"
    f10_dir.mkdir()
    osm_no_h = _make_lonlat_rect_osm(
        lon0, lat0, lon1, lat1,
        way_id=301,
        node_start=1,
        tags={"building": "yes"},
    )
    (f10_dir / "osm.json").write_text(json.dumps({"elements": osm_no_h}), encoding="utf-8")
    _write_overture_parquet(
        f10_dir / "ov_bldgs.parquet",
        [
            {
                "id": "ov_ml_donor_1",
                "geometry": poly_ll.wkb,
                "height": 55.0,
                "min_height": None,
                "num_floors": None,
                "min_floor": None,
                "num_floors_underground": 0.0,
                "is_underground": False,
                "class": "commercial",
                "subtype": "commercial",
                "building_id": None,
                "sources": [{"dataset": "Microsoft", "record_id": "ms_donor_1", "confidence": 0.95}],
            }
        ],
    )
    f10_yaml = f10_dir / "project.yaml"
    f10_yaml.write_text(
        "\n".join(
            [
                "name: f10_attr",
                "profile: urban_explicit",
                "output_dir: output",
                "aoi: {lon_min: 0.0, lat_min: 0.0, lon_max: 0.003, lat_max: 0.003}",
                "terrain: {mode: flat, constant_elevation_m: 0.0, resolution_m: 30.0}",
                "inputs: {osm_json: osm.json, overture_buildings: ov_bldgs.parquet}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    r10 = build_project(ProjectConfig.from_yaml(f10_yaml), offline=True)
    members10 = pq.read_table(r10.output_dir / CANONICAL_FILES["building_members"]).to_pylist()
    assert len(members10) == 1
    assert members10[0]["height_origin_source"] == "overture_ml"
    assert abs(members10[0]["height_m"] - 55.0) < 1e-4
    lineage10 = json.loads(members10[0]["source_lineage_json"])
    assert any(
        isinstance(e, dict) and e.get("role") == "height_donor" and e.get("src_id") == "ov:ov_ml_donor_1"
        for e in lineage10
    ), f"Missing Overture donor in source_lineage_json: {lineage10}"

    attr10 = json.loads((r10.output_dir / "attribution_report.json").read_text(encoding="utf-8"))
    datasets = {str(a.get("dataset", "")) for a in attr10}
    assert "OpenStreetMap" in datasets
    assert "Overture Maps Buildings" in datasets


def test_f05_regional_tiles_declarative_schema_and_volume_conservation(tmp_path: pathlib.Path) -> None:
    """F05: NaN z0_policy_capped_m, zeroed volume_removed_m3, negative d_residual_diag_m, dup tile_id all FAIL."""
    proj_dir = tmp_path / "reg_proj"
    yp = _copy_quickstart(proj_dir)
    # Add regional_experimental with budget=0 so all buildings are removed -> non-zero removed volume in tiles
    yp.write_text(
        yp.read_text(encoding="utf-8")
        + "\nregional_experimental:\n  enabled: true\n  hard_triangle_budget: 0\n  perimeter_clearance_m: 0.0\n  tile_size_m: 200.0\n",
        encoding="utf-8",
    )
    res = build_project(ProjectConfig.from_yaml(yp), offline=True)
    base_rep = verify_artifact_directory(res.output_dir, level=VerificationLevel.FULL)
    assert base_rep.overall_acceptance == VerificationStatus.PASS, base_rep.to_dict()

    def _tamper_tiles(tag: str, mutator) -> VerificationStatus:
        d = tmp_path / f"tamper_{tag}"
        shutil.copytree(res.output_dir, d)
        tiles_p = d / "regional_experimental" / "z0_residual_tiles.parquet"
        rows = pq.read_table(tiles_p).to_pylist()
        mutator(rows)
        pq.write_table(pa.Table.from_pylist(rows), tiles_p)
        # Re-hash regional_manifest.json and manifest.json so we test semantic tile validation, not hash mismatch
        reg_man_p = d / "regional_experimental" / "regional_manifest.json"
        reg_man = json.loads(reg_man_p.read_text(encoding="utf-8"))
        reg_man["artifacts_sha256"]["z0_residual_tiles.parquet"] = sha256_file(tiles_p)
        reg_man_p.write_text(json.dumps(reg_man, indent=2) + "\n", encoding="utf-8")
        man = json.loads((d / CANONICAL_FILES["manifest"]).read_text(encoding="utf-8"))
        _update_manifest_hashes(d, man)
        rep = verify_artifact_directory(d, level=VerificationLevel.FULL)
        return rep.overall_acceptance

    assert _tamper_tiles("nan_cap", lambda rs: [r.update({"z0_policy_capped_m": float("nan")}) for r in rs]) == VerificationStatus.FAIL
    assert _tamper_tiles("zero_vol", lambda rs: [r.update({"volume_removed_m3": 0.0}) for r in rs]) == VerificationStatus.FAIL
    assert _tamper_tiles("neg_d", lambda rs: [r.update({"d_residual_diag_m": -99.0}) for r in rs]) == VerificationStatus.FAIL
    assert _tamper_tiles("cap_gt_raw", lambda rs: [r.update({"z0_policy_capped_m": float(r["z0_macdonald_raw_m"]) + 5.0}) for r in rs]) == VerificationStatus.FAIL
    assert _tamper_tiles("dup_id", lambda rs: [r.update({"tile_id": 0}) for r in rs]) == VerificationStatus.FAIL


def test_f06_manifest_contradictions_and_shenzhen_v31_elevated_only(tmp_path: pathlib.Path) -> None:
    """F06: All contradictory manifest mutations fail cleanly (no AttributeError); elevated-only fails shenzhen-v31."""
    proj_dir = tmp_path / "qs"
    res = build_project(ProjectConfig.from_yaml(_copy_quickstart(proj_dir)), offline=True)
    assert verify_artifact_directory(res.output_dir, level=VerificationLevel.FULL).overall_acceptance == VerificationStatus.PASS

    mutations: list[tuple[str, object]] = [
        ("bld_open", lambda m: m["buildings"].update({"closed": False})),
        ("bld_unoriented", lambda m: m["buildings"].update({"oriented": False})),
        ("ter_closed", lambda m: m["terrain"].update({"closed": True})),
        ("ter_loops3", lambda m: m["terrain"].update({"boundary_loops": 3})),
        ("ter_down", lambda m: m["terrain"].update({"normal_direction": "down"})),
        ("domain_empty", lambda m: m.update({"domain": {}})),
        ("dtm_flat_suit", lambda m: m["terrain"].update({"mode": "dtm", "suitability": "flat_idealized"})),
        ("features_list", lambda m: m.update({"features": []})),
    ]
    for name, fn in mutations:
        d = tmp_path / f"mut_{name}"
        shutil.copytree(res.output_dir, d)
        man_p = d / CANONICAL_FILES["manifest"]
        man = json.loads(man_p.read_text(encoding="utf-8"))
        fn(man)
        man_p.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
        rep = verify_artifact_directory(d, level=VerificationLevel.FULL)
        assert rep.overall_acceptance == VerificationStatus.FAIL, f"Mutation {name} unexpectedly passed!"
        if name == "dtm_flat_suit":
            assert rep.assessments[AssessmentCategory.TERRAIN_SUITABILITY] == VerificationStatus.FAIL

    # Fully elevated scene (0 grounded bottom triangles -> measured_min_embed_m is None) fails shenzhen-v31
    x = np.linspace(0.0, 50.0, 6)
    y = np.linspace(0.0, 50.0, 6)
    z = np.zeros((6, 6))
    tris, roles = make_prism_mesh(10.0, 10.0, 30.0, 20.0, 10.0, 15.0, bottom_role=ROLE_SOFFIT)
    elev_dir = write_canonical_artifact_dir(
        tmp_path / "elev_only",
        groups=[
            {
                "group_id": "E1",
                "tris": tris,
                "roles": roles,
                "expected_volume_m3": 200.0 * 5.0,
                "ground_reference_m": 0.0,
                "embedding_target_m": 4.0,
                "z_bot_m": 10.0,
                "z_top_m": 15.0,
                "has_elevated_soffit": True,
                "footprint_poly": box(10.0, 10.0, 30.0, 20.0),
                "planar_evidence": [{"area_m2": 200.0, "intervals": [[10.0, 15.0]]}],
            }
        ],
        terrain_x=x,
        terrain_y=y,
        terrain_z=z,
    )
    rep_sz = verify_artifact_directory(elev_dir, level=VerificationLevel.PROFILE, profile="shenzhen-v31")
    assert rep_sz.overall_acceptance == VerificationStatus.FAIL
    p_chk = next(c for c in rep_sz.checks if c.check == "profile_shenzhen_v31_acceptance")
    assert p_chk.status == VerificationStatus.FAIL


def test_f07_regional_protection_anchor_nan_rejected_config_and_api(tmp_path: pathlib.Path) -> None:
    """F07: Non-finite or negative protection anchor parameters fail in BOTH YAML config and direct Python API."""
    bad_yaml = tmp_path / "bad_anchor.yaml"
    bad_yaml.write_text(
        "\n".join(
            [
                "name: bad_anc",
                "aoi: {lon_min: 0.0, lat_min: 0.0, lon_max: 0.004, lat_max: 0.004}",
                "regional_experimental:",
                "  enabled: true",
                "  hard_triangle_budget: 0",
                "  anchors:",
                "    - {name: good, x_local_m: 0.0, y_local_m: 0.0, radius_m: 1000.0}",
                "    - {name: poison, x_local_m: 0.0, y_local_m: 0.0, radius_m: .nan}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigValidationError):
        ProjectConfig.from_yaml(bad_yaml)

    # Also verify direct Python API refuses NaN anchor instead of poisoning valid anchor via np.minimum
    proj_dir = tmp_path / "qs_api"
    res = build_project(ProjectConfig.from_yaml(_copy_quickstart(proj_dir)), offline=True)
    spec, _, _ = build_domain_spec_from_lonlat(0.0, 0.0, 0.004, 0.004, acquisition_halo_m=50.0)
    terrain, _ = build_flat_terrain(spec.delivered_domain_local, resolution_m=30.0)
    bad_cfg = RegionalThinningConfig(
        hard_triangle_budget=0,
        perimeter_clearance_m=0.0,
        anchors=(
            ProtectionAnchor("good", 0.0, 0.0, 1000.0),
            ProtectionAnchor("poison", 0.0, 0.0, float("nan")),
        ),
    )
    with pytest.raises(ValueError, match="finite"):
        run_experimental_regional_thinning(
            res.output_dir / CANONICAL_FILES["buildings_stl"],
            res.output_dir / CANONICAL_FILES["buildings_roles"],
            res.output_dir / CANONICAL_FILES["buildings_catalog"],
            terrain,
            spec.delivered_domain_local,
            tmp_path / "reg_out",
            config=bad_cfg,
        )


def test_f08_empty_build_refuses_to_overwrite_existing_valid_output(tmp_path: pathlib.Path) -> None:
    """F08: Locked empty OSM JSON fails build and preserves previously valid output untouched."""
    proj_dir = tmp_path / "qs_empty"
    yp = _copy_quickstart(proj_dir)
    runner = CliRunner()

    r1 = runner.invoke(cli_main, ["build", str(yp), "--offline"])
    assert r1.exit_code == 0, r1.output
    out_dir = proj_dir / "output"
    orig_stl_sha = sha256_file(out_dir / CANONICAL_FILES["buildings_stl"])
    assert verify_artifact_directory(out_dir, level=VerificationLevel.FULL).overall_acceptance == VerificationStatus.PASS

    # Replace locked OSM file with valid empty elements list and update lockfile hash
    osm_p = proj_dir / "synthetic_osm.json"
    osm_p.write_text(json.dumps({"elements": []}, indent=2) + "\n", encoding="utf-8")
    lock_p = proj_dir / "synthetic_lock.json"
    lock_d = json.loads(lock_p.read_text(encoding="utf-8"))
    lock_d["inputs"]["osm"]["sha256"] = sha256_file(osm_p)
    lock_p.write_text(json.dumps(lock_d, indent=2) + "\n", encoding="utf-8")

    r2 = runner.invoke(cli_main, ["build", str(yp), "--offline"])
    assert r2.exit_code != 0
    # Existing valid output must remain completely intact
    assert sha256_file(out_dir / CANONICAL_FILES["buildings_stl"]) == orig_stl_sha
    assert verify_artifact_directory(out_dir, level=VerificationLevel.FULL).overall_acceptance == VerificationStatus.PASS


def test_f09_hybrid_remote_fetch_plus_local_dtm_and_water_full_loop(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F09: `fetch` pins remote OSM + local DTM + local water GeoJSON so `build --offline -> verify --full` passes in one shot."""
    proj_dir = tmp_path / "hybrid"
    proj_dir.mkdir()
    spec, _, _ = build_domain_spec_from_lonlat(0.0, 0.0, 0.004, 0.004, acquisition_halo_m=50.0)
    lt = spec.local_transform

    # Local bare-earth DTM GeoTIFF
    dtm_path = proj_dir / "local_dtm.tif"
    tf = from_origin(lt.origin_easting_m - 600.0, lt.origin_northing_m + 600.0, 12.0, 12.0)
    with rasterio.open(
        dtm_path,
        "w",
        driver="GTiff",
        height=100,
        width=100,
        count=1,
        dtype="float32",
        crs=lt.horizontal_crs,
        transform=tf,
    ) as dst:
        dst.write(np.full((1, 100, 100), 12.5, dtype=np.float32))
        dst.update_tags(SURFACE_TYPE="dtm")

    # Local water GeoJSON
    water_path = proj_dir / "local_water.geojson"
    water_path.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "crs": "local",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {"water_type": "inland"},
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [[[-200, -200], [-150, -200], [-150, -150], [-200, -150], [-200, -200]]],
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    yp = proj_dir / "project.yaml"
    yp.write_text(
        "\n".join(
            [
                "name: hybrid_remote_local",
                "profile: urban_explicit",
                "output_dir: output",
                "aoi: {lon_min: 0.0, lat_min: 0.0, lon_max: 0.004, lat_max: 0.004, acquisition_halo_m: 50.0}",
                "terrain:",
                "  mode: dtm",
                "  path: local_dtm.tif",
                "  resolution_m: 30.0",
                "  water_polygons_geojson: local_water.geojson",
                "inputs:",
                "  lockfile: inputs.lock.json",
                "fetch:",
                "  overpass_enabled: true",
                "  overture_enabled: false",
                "  copernicus_dsm_enabled: false",
                "  cache_dir: cache",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Mock remote Overpass fetch writing cached OSM JSON + returning LockInputEntry
    def _fake_overpass(lon_min, lat_min, lon_max, lat_max, cache_dir, **kwargs):
        osm_dst = pathlib.Path(cache_dir) / "osm_buildings_raw.json"
        shutil.copyfile(QUICKSTART_DIR / "synthetic_osm.json", osm_dst)
        entry = LockInputEntry(
            provider="overpass_mock",
            dataset="OSM",
            release="mock",
            path="cache/osm_buildings_raw.json",
            sha256=sha256_file(osm_dst),
            retrieved_utc="2026-12-17T00:00:00+00:00",
            data_epoch=None,
            request_params={},
            query_hash="0" * 64,
            aoi_lonlat=(lon_min, lat_min, lon_max, lat_max),
            padding_m=50.0,
            tiles=[],
            resolved_urls=[],
            etags={},
            bytes_transferred=osm_dst.stat().st_size,
            schema_fingerprint="json",
            license="ODbL 1.0",
            attribution="OpenStreetMap contributors",
        )
        return osm_dst, entry

    monkeypatch.setattr("geo2cfd.fetch.orchestrator.fetch_overpass_buildings", _fake_overpass)

    cfg = ProjectConfig.from_yaml(yp)
    lock_payload = fetch_project_inputs(cfg)
    assert {"osm", "terrain", "water_polygons"}.issubset(set(lock_payload["inputs"].keys()))

    res = build_project(cfg, offline=True)
    rep = verify_artifact_directory(res.output_dir, level=VerificationLevel.FULL)
    assert rep.overall_acceptance == VerificationStatus.PASS, rep.to_dict()
    assert rep.assessments[AssessmentCategory.TERRAIN_SUITABILITY] == VerificationStatus.PASS


def test_f11_osm_silent_drops_and_boundary_slivers_audited() -> None:
    """F11: Missing-node ways, outline-only broken relations, degenerate inner rings, and clip slivers are audited."""
    spec, _, _ = build_domain_spec_from_lonlat(0.0, 0.0, 0.004, 0.004, acquisition_halo_m=50.0)
    elems = [
        # 1. Valid building way
        *_make_lonlat_rect_osm(0.001, 0.001, 0.0012, 0.0012, way_id=10, node_start=1, tags={"building": "yes", "height": "12"}),
        # 2. Standalone building way referencing missing node 999
        {"type": "way", "id": 11, "version": 1, "nodes": [1, 2, 999, 1], "tags": {"building": "yes", "height": "10"}},
        # 3. Outline-only type=building relation (0 parts) whose outline way is missing
        {
            "type": "relation",
            "id": 20,
            "version": 1,
            "tags": {"type": "building", "name": "MissingOutlineOnly"},
            "members": [{"type": "way", "ref": 888, "role": "outline"}],
        },
        # 4. Multipolygon with valid outer ring and degenerate zero-area inner ring (collinear points)
        {"type": "node", "id": 50, "lon": 0.0020, "lat": 0.0020},
        {"type": "node", "id": 51, "lon": 0.0023, "lat": 0.0020},
        {"type": "node", "id": 52, "lon": 0.0023, "lat": 0.0023},
        {"type": "node", "id": 53, "lon": 0.0020, "lat": 0.0023},
        {"type": "node", "id": 60, "lon": 0.0021, "lat": 0.0021},
        {"type": "node", "id": 61, "lon": 0.0022, "lat": 0.0021},
        {"type": "way", "id": 30, "version": 1, "nodes": [50, 51, 52, 53, 50]},
        {"type": "way", "id": 31, "version": 1, "nodes": [60, 61, 60, 60]},
        {
            "type": "relation",
            "id": 32,
            "version": 1,
            "tags": {"type": "multipolygon", "building": "yes", "height": "15"},
            "members": [
                {"type": "way", "ref": 30, "role": "outer"},
                {"type": "way", "ref": 31, "role": "inner"},
            ],
        },
    ]
    parsed = parse_osm_object_graph(elems, spec)
    assert parsed.stats["dropped_malformed_ways"] == 1
    assert any(d["osm_key"] == "way/11" for d in parsed.dropped_records)
    assert any(
        r["relation_id"] == "relation/20" and r["decision"] == "missing_outline_no_parts"
        for r in parsed.incomplete_relations
    )
    assert parsed.stats["multipolygon_degenerate_inner_rings"] >= 1

    # 5. Tiny boundary-clip residual (< 4 m^2) recorded in dropped_clip_slivers
    spec_clip = build_domain_spec_from_lonlat(
        0.0, 0.0, 0.004, 0.004, acquisition_halo_m=50.0, boundary_clip_policy="clip_to_delivered_inset"
    )[0]
    deliv = spec_clip.delivered_domain_local
    # Make delivered == requested so a polygon straddling deliv.xmax intersects req_box and leaves 0.75 * 2 = 1.5 m^2 < 4 m^2
    from dataclasses import replace as dc_replace
    spec_clip = dc_replace(spec_clip, requested_aoi_local=deliv)
    sliver_poly = box(deliv.xmax - 1.0, 0.0, deliv.xmax + 20.0, 2.0)
    rec = NormalizedBuildingRecord(src_id="sliver_b", source="osm", geom=sliver_poly, h_exact_m=10.0)
    res_rec = ResolvedBuildingRecord(
        record=rec,
        height_m=10.0,
        min_height_m=0.0,
        height_source_tier="Tier2_explicit_height",
        height_source_detail="explicit",
        height_supported=True,
    )
    dropped_slivers: list[dict] = []
    build_group_plans([res_rec], spec_clip, dropped_clip_slivers=dropped_slivers)
    assert len(dropped_slivers) == 1
    assert dropped_slivers[0]["src_id"] == "sliver_b"


def test_f12_vectorized_connected_shell_volumes_exact_and_fast(tmp_path: pathlib.Path) -> None:
    """F12: Vectorized O(N_tri) per-shell signed volume matches analytical volumes and catches 1 inverted shell fast."""
    n_boxes = 500
    tris_list = []
    expected_vols = []
    for i in range(n_boxes):
        x0 = float((i % 25) * 30.0)
        y0 = float((i // 25) * 30.0)
        w = 8.0 + (i % 5)
        h = 10.0 + (i % 7)
        t, _ = make_prism_mesh(x0, y0, x0 + w, y0 + 10.0, -4.0, h)
        vol = w * 10.0 * (h + 4.0)
        if i == 123:
            t = t[:, [0, 2, 1], :]  # Invert shell #123
            vol = -vol
        tris_list.append(t)
        expected_vols.append(vol)

    stl_path = tmp_path / "many_shells.stl"
    write_binary_stl(np.concatenate(tris_list, axis=0), stl_path)
    stl = read_binary_stl(stl_path)
    try:
        topo = reconstruct_mesh_topology(stl)
        t0 = time.perf_counter()
        n_shells, vols = compute_connected_shell_volumes(topo)
        elapsed = time.perf_counter() - t0
    finally:
        stl.close()

    assert n_shells == n_boxes
    assert int(np.sum(vols < 0.0)) == 1
    assert np.allclose(np.sort(vols), np.sort(np.asarray(expected_vols)), atol=1e-2)
    assert elapsed < 1.0, f"Vectorized shell volume computation took {elapsed:.2f}s (expected < 1.0s)"
