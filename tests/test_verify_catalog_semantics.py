"""Adversarial unit tests for catalog byte spans, role sidecar, status machine, regional inventory, and CLI."""
from __future__ import annotations

import json
import pathlib

from click.testing import CliRunner
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from shapely.geometry import box

from geo2cfd.cli import main as cli_main
from geo2cfd.constants import CANONICAL_FILES, ROLE_FACADE, ROLE_FOUNDATION_BOTTOM, ROLE_SOFFIT
from geo2cfd.contracts.audit import AssessmentCategory, VerificationLevel, VerificationStatus
from geo2cfd.verify.catalog import verify_regional_disjoint_inventory
from geo2cfd.verify.runner import verify_artifact_directory
from tests.fixtures.synthetic import (
    make_prism_mesh,
    make_stepped_tower_mesh,
    write_binary_stl,
    write_canonical_artifact_dir,
)


def _build_valid_scene(out_dir: pathlib.Path, manifest_overrides: dict | None = None) -> pathlib.Path:
    x = np.linspace(0.0, 200.0, 11)
    y = np.linspace(0.0, 200.0, 11)
    z = np.zeros((11, 11))

    t1, r1 = make_prism_mesh(20, 20, 40, 40, -4.0, 26.0)
    t2, r2 = make_stepped_tower_mesh(80, 20, 120, 60, 90, 30, 110, 50, -4.0, 16.0, 56.0)
    t3, r3 = make_prism_mesh(140, 20, 160, 40, 10.0, 25.0, bottom_role=int(ROLE_SOFFIT))

    groups = [
        {
            "group_id": "g_prism",
            "tris": t1,
            "roles": r1,
            "expected_volume_m3": 20 * 20 * 30.0,
            "ground_reference_m": 0.0,
            "embedding_target_m": 4.0,
            "z_bot_m": -4.0,
            "footprint_poly": box(20, 20, 40, 40),
            "planar_evidence": [{"area_m2": 400.0, "intervals": [[-4.0, 26.0]]}],
        },
        {
            "group_id": "g_stepped",
            "tris": t2,
            "roles": r2,
            "expected_volume_m3": 1600 * 20.0 + 400 * 40.0,
            "ground_reference_m": 0.0,
            "embedding_target_m": 4.0,
            "z_bot_m": -4.0,
            "footprint_poly": box(80, 20, 120, 60),
            "planar_evidence": [
                {"area_m2": 1200.0, "intervals": [[-4.0, 16.0]]},
                {"area_m2": 400.0, "intervals": [[-4.0, 56.0]]},
            ],
        },
        {
            "group_id": "g_soffit",
            "tris": t3,
            "roles": r3,
            "expected_volume_m3": 20 * 20 * 15.0,
            "ground_reference_m": 0.0,
            "embedding_target_m": 4.0,
            "z_bot_m": 10.0,
            "has_elevated_soffit": True,
            "footprint_poly": box(140, 20, 160, 40),
            "planar_evidence": [{"area_m2": 400.0, "intervals": [[10.0, 25.0]]}],
        },
    ]

    features = [
        ((20.0, 20.0, 26.0), (40.0, 20.0, 26.0)),
        ((90.0, 30.0, 56.0), (110.0, 30.0, 56.0)),
        ((140.0, 20.0, 10.0), (160.0, 20.0, 10.0)),
    ]
    return write_canonical_artifact_dir(
        out_dir,
        groups=groups,
        terrain_x=x,
        terrain_y=y,
        terrain_z=z,
        features=features,
        manifest_overrides=manifest_overrides,
    )


def test_full_verification_passes_on_valid_canonical_bundle(tmp_path: pathlib.Path) -> None:
    out_dir = _build_valid_scene(tmp_path / "valid_scene")
    report = verify_artifact_directory(out_dir, level=VerificationLevel.FULL, check_trimesh=True)

    assert report.assessments[AssessmentCategory.GEOMETRY_VALIDITY] == VerificationStatus.PASS
    assert report.assessments[AssessmentCategory.TERRAIN_SUITABILITY] == VerificationStatus.PASS
    assert report.assessments[AssessmentCategory.INPUT_COMPLETENESS] == VerificationStatus.PASS
    assert report.assessments[AssessmentCategory.MODELING_FIDELITY] == VerificationStatus.PASS
    # Never falsely claim solver certification without solver evidence!
    assert report.assessments[AssessmentCategory.SOLVER_ACCEPTANCE] == VerificationStatus.NOT_APPLICABLE

    for chk in report.checks:
        if chk.category == AssessmentCategory.GEOMETRY_VALIDITY and chk.required_for_full:
            assert chk.status == VerificationStatus.PASS, (chk.check, chk.findings)
            assert chk.coverage.sampling is False


def test_dsm_manifest_separates_geometry_validity_from_terrain_suitability(tmp_path: pathlib.Path) -> None:
    """Astra audit §1.1 & §6.3: geometrically perfect buildings on DSM -> geometry PASS, terrain INCONCLUSIVE."""
    out_dir = _build_valid_scene(
        tmp_path / "dsm_scene",
        manifest_overrides={
            "terrain": {
                "mode": "dsm",
                "suitability": "unvalidated",
                "experimental_dsm_override": True,
            }
        },
    )
    report = verify_artifact_directory(out_dir, level=VerificationLevel.FULL)
    assert report.assessments[AssessmentCategory.GEOMETRY_VALIDITY] == VerificationStatus.PASS
    assert report.assessments[AssessmentCategory.TERRAIN_SUITABILITY] == VerificationStatus.INCONCLUSIVE


def test_corruption_reordered_catalog_invalid_roles_and_missing_catalog(tmp_path: pathlib.Path) -> None:
    """Corruption family: reordered catalog SHA mismatch, invalid role sidecar, and missing catalog blocks full pass."""
    # 1. Reordered catalog hashes (swap triangle_sha256 between row 0 and row 1)
    d1 = _build_valid_scene(tmp_path / "reordered_cat")
    cat_p = d1 / CANONICAL_FILES["buildings_catalog"]
    rows = pq.read_table(cat_p).to_pylist()
    rows[0]["triangle_sha256"], rows[1]["triangle_sha256"] = rows[1]["triangle_sha256"], rows[0]["triangle_sha256"]
    pq.write_table(pa.Table.from_pylist(rows), cat_p)

    r1 = verify_artifact_directory(d1, level=VerificationLevel.FULL)
    assert r1.assessments[AssessmentCategory.GEOMETRY_VALIDITY] == VerificationStatus.FAIL
    c1 = r1.get_check("buildings_catalog_byte_spans_and_volumes")
    assert c1 is not None and c1.metrics["sha256_mismatches"] == 2

    # 2. Falsified expected_volume_m3 caught by byte-integrated STL volume
    d2 = _build_valid_scene(tmp_path / "bad_vol")
    cat_p2 = d2 / CANONICAL_FILES["buildings_catalog"]
    rows2 = pq.read_table(cat_p2).to_pylist()
    rows2[0]["expected_volume_m3"] = 999999.0
    pq.write_table(pa.Table.from_pylist(rows2), cat_p2)
    r2 = verify_artifact_directory(d2, level=VerificationLevel.FULL)
    assert r2.assessments[AssessmentCategory.GEOMETRY_VALIDITY] == VerificationStatus.FAIL
    c2 = r2.get_check("buildings_catalog_byte_spans_and_volumes")
    assert c2 is not None and c2.metrics["per_group_volume_mismatches"] == 1

    # 3. Invalid role sidecar code (value 99) AND wrong role normal (tagging roof as facade)
    d3 = _build_valid_scene(tmp_path / "bad_roles")
    rp = d3 / CANONICAL_FILES["buildings_roles"]
    arr = bytearray(rp.read_bytes())
    arr[0] = 99
    arr[2] = int(ROLE_FACADE)  # triangle 2 is a roof (+z normal)
    rp.write_bytes(bytes(arr))
    r3 = verify_artifact_directory(d3, level=VerificationLevel.FULL)
    assert r3.assessments[AssessmentCategory.GEOMETRY_VALIDITY] == VerificationStatus.FAIL
    c3 = r3.get_check("buildings_role_sidecar")
    assert c3 is not None and c3.metrics["invalid_role_codes"] == 1
    assert c3.metrics["normal_role_mismatches"] >= 1

    # 4. Missing catalog prevents FULL pass!
    d4 = _build_valid_scene(tmp_path / "missing_cat")
    (d4 / CANONICAL_FILES["buildings_catalog"]).unlink()
    r4 = verify_artifact_directory(d4, level=VerificationLevel.FULL)
    assert r4.assessments[AssessmentCategory.GEOMETRY_VALIDITY] == VerificationStatus.FAIL
    assert r4.assessments[AssessmentCategory.INPUT_COMPLETENESS] == VerificationStatus.FAIL

    # 5. Disabled required self-intersection check in FULL mode -> INCONCLUSIVE (never PASS!)
    d5 = _build_valid_scene(tmp_path / "skipped_si")
    r5 = verify_artifact_directory(d5, level=VerificationLevel.FULL, check_self_intersection=False)
    assert r5.assessments[AssessmentCategory.GEOMETRY_VALIDITY] == VerificationStatus.INCONCLUSIVE


def test_regional_disjoint_inventory_verification(tmp_path: pathlib.Path) -> None:
    """Regional family: disjoint partition, byte-exact retained STL, perimeter clearance, zero-removed residual."""
    t1, _ = make_prism_mesh(300, 300, 320, 320, -4, 40)
    t2, _ = make_prism_mesh(50, 50, 70, 70, -4, 20)  # Near perimeter (x=50 < 200 m clearance)

    full_stl = tmp_path / "full.stl"
    ret_stl = tmp_path / "retained.stl"
    recs_full, _ = write_binary_stl(np.concatenate([t1, t2], axis=0), full_stl)
    write_binary_stl(t1, ret_stl)

    full_cat = tmp_path / "full_cat.parquet"
    ret_cat = tmp_path / "ret_cat.parquet"
    rem_cat = tmp_path / "rem_cat.parquet"
    tiles_pq = tmp_path / "tiles.parquet"

    pq.write_table(
        pa.Table.from_pylist(
            [
                {"group_id": "g1", "triangle_start": 0, "triangle_count": len(t1)},
                {"group_id": "g2", "triangle_start": len(t1), "triangle_count": len(t2)},
            ]
        ),
        full_cat,
    )
    pq.write_table(pa.Table.from_pylist([{"group_id": "g1", "triangle_start": 0, "triangle_count": len(t1)}]), ret_cat)
    pq.write_table(pa.Table.from_pylist([{"group_id": "g2"}]), rem_cat)
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "tile_id": "t_0_0",
                    "tx_idx": 0,
                    "ty_idx": 0,
                    "cx_local_m": 250.0,
                    "cy_local_m": 500.0,
                    "tile_area_m2": 500000.0,
                    "water_frac": 0.0,
                    "unknown_frac": 0.0,
                    "n_kept_groups": 1,
                    "n_removed_groups": 0,
                    "area_removed_m2": 0.0,
                    "volume_removed_m3": 0.0,
                    "lambda_p_removed": 0.0,
                    "lambda_f_removed_iso": 0.0,
                    "h_removed_mean_m": 0.0,
                    "z0_building_raw_m": 0.0,
                    "z0_macdonald_raw_m": 0.03,
                    "z0_policy_capped_m": 0.03,
                    "d_residual_diag_m": 0.0,
                },
                {
                    "tile_id": "t_1_0",
                    "tx_idx": 1,
                    "ty_idx": 0,
                    "cx_local_m": 750.0,
                    "cy_local_m": 500.0,
                    "tile_area_m2": 500000.0,
                    "water_frac": 0.0,
                    "unknown_frac": 0.0,
                    "n_kept_groups": 0,
                    "n_removed_groups": 1,
                    "area_removed_m2": 400.0,
                    "volume_removed_m3": 8000.0,
                    "lambda_p_removed": 0.0008,
                    "lambda_f_removed_iso": 0.0008,
                    "h_removed_mean_m": 20.0,
                    "z0_building_raw_m": 0.45,
                    "z0_macdonald_raw_m": 0.45,
                    "z0_policy_capped_m": 0.45,
                    "d_residual_diag_m": 2.5,
                },
            ]
        ),
        tiles_pq,
    )

    ok_res = verify_regional_disjoint_inventory(
        full_stl,
        full_cat,
        ret_stl,
        ret_cat,
        rem_cat,
        residual_tiles_path=tiles_pq,
        perimeter_clearance_m=200.0,
        domain_bounds_xy=(0.0, 0.0, 1000.0, 1000.0),
    )
    assert ok_res.status == VerificationStatus.PASS, ok_res.findings

    # Double-counting attack: put g1 into BOTH retained and removed!
    rem_dup = tmp_path / "rem_dup.parquet"
    pq.write_table(pa.Table.from_pylist([{"group_id": "g1"}, {"group_id": "g2"}]), rem_dup)
    dup_res = verify_regional_disjoint_inventory(full_stl, full_cat, ret_stl, ret_cat, rem_dup)
    assert dup_res.status == VerificationStatus.FAIL
    assert dup_res.metrics["overlap_groups"] == 1

    # Perimeter conflict attack: retain g2 inside the 200 m perimeter band
    ret_perim_stl = tmp_path / "ret_perim.stl"
    write_binary_stl(np.concatenate([t1, t2], axis=0), ret_perim_stl)
    ret_perim_cat = tmp_path / "ret_perim_cat.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"group_id": "g1", "triangle_start": 0, "triangle_count": len(t1)},
                {"group_id": "g2", "triangle_start": len(t1), "triangle_count": len(t2)},
            ]
        ),
        ret_perim_cat,
    )
    rem_empty = tmp_path / "rem_empty.parquet"
    pq.write_table(pa.table({"group_id": pa.array([], type=pa.string())}), rem_empty)
    perim_res = verify_regional_disjoint_inventory(
        full_stl,
        full_cat,
        ret_perim_stl,
        ret_perim_cat,
        rem_empty,
        perimeter_clearance_m=200.0,
        domain_bounds_xy=(0.0, 0.0, 1000.0, 1000.0),
    )
    assert perim_res.status == VerificationStatus.FAIL
    assert perim_res.metrics["perimeter_clearance_violations"] > 0


def test_cli_verify_full_and_quick(tmp_path: pathlib.Path) -> None:
    out_dir = _build_valid_scene(tmp_path / "cli_scene")
    out_json = tmp_path / "report.json"

    runner = CliRunner()
    res_full = runner.invoke(cli_main, ["verify", str(out_dir), "--full", "--out", str(out_json)])
    assert res_full.exit_code == 0, res_full.output
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["assessments"]["geometry_validity"] == "PASS"

    # Corrupt a required file and verify CLI exits non-zero
    (out_dir / CANONICAL_FILES["buildings_roles"]).unlink()
    res_fail = runner.invoke(cli_main, ["verify", str(out_dir), "--full"])
    assert res_fail.exit_code != 0
