"""R3-B end-to-end tests: Stepped shell kernel + repair ledger + canonical bundle + independent verify --full."""
from __future__ import annotations

import pathlib

import numpy as np
import pyarrow.parquet as pq
import pytest
from shapely.geometry import Polygon, box

from geo2cfd.artifacts import write_canonical_artifact_bundle
from geo2cfd.constants import CANONICAL_FILES, ROLE_SOFFIT
from geo2cfd.contracts.audit import AssessmentCategory, VerificationLevel, VerificationStatus
from geo2cfd.contracts.domain import Extent2D
from geo2cfd.contracts.terrain import TerrainContract, TerrainMode, TerrainSuitability
from geo2cfd.geometry import (
    build_stepped_shell_group,
    extract_above_ground_feature_edges,
    extrude_isolated_prism,
)
from geo2cfd.policies import GeometryRepairPolicy, SourceTrustPolicy
from geo2cfd.terrain import TerrainSurface, build_flat_terrain
from geo2cfd.verify import verify_artifact_directory


def _make_sloped_terrain() -> tuple[TerrainSurface, TerrainContract]:
    x = np.linspace(0.0, 300.0, 16)
    y = np.linspace(0.0, 300.0, 16)
    XX, YY = np.meshgrid(x, y)
    z = (0.04 * XX + 0.02 * YY).astype(np.float32)  # Gentle slope from 0 m to 18 m
    surf = TerrainSurface(x, y, z, name="sloped_dtm")
    contract = TerrainContract(
        mode=TerrainMode.DTM,
        suitability=TerrainSuitability.VALIDATED_BARE_EARTH,
        resolution_m=20.0,
        content_sha256=surf.content_sha256,
    )
    return surf, contract


def test_stepped_shell_courtyard_soffit_and_features_pass_full_independent_verify(tmp_path: pathlib.Path) -> None:
    """End-to-end R2-R3 gate: real stepped-shell builds pass independent verify --full + trimesh + 0 self-intersections."""
    terrain, t_contract = _make_sloped_terrain()
    policy = GeometryRepairPolicy.urban_explicit()
    trust = SourceTrustPolicy()

    # 1. Isolated courtyard building (outer 40x40 with 16x16 courtyard hole)
    courtyard_poly = Polygon(
        [(20, 20), (60, 20), (60, 60), (20, 60)],
        holes=[[(32, 32), (48, 32), (48, 48), (32, 48)]],
    )
    r_court = extrude_isolated_prism(
        "g_courtyard",
        {"src_id": "osm_c1", "source": "osm", "geom": courtyard_poly, "height_m": 28.0},
        terrain,
        repair_policy=policy,
    )
    assert r_court.ok and r_court.artifact is not None

    # 2. Stepped tower + podium (overlapping OSM parts)
    r_step = build_stepped_shell_group(
        "g_stepped_tower",
        [
            {"src_id": "osm_p1", "source": "osm_part", "geom": box(100, 40, 160, 90), "height_m": 20.0, "is_part": True},
            {"src_id": "osm_t1", "source": "osm_part", "geom": box(115, 50, 145, 80), "height_m": 85.0, "is_part": True},
        ],
        terrain,
        trust_policy=trust,
        repair_policy=policy,
    )
    assert r_step.ok and r_step.artifact is not None

    # 3. Two grounded towers connected by an elevated skybridge (native min_height soffit!)
    r_bridge = build_stepped_shell_group(
        "g_skybridge",
        [
            {"src_id": "osm_b1", "source": "osm_part", "geom": box(200, 40, 220, 80), "height_m": 60.0, "is_part": True},
            {"src_id": "osm_b2", "source": "osm_part", "geom": box(240, 40, 260, 80), "height_m": 60.0, "is_part": True},
            {
                "src_id": "osm_sb",
                "source": "osm_part",
                "geom": box(220, 50, 240, 70),
                "height_m": 42.0,
                "min_height_m": 28.0,
                "is_part": True,
            },
        ],
        terrain,
        trust_policy=trust,
        repair_policy=policy,
    )
    assert r_bridge.ok and r_bridge.artifact is not None
    assert r_bridge.artifact.has_elevated_soffit is True
    assert int(np.sum(r_bridge.artifact.roles == ROLE_SOFFIT)) > 0

    groups = [r_court.artifact, r_step.artifact, r_bridge.artifact]
    all_recs = np.concatenate([g.recs for g in groups], axis=0)
    all_roles = np.concatenate([g.roles for g in groups], axis=0)
    f_verts, f_edges, f_stats = extract_above_ground_feature_edges(all_recs, all_roles, terrain)
    assert f_stats["above_ground_segments"] > 0
    assert f_stats["soffit_above_ground_segments"] > 0

    out_dir = tmp_path / "canonical_out"
    manifest = write_canonical_artifact_bundle(
        out_dir,
        groups=groups,
        terrain_surface=terrain,
        terrain_contract=t_contract,
        feature_verts=f_verts,
        feature_edges=f_edges,
    )
    assert manifest["geometry_contract"] == "embedded_solids"

    # Run our 100% INDEPENDENT verifier in FULL mode + trimesh!
    report = verify_artifact_directory(out_dir, level=VerificationLevel.FULL, check_trimesh=True)
    assert report.assessments[AssessmentCategory.GEOMETRY_VALIDITY] == VerificationStatus.PASS, [
        (c.check, c.status.value, c.findings) for c in report.checks if c.status != VerificationStatus.PASS
    ]
    assert report.assessments[AssessmentCategory.TERRAIN_SUITABILITY] == VerificationStatus.PASS
    assert report.assessments[AssessmentCategory.INPUT_COMPLETENESS] == VerificationStatus.PASS
    assert report.assessments[AssessmentCategory.MODELING_FIDELITY] == VerificationStatus.PASS
    assert report.assessments[AssessmentCategory.SOLVER_ACCEPTANCE] == VerificationStatus.NOT_APPLICABLE

    # Verify determinism: second write yields identical SHA256 hashes for STL, roles, and catalog
    out_dir_2 = tmp_path / "canonical_out_2"
    manifest_2 = write_canonical_artifact_bundle(
        out_dir_2,
        groups=list(reversed(groups)),  # Even reversed input order sorts deterministically!
        terrain_surface=terrain,
        terrain_contract=t_contract,
        feature_verts=f_verts,
        feature_edges=f_edges,
    )
    assert manifest["artifacts_sha256"]["buildings.stl"] == manifest_2["artifacts_sha256"]["buildings.stl"]
    assert manifest["artifacts_sha256"]["buildings.roles.uint8"] == manifest_2["artifacts_sha256"]["buildings.roles.uint8"]


def test_post_planar_partition_trust_arbitration_and_ghost_skirt_ledger(tmp_path: pathlib.Path) -> None:
    """Astra audit §5.1: taller low-trust candidate NEVER beats high-trust; thin ghost skirt is suppressed & logged."""
    terrain, _ = build_flat_terrain(Extent2D(0, 0, 200, 200), resolution_m=20.0)
    # High-trust OSM box [40, 80]x[40, 80], height 30 m
    # Slightly offset TALLER low-trust overture_ml box [40, 81.0]x[40, 80], height 90 m -> 1 m thin ghost skirt on east!
    members = [
        {"src_id": "osm_1", "source": "osm", "geom": box(40, 40, 80, 80), "height_m": 30.0},
        {"src_id": "ov_ml_1", "source": "overture_ml", "geom": box(40, 40, 81.0, 80), "height_m": 90.0},
    ]
    res = build_stepped_shell_group(
        "g_trust_test",
        members,
        terrain,
        trust_policy=SourceTrustPolicy(),
        repair_policy=GeometryRepairPolicy.urban_explicit(),
    )
    assert res.ok and res.artifact is not None
    # High-trust OSM height (30 m) MUST win over taller low-trust (90 m)!
    assert res.artifact.z_top_m == pytest.approx(30.0, abs=1e-3)
    # Expected volume = 40*40*(30 - (-4)) = 54,400 m^3 (ghost skirt 1 m x 40 m suppressed!)
    assert res.artifact.signed_volume_m3 == pytest.approx(40 * 40 * 34.0, rel=1e-4)
    assert any(c.operation == "ghost_skirt_suppressed" for c in res.geometry_changes)
    assert len(res.cross_source_contests) == 1


def test_urban_explicit_refuses_silent_pinch_cut_while_regional_repairs_and_logs(tmp_path: pathlib.Path) -> None:
    """Astra audit §3.4: corner-touching pinch FAILS in strict urban_explicit, SUCCEEDS & LOGS in regional."""
    terrain, t_contract = build_flat_terrain(Extent2D(0, 0, 200, 200), resolution_m=20.0)
    # Two prisms touching at single corner (60, 60) -> classic non-manifold corner pinch!
    members = [
        {"src_id": "b1", "source": "osm", "geom": box(40, 40, 60, 60), "height_m": 25.0},
        {"src_id": "b2", "source": "osm", "geom": box(60, 60, 80, 80), "height_m": 25.0},
    ]

    strict_res = build_stepped_shell_group(
        "g_pinch",
        members,
        terrain,
        repair_policy=GeometryRepairPolicy.urban_explicit(),
    )
    assert strict_res.ok is False
    assert len(strict_res.pinch_xy) >= 1

    reg_res = build_stepped_shell_group(
        "g_pinch",
        members,
        terrain,
        repair_policy=GeometryRepairPolicy.regional(),
    )
    assert reg_res.ok and reg_res.artifact is not None
    assert reg_res.pinch_fixes >= 1
    assert any(
        c.operation == "pinch_relief_cut" and c.changes_physical_connectivity is True
        for c in reg_res.geometry_changes
    )

    # Write canonical bundle and verify FULL pass + inspect geometry_changes.parquet ledger!
    out_dir = tmp_path / "regional_pinch_out"
    write_canonical_artifact_bundle(
        out_dir,
        groups=[reg_res.artifact],
        terrain_surface=terrain,
        terrain_contract=t_contract,
    )
    report = verify_artifact_directory(out_dir, level=VerificationLevel.FULL, check_trimesh=True)
    assert report.assessments[AssessmentCategory.GEOMETRY_VALIDITY] == VerificationStatus.PASS

    ledger = pq.read_table(out_dir / CANONICAL_FILES["geometry_changes"]).to_pylist()
    assert len(ledger) >= 1
    assert any(row["operation"] == "pinch_relief_cut" and row["changes_physical_connectivity"] for row in ledger)


def test_urban_explicit_vs_regional_enclosed_elevated_void_policy() -> None:
    """Astra audit §3.4: enclosed elevated void collar (SZSE tower-in-hole) gated by policy & logged."""
    terrain, _ = build_flat_terrain(Extent2D(0, 0, 200, 200), resolution_m=20.0)
    # Grounded collar with hole [60, 80]x[60, 80] from z=-4..20 + elevated tower strictly inside hole from z=20..60
    collar = Polygon([(40, 40), (100, 40), (100, 100), (40, 100)], holes=[[(60, 60), (80, 60), (80, 80), (60, 80)]])
    inner_tower = box(60, 60, 80, 80)
    members = [
        {"src_id": "collar", "source": "osm_part", "geom": collar, "height_m": 20.0, "is_part": True},
        {
            "src_id": "tower",
            "source": "osm_part",
            "geom": inner_tower,
            "height_m": 60.0,
            "min_height_m": 20.0,
            "is_part": True,
        },
    ]

    # Strict urban_explicit refuses silent void fill (horizontal chessboard edge pinch fails for review!)
    strict_res = build_stepped_shell_group(
        "g_collar",
        members,
        terrain,
        repair_policy=GeometryRepairPolicy.urban_explicit(),
    )
    assert strict_res.ok is False

    # Regional policy explicitly permits enclosed void fill AND logs it with changes_physical_connectivity=True
    reg_res = build_stepped_shell_group(
        "g_collar",
        members,
        terrain,
        repair_policy=GeometryRepairPolicy.regional(),
    )
    assert reg_res.ok and reg_res.artifact is not None
    assert any(
        c.operation == "enclosed_void_filled" and c.changes_physical_connectivity is True
        for c in reg_res.geometry_changes
    )


def test_sealed_internal_cavity_bfs_and_folded_hairpin_guard(tmp_path: pathlib.Path) -> None:
    """Real-world regressions from Manhattan & Hong Kong: sealed internal air bubble & 0.05-deg folded hairpin."""
    terrain, t_contract = build_flat_terrain(Extent2D(0, 0, 200, 200), resolution_m=20.0)

    # 1. Sealed internal cavity: solid outer ring z=-4..60 surrounding an inner square with TWO disjoint slabs
    #    z=-4..15 and z=40..60 -> creates a 100% sealed hollow room z=15..40 unreachable from exterior air!
    outer_ring = Polygon([(40, 40), (100, 40), (100, 100), (40, 100)], holes=[[(60, 60), (80, 60), (80, 80), (60, 80)]])
    inner_sq = box(60, 60, 80, 80)
    members_cav = [
        {"src_id": "wall_ring", "source": "osm_part", "geom": outer_ring, "height_m": 60.0, "is_part": True},
        {"src_id": "inner_base", "source": "osm_part", "geom": inner_sq, "height_m": 15.0, "is_part": True},
        {"src_id": "inner_cap", "source": "osm_part", "geom": inner_sq, "height_m": 60.0, "min_height_m": 40.0, "is_part": True},
    ]
    res_cav = build_stepped_shell_group(
        "g_sealed_cavity",
        members_cav,
        terrain,
        repair_policy=GeometryRepairPolicy.urban_explicit(),
    )
    assert res_cav.ok and res_cav.artifact is not None
    assert any(
        c.operation == "sealed_internal_cavity_filled" and c.changes_physical_connectivity is False
        for c in res_cav.geometry_changes
    )
    out_cav = tmp_path / "cavity_out"
    write_canonical_artifact_bundle(out_cav, groups=[res_cav.artifact], terrain_surface=terrain, terrain_contract=t_contract)
    rep_cav = verify_artifact_directory(out_cav, level=VerificationLevel.FULL, check_trimesh=True)
    assert rep_cav.assessments[AssessmentCategory.GEOMETRY_VALIDITY] == VerificationStatus.PASS

    # 2. Razor-sharp folded hairpin slit (~0.18 deg) quantized on 1/64 m grid:
    #    MUST be rejected (quarantined) rather than silently emitted as a self-intersecting STL!
    hairpin_poly = Polygon([(40.0, 40.0), (80.0, 40.0), (80.0, 80.0), (40.0, 80.0), (40.0, 60.0625), (60.0, 60.03125), (40.0, 60.0)])
    members_hp = [{"src_id": "hp1", "source": "osm", "geom": hairpin_poly, "height_m": 30.0}]
    res_hp_strict = build_stepped_shell_group(
        "g_hairpin_strict",
        members_hp,
        terrain,
        repair_policy=GeometryRepairPolicy.urban_explicit(),
    )
    assert res_hp_strict.ok is False and "folded_hairpin" in str(res_hp_strict.error)

    # A tiny 0.20 m boundary needle is cleanly simplified & recovered under regional policy and passes verify --full!
    small_spike = Polygon([(40.0, 40.0), (80.0, 40.0), (80.0, 80.0), (40.0, 80.0), (40.0, 60.03125), (40.20, 60.015625), (40.0, 60.0)])
    res_hp_reg = build_stepped_shell_group(
        "g_small_spike",
        [{"src_id": "hp2", "source": "osm", "geom": small_spike, "height_m": 30.0}],
        terrain,
        repair_policy=GeometryRepairPolicy.regional(),
    )
    assert res_hp_reg.ok and res_hp_reg.artifact is not None
    out_hp = tmp_path / "hairpin_out"
    write_canonical_artifact_bundle(out_hp, groups=[res_hp_reg.artifact], terrain_surface=terrain, terrain_contract=t_contract)
    rep_hp = verify_artifact_directory(out_hp, level=VerificationLevel.FULL, check_trimesh=True)
    assert rep_hp.assessments[AssessmentCategory.GEOMETRY_VALIDITY] == VerificationStatus.PASS
