"""R5 adversarial tests: Tombstone anti-resurrection, 1:N/N:1 dedup, sparse adaptive CV, and offline build CLI."""
from __future__ import annotations

import json
import pathlib

from click.testing import CliRunner
import numpy as np
import pytest
from shapely.geometry import box

from geo2cfd.cli import main as cli_main
from geo2cfd.contracts.audit import AssessmentCategory, VerificationLevel, VerificationStatus
from geo2cfd.contracts.buildings import UndergroundState
from geo2cfd.fusion import deduplicate_sources_with_tombstones, fuse_building_heights, run_adaptive_spatial_cv
from geo2cfd.ingest.schema import NormalizedBuildingRecord
from geo2cfd.verify import verify_artifact_directory


def _rec(
    src_id: str,
    source: str,
    geom,
    *,
    osm_key: str | None = None,
    parent_id: str | None = None,
    is_part: bool = False,
    h_exact_m: float | None = None,
    levels: float | None = None,
    func_cls: str = "commercial",
    ug: UndergroundState = UndergroundState.ABOVE_GROUND,
) -> NormalizedBuildingRecord:
    return NormalizedBuildingRecord(
        src_id=src_id,
        source=source,
        geom=geom,
        osm_key=osm_key,
        parent_id=parent_id,
        is_part=is_part,
        h_exact_m=h_exact_m,
        levels=levels,
        func_cls=func_cls,
        underground_state=ug,
    )


def test_fusion_tombstone_anti_resurrection_and_1n_n1_dedup() -> None:
    """Fusion family (Astra §8): tombstone suppression, 1:N, N:1, and taller low-trust never overrides."""
    # Tombstone underground station at [0, 40] x [0, 40]
    tomb = _rec(
        "osm:way/10",
        "osm",
        box(0, 0, 40, 40),
        osm_key="way/10",
        ug=UndergroundState.UNDERGROUND_TOMBSTONE,
    )
    # Primary high-trust OSM buildings:
    # (A) 3 adjacent townhouses [100..130] x [0..20] -> covered by 1 merged low-trust Overture ML blob (1:N)
    osm_1n = [
        _rec("osm:way/101", "osm", box(100, 0, 110, 20), osm_key="way/101", h_exact_m=15.0),
        _rec("osm:way/102", "osm", box(110, 0, 120, 20), osm_key="way/102", h_exact_m=18.0),
        _rec("osm:way/103", "osm", box(120, 0, 130, 20), osm_key="way/103", h_exact_m=16.0),
    ]
    # (B) 1 large OSM building [200..240] x [0..40] with measured height 25 m -> overlapped by 2 small taller ML polygons (N:1)
    osm_big = _rec("osm:way/200", "osm", box(200, 0, 240, 40), osm_key="way/200", h_exact_m=25.0)
    # (C) Direct match with taller low-trust height 95 m vs OSM 30 m -> OSM 30 m MUST survive!
    osm_direct = _rec("osm:way/300", "osm", box(300, 0, 330, 30), osm_key="way/300", h_exact_m=30.0)

    # Secondary Overture ML records:
    sec_tomb_id = _rec("ov:t1", "overture_osm", box(0, 0, 40, 40), osm_key="way/10", h_exact_m=12.0)
    sec_tomb_iou = _rec("ov:t2", "overture_ml", box(1, 1, 39, 39), h_exact_m=14.0)  # No osm_key, high spatial IoU!
    sec_1n_blob = _rec("ov:blob", "overture_ml", box(100, 0, 130, 20), h_exact_m=80.0)
    sec_n1_a = _rec("ov:sub_a", "overture_ml", box(200, 0, 220, 40), h_exact_m=70.0)
    sec_n1_b = _rec("ov:sub_b", "overture_ml", box(220, 0, 240, 40), h_exact_m=75.0)
    sec_taller_direct = _rec("ov:tall", "overture_ml", box(300, 0, 330, 30), osm_key="way/300", h_exact_m=95.0)
    sec_genuine = _rec("ov:gen", "overture_ml", box(500, 0, 520, 20), h_exact_m=22.0)

    res = deduplicate_sources_with_tombstones(
        primary_buildings=osm_1n + [osm_big, osm_direct],
        primary_parts=[],
        secondary_buildings=[sec_tomb_id, sec_tomb_iou, sec_1n_blob, sec_n1_a, sec_n1_b, sec_taller_direct, sec_genuine],
        secondary_parts=[],
        tombstones=[tomb],
    )
    kept_ids = {r.src_id for r in res.kept_buildings}
    # Zero resurrected tombstones!
    assert "ov:t1" not in kept_ids
    assert "ov:t2" not in kept_ids
    assert res.stats["tombstone_suppressed_count"] == 2
    # 1:N and N:1 low-trust blobs superseded; genuine distant Overture building kept!
    assert "ov:blob" not in kept_ids
    assert "ov:sub_a" not in kept_ids
    assert "ov:sub_b" not in kept_ids
    assert "ov:tall" not in kept_ids
    assert "ov:gen" in kept_ids
    # OSM measured height 30 m NEVER overwritten by taller low-trust 95 m!
    by_id = {r.src_id: r for r in res.kept_buildings}
    assert by_id["osm:way/300"].h_exact_m == pytest.approx(30.0)


def test_sparse_data_and_ten_donors_in_1km_never_crashes_cv() -> None:
    """Astra audit §3.1 & §8 Sparse data family: 0 donors, 1 donor, 10 donors in 1 km, all-part dataset."""
    # 1. Astra reproduced defect: 10 donors inside a 1 km neighborhood MUST NOT raise ValueError!
    rng = np.random.default_rng(7)
    pts10 = rng.uniform(0.0, 1000.0, size=(10, 2))
    hs10 = rng.uniform(10.0, 40.0, size=10)
    as10 = rng.uniform(100.0, 500.0, size=10)
    cls10 = ["commercial"] * 10
    q10 = np.ones(10)
    par10 = [f"p{i}" for i in range(10)]
    cv10 = run_adaptive_spatial_cv(pts10, hs10, as10, cls10, q10, par10)
    assert cv10["status"] == "insufficient_data"
    assert cv10["reason"] == "sparse_donors"

    # 2. Zero donors + strict quarantine policy
    heightless = [_rec("b1", "osm", box(0, 0, 20, 20), h_exact_m=None)]
    r0 = fuse_building_heights(heightless, [], unresolved_policy="quarantine")
    assert r0.cv_audit["status"] == "insufficient_data"
    assert r0.cv_audit["reason"] == "zero_donors"
    assert len(r0.resolved) == 0
    assert len(r0.quarantined_unresolved) == 1

    # 3. Single donor
    r1 = fuse_building_heights(
        [_rec("b1", "osm", box(0, 0, 20, 20), h_exact_m=24.0), _rec("b2", "osm", box(50, 0, 70, 20))],
        [],
    )
    assert r1.cv_audit["status"] == "insufficient_data"
    assert r1.cv_audit["reason"] == "single_donor"
    assert len(r1.resolved) == 2

    # 4. All-part dataset: parts MUST be excluded from donor pool!
    parts_only = [
        _rec(f"p{i}", "osm_part", box(i * 30, 0, i * 30 + 20, 20), is_part=True, h_exact_m=50.0)
        for i in range(30)
    ]
    r_all_part = fuse_building_heights([], parts_only)
    assert r_all_part.stats["independent_donor_pool_size"] == 0
    assert r_all_part.cv_audit["status"] == "insufficient_data"
    assert r_all_part.cv_audit["reason"] == "all_part_dataset_zero_independent_donors"

    # 5. Sufficient donors across 2 km neighborhood -> adaptive spatial CV completes cleanly!
    bldgs_80 = [
        _rec(
            f"d{i}",
            "osm",
            box(float(x), float(y), float(x + 20), float(y + 20)),
            h_exact_m=float(12.0 + 0.01 * x),
        )
        for i, (x, y) in enumerate(rng.uniform(0.0, 2000.0, size=(80, 2)))
    ]
    bldgs_80.append(_rec("target_missing", "osm", box(900, 900, 920, 920), h_exact_m=None))
    r80 = fuse_building_heights(bldgs_80, [])
    assert r80.cv_audit["status"] == "completed"
    assert r80.cv_audit["label_cv_mae_m"] < 5.0


def test_offline_build_cli_end_to_end_and_independent_verify_full(tmp_path: pathlib.Path) -> None:
    """End-to-end R5 gate: YAML -> `geo2cfd build --offline` -> `geo2cfd verify --full` PASS."""
    # Create a tiny offline Overpass JSON around (-73.985, 40.755)
    osm_json = tmp_path / "osm_cached.json"
    elements = [
        {"type": "node", "id": 1, "lon": -73.9854, "lat": 40.7548},
        {"type": "node", "id": 2, "lon": -73.9850, "lat": 40.7548},
        {"type": "node", "id": 3, "lon": -73.9850, "lat": 40.7552},
        {"type": "node", "id": 4, "lon": -73.9854, "lat": 40.7552},
        {"type": "way", "id": 100, "version": 2, "nodes": [1, 2, 3, 4, 1], "tags": {"building": "commercial", "height": "120 ft", "name": "Midtown Demo"}},
        {"type": "node", "id": 11, "lon": -73.9845, "lat": 40.7548},
        {"type": "node", "id": 12, "lon": -73.9841, "lat": 40.7548},
        {"type": "node", "id": 13, "lon": -73.9841, "lat": 40.7552},
        {"type": "node", "id": 14, "lon": -73.9845, "lat": 40.7552},
        {"type": "way", "id": 101, "version": 1, "nodes": [11, 12, 13, 14, 11], "tags": {"building": "residential", "building:levels": "6"}},
    ]
    osm_json.write_text(json.dumps({"elements": elements}), encoding="utf-8")

    proj_yaml = tmp_path / "project.yaml"
    proj_yaml.write_text(
        "\n".join(
            [
                "name: midtown_unit_test",
                "profile: urban_explicit",
                "output_dir: out_scene",
                "aoi:",
                "  lon_min: -73.987",
                "  lat_min: 40.753",
                "  lon_max: -73.983",
                "  lat_max: 40.757",
                "terrain:",
                "  mode: flat",
                "  constant_elevation_m: 0.0",
                "  resolution_m: 30.0",
                "inputs:",
                "  osm_json: osm_cached.json",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    runner = CliRunner()
    res_build = runner.invoke(cli_main, ["build", str(proj_yaml), "--offline"])
    assert res_build.exit_code == 0, res_build.output
    summary = json.loads(res_build.output)
    assert summary["groups_built"] == 2
    assert summary["groups_quarantined"] == 0

    out_dir = tmp_path / "out_scene"
    report = verify_artifact_directory(out_dir, level=VerificationLevel.FULL, check_trimesh=True)
    assert report.assessments[AssessmentCategory.GEOMETRY_VALIDITY] == VerificationStatus.PASS
    assert report.assessments[AssessmentCategory.TERRAIN_SUITABILITY] == VerificationStatus.PASS
    assert report.assessments[AssessmentCategory.INPUT_COMPLETENESS] == VerificationStatus.PASS
    assert report.assessments[AssessmentCategory.MODELING_FIDELITY] == VerificationStatus.PASS
    assert (out_dir / "attribution_report.json").exists()
    assert (out_dir / "fusion_and_height_audit.json").exists()

    # `--no-offline` MUST be rejected to keep acquisition & computation decoupled!
    res_net = runner.invoke(cli_main, ["build", str(proj_yaml), "--no-offline"])
    assert res_net.exit_code != 0
