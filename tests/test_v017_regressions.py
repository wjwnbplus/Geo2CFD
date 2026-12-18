"""v0.1.7 offline regressions. Rehash mutations so the semantic checks must catch them."""
from dataclasses import replace
from decimal import Decimal
import hashlib
from itertools import permutations
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import rasterio
from shapely.geometry import box

from geo2cfd.config import ProjectConfig, ConfigValidationError
from geo2cfd.constants import STL_DTYPE
from geo2cfd.contracts.audit import VerificationStatus
from geo2cfd.contracts.buildings import UndergroundState
from geo2cfd.contracts.terrain import TerrainMode
from geo2cfd.fetch.orchestrator import fetch_project_inputs
from geo2cfd.fetch.overpass import fetch_overpass_buildings, OverpassFetchError
from geo2cfd.fetch.overture import _is_parquet_asset, discover_overture_stac_assets
from geo2cfd.fusion.dedup import deduplicate_sources_with_tombstones
from geo2cfd.fusion.heights import run_adaptive_spatial_cv
from geo2cfd.geometry.stepped_shell import build_stepped_shell_group, extrude_isolated_prism
from geo2cfd.ingest.osm_graph import merge_osm_element_snapshots, merge_two_osm_elements
from geo2cfd.ingest.overture import load_overture_parquet
from geo2cfd.ingest.schema import NormalizedBuildingRecord, classify_underground_overture
from geo2cfd.ingest.units import parse_height_m
from geo2cfd.pipeline import build_project, LockfileVerificationError, _load_and_verify_lockfile, _resolve_input_path
from geo2cfd.policies.crs import build_domain_spec_from_lonlat
from geo2cfd.policies.repair import GeometryRepairPolicy, DeclaredIntervalStatus
from geo2cfd.terrain.builder import build_terrain_from_raster, TerrainGuardrailError
from geo2cfd.terrain.surface import TerrainSurface, make_exact_affine_grid
from geo2cfd.verify.grounding import verify_building_grounding
from geo2cfd.verify.runner import verify_artifact_directory
from geo2cfd.verify.terrain import DeliveredTerrainMesh
from tests.fixtures.synthetic import make_prism_mesh

AOI = (0., 0., .004, .004)
QUICK = Path(__file__).resolve().parents[1] / "examples" / "synthetic_quickstart"


def project(root, text):
    path = root / "case.yaml"
    path.write_text(text, encoding="utf-8")
    return ProjectConfig.from_yaml(path)


def way(i, tags, x=.001, size=.0004):
    coords = box(x, .001, x + size, .001 + size).exterior.coords
    return dict(type="way", id=i, tags=tags, geometry=[dict(lon=a, lat=b) for a, b in coords])


def scene(tmp_path, elements):
    (tmp_path / "osm.json").write_text(json.dumps(dict(elements=elements)), encoding="utf-8")
    cfg = project(tmp_path, "aoi: {lon_max: 0.004, lat_max: 0.004}\ninputs: {osm_json: osm.json}")
    out = build_project(cfg).output_dir
    ids = set(pq.read_table(out / "building_members.parquet")["src_id"].to_pylist())
    audit = json.loads((out / "fusion_and_height_audit.json").read_text(encoding="utf-8"))
    qa = json.loads((out / "quarantine_audit.json").read_text(encoding="utf-8"))
    return ids, audit, qa


@pytest.mark.parametrize("peak,violations", [(3.04, 0), (3.06, 2)])
def test_p0_01_physical_vs_engineering_clearance(peak, violations):
    tris, roles = make_prism_mesh(0, 0, 10, 10, -4, 3)
    records = np.zeros(len(tris), dtype=STL_DTYPE)
    records["vertices"] = tris
    stl = SimpleNamespace(records=records, n_triangles=len(records))
    terrain = DeliveredTerrainMesh(np.array([
        [[0, 0, 0], [10, 0, 0], [10, 10, peak]],
        [[0, 0, 0], [10, 10, peak], [0, 10, 0]],
    ], dtype=float))
    check = verify_building_grounding(stl, terrain, roles=roles)
    assert check.metrics["physical_piercing_roof_triangles"] == 2
    assert check.metrics["worst_physical_roof_pierce_m"] == pytest.approx(peak - 3)
    assert check.metrics["min_roof_clearance_above_terrain_m"] == pytest.approx(3 - peak)
    assert check.metrics["terrain_piercing_roof_triangles"] == violations
    assert check.metrics["worst_roof_pierce_m"] == pytest.approx(peak - 3 if violations else 0)
    assert check.tolerances["roof_pierce_tol_m"] == 0.05
    assert check.status == (VerificationStatus.FAIL if violations else VerificationStatus.PASS)


def test_p0_02_preflight_and_unique_temp(tmp_path, monkeypatch):
    monkeypatch.setattr("requests.sessions.Session.request", lambda *a, **kw: pytest.fail("network"))
    original = tmp_path / "source.json"
    original.write_bytes(b'{"elements":[]}')
    cfg = project(tmp_path, "inputs: {osm_json: source.json}\nfetch: {overpass_enabled: false}")
    alias = tmp_path / "alias.json"
    alias.hardlink_to(original)
    for path in [original, alias, tmp_path / "case.yaml"]:
        with pytest.raises(ValueError, match="conflict"):
            fetch_project_inputs(cfg, lock_path_override=path)
        assert not (tmp_path / "cache").exists()
    assert original.read_bytes() == b'{"elements":[]}'
    remote = replace(cfg, fetch=replace(cfg.fetch, overpass_enabled=True),
                     inputs=replace(cfg.inputs, osm_json="cache/osm_buildings_raw.json"))
    with pytest.raises(ValueError, match="conflict"):
        fetch_project_inputs(remote)
    assert not (tmp_path / "cache").exists()
    old_temp = tmp_path / "inputs.lock.tmp"
    old_temp.write_bytes(b"owned")
    fetch_project_inputs(cfg)
    assert old_temp.read_bytes() == b"owned"


def test_p1_03_07_p2_19_isolated_member_quarantine(tmp_path):
    ids, audit, qa = scene(tmp_path, [
        way(1, dict(building="yes", height=30)),
        way(2, {"building:part": "yes", "height": 5.4, "min_height": 5}),
        way(3, {"building": "yes", "height": 2, "building:levels": 10}, .002),
        way(4, dict(building="yes", height="NaN"), .0025),
        way(5, dict(building="yes", height="inf"), .003),
    ])
    assert ids == {"osm:way/1"}
    groups = {g["src_ids"][0]: g for g in qa["quarantined_groups"]}
    assert set(groups) == {"osm_part:way/2", "osm:way/3", "osm:way/4", "osm:way/5"}
    assert groups["osm:way/3"]["max_height_m"] == 2
    assert "levels_conflict" in groups["osm:way/3"]["error"]
    stats = audit["height_stats"]
    assert (stats["resolved_count"], stats["quarantined_unresolved_count"]) == (1, 4)
    assert stats["tier_counts"]["Invalid_numeric_quarantined"] == 2
    assert stats["tier_counts"]["Thin_elevated_quarantined"] == 1


@pytest.mark.parametrize("x,restored", [(.00405, True), (-.000149, True), (.0037, False)])
def test_p1_04_domain_eligible_part(tmp_path, x, restored):
    ids, audit, _ = scene(tmp_path, [
        way(1, dict(building="yes", height=30), -.00015 if x < 0 else .0036, .0006),
        way(2, {"building:part": "yes", "height": 10}, x, .00015),
        dict(type="relation", id=30, tags={"type": "building"}, members=[
            dict(type="way", ref=1, role="outline"), dict(type="way", ref=2, role="part"),
        ]),
    ])
    assert ids == ({"osm:way/1"} if restored else {"osm_part:way/2"})
    assert audit["dedup_stats"]["deferred_outlines_restored"] == int(restored)
    if not restored:
        assert audit["suppressed_outlines_sample"][0]["coverage"] == pytest.approx(1 / 16, abs=1e-4)


@pytest.mark.parametrize("policy", [GeometryRepairPolicy.urban_explicit(), GeometryRepairPolicy.regional()])
def test_p1_05_protect_air_gap(policy):
    terrain = TerrainSurface(np.arange(31), np.arange(31), np.zeros((31, 31)))
    def layer(i, x, top, bot=0):
        return dict(src_id=str(i), source="osm_part", is_part=True, height_m=top,
                    min_height_m=bot, geom=box(x, 5, x + 10, 15))
    layers = [layer(1, 5, 10), layer(2, 5, 14, 10.01), layer(3, 15, 10.04)]
    for group in [layers[:2], layers, layers[::-1]]:
        result = build_stepped_shell_group("g", group, terrain, repair_policy=policy)
        assert result.ok, result.error
        ivs = [face["intervals"] for face in result.artifact.planar_evidence if len(face["intervals"]) == 2]
        np.testing.assert_allclose(ivs, [[[-4, 10], [10.01, 14]]], atol=1e-6)


@pytest.mark.parametrize("part", [True, False])
def test_p1_06_secondary_components(part):
    a = NormalizedBuildingRecord("a", "osm", box(0, 0, 10, 10), osm_key="way/1", h_exact_m=18, is_part=part)
    b = replace(a, source="overture_osm", source_object_id="ov:x", src_id="b")
    c = replace(b, src_id="c", geom=box(20, 0, 30, 10))
    args = ([], [a], [], [c, b]) if part else ([a], [], [c, b], [])
    result = deduplicate_sources_with_tombstones(*args, [])
    assert {r.src_id for r in result.kept_parts + result.kept_buildings} == {"a", "c"}


def test_p1_08_order_and_cache(tmp_path):
    old = dict(type="way", id=1, version=1, tags={"height": "20"})
    full = dict(old, version=2, tags={"height": "21"})
    skel = dict(type="way", id=1, version=3, nodes=[1, 2, 3, 1])
    for a, b in permutations([old, skel]):
        assert merge_two_osm_elements(a, b) == dict(skel, tags=old["tags"])
    for order in permutations([old, full, skel]):
        assert merge_osm_element_snapshots(order)["way", 1] == dict(skel, tags=full["tags"])
    response = SimpleNamespace(status_code=200, headers={}, content=b"{}", json=lambda: {"elements": [old]})
    fetch_overpass_buildings(*AOI, tmp_path, http_post=lambda *a, **kw: response)
    tile, = (tmp_path / "overpass_tiles").glob("*.json")
    for bad in [{"remark": "runtime error: timed out", "elements": []}, {}, {"elements": {}}]:
        tile.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(OverpassFetchError):
            fetch_overpass_buildings(*AOI, tmp_path, http_post=lambda *a, **kw: pytest.fail("network"))


def test_p1_09_typed_overture(tmp_path):
    for flag in ("false", "0", "no", "", None, np.bool_(False)):
        assert classify_underground_overture(flag, None, None, None, None)[0] == UndergroundState.ABOVE_GROUND
    for flag in ("true", "1", "yes", True):
        assert classify_underground_overture(flag, None, None, None, None)[0] == UndergroundState.UNDERGROUND_TOMBSTONE
    assert classify_underground_overture("maybe", None, None, None, None)[0] == UndergroundState.UNCERTAIN
    path = tmp_path / "ov.parquet"
    domain = build_domain_spec_from_lonlat(*AOI)[0]
    for top, bot, expected in [
        ("31.5", "2.5", True), (Decimal("31.5"), Decimal("2.5"), True),
        ("bad", None, False), ("31.5", "bad", False),
    ]:
        pq.write_table(pa.table({"geometry": [box(.001, .001, .002, .002).wkb], "height": [top],
                                 "min_height": [bot], "is_underground": ["false"]}), path)
        rec, = load_overture_parquet(path, domain).buildings
        if expected:
            assert (rec.h_exact_m, rec.min_height_m) == (31.5, 2.5)
        else:
            assert rec.vertical_evidence_status == DeclaredIntervalStatus.INVALID_NUMERIC.value


def test_p1_10_stac_relative_and_pagination():
    assert not _is_parquet_asset({"href": "A.parquet.json"})
    assert _is_parquet_asset({"href": "data", "type": "application/vnd.apache.parquet"})
    def links(path, rel="child"):
        return {"links": [{"rel": rel, "href": path}]}
    pages = [links("r/index.json"), links("buildings/catalog.json"), links("building/catalog.json"),
             links("item.json", "item"), {"assets": {"data": {"href": "../A.parquet"}}}]
    def discover():
        stream = iter(pages)
        return discover_overture_stac_assets("building", AOI, release="r", stac_root_url="https://example.invalid/root",
                                             http_get=lambda *a, **kw: SimpleNamespace(json=lambda: next(stream)))
    assert discover() == ("r", ["https://example.invalid/r/buildings/A.parquet"])
    pages[3]["links"].append({"rel": "next", "href": "page2"})
    with pytest.raises(NotImplementedError, match="Paginated"):
        discover()


@pytest.fixture(scope="module")
def baseline(tmp_path_factory):
    path = tmp_path_factory.mktemp("v017")
    out = build_project(ProjectConfig.from_yaml(QUICK / "project.yaml"), output_dir_override=path / "base").output_dir
    report = verify_artifact_directory(out)
    assert report.accepted, [c.findings for c in report.checks if c.status == VerificationStatus.FAIL]
    return out


def recheck(out, manifest):
    for name in manifest["artifacts_sha256"]:
        manifest["artifacts_sha256"][name] = hashlib.sha256((out / name).read_bytes()).hexdigest()
    (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    report = verify_artifact_directory(out)
    json.dumps(report.to_dict(), allow_nan=False)
    assert report.overall_acceptance == VerificationStatus.FAIL
    return report


@pytest.mark.parametrize("column", [
    "signed_volume_m3", "z_bot_m", "z_top_m", "has_elevated_soffit", "tall_height_supported",
    "n_bad_quality_tris", "max_ar", "min_angle_deg", "footprint_wkb",
])
def test_p1_11_required_catalog(tmp_path, baseline, column):
    out = shutil.copytree(baseline, tmp_path / "out")
    cat = out / "buildings_catalog.parquet"
    pq.write_table(pq.read_table(cat).drop([column]), cat)
    report = recheck(out, json.loads((out / "manifest.json").read_text(encoding="utf-8")))
    assert report.get_check("buildings_catalog_byte_spans_and_volumes").metrics["missing_columns"] == [column]


@pytest.mark.parametrize("shift", [0, 1, 500])
def test_p1_12_vertical_moment_and_embedding(tmp_path, baseline, shift):
    out = shutil.copytree(baseline, tmp_path / "out")
    cat = out / "buildings_catalog.parquet"
    table = pq.read_table(cat)
    rows = table.to_pylist()
    if shift:
        ev = json.loads(rows[0]["planar_evidence_json"])
        face, = [f for f in ev if f["intervals"] == [[10, 16]]]
        face["intervals"] = [[10 + shift, 16 + shift]]
        rows[0]["planar_evidence_json"] = json.dumps(ev)
    else:
        rows[0]["embedding_target_m"] = 500.
    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), cat)
    report = recheck(out, json.loads((out / "manifest.json").read_text(encoding="utf-8")))
    chk = report.get_check("buildings_catalog_byte_spans_and_volumes")
    assert chk.status == VerificationStatus.FAIL
    assert chk.metrics["planar_moment_mismatches"] == int(bool(shift))
    assert chk.metrics["planar_z_mismatches"] == int(shift == 500)


@pytest.mark.parametrize("case", [
    "stl_sha256", "content_sha256", "water", "crs", "origin", "override", "huge", "nan", "inf",
    "flag", "hidden_obj", "segments", "fusion_and_height_audit.json", "underground_audit.json",
])
def test_p1_13_14_p2_17_strict_report(tmp_path, baseline, case):
    out = shutil.copytree(baseline, tmp_path / "out")
    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    t = m["terrain"]
    lt = m["domain"]["local_transform"]
    if case.endswith("sha256"):
        del t[case]
        if case == "content_sha256":
            t["grid_shape"] = [1, 2]
            t["resolution_m"] = 999
    elif case == "water":
        name = "terrain.water_state.uint8"
        bad = bytes([255]) * 576
        (out / name).write_bytes(bad)
        m["artifacts_sha256"][name] = ""
        t["water_state_mode"] = "sidecar"
        pts = np.frombuffer((out / "terrain.stl").read_bytes(), dtype=STL_DTYPE, offset=84)["vertices"].reshape(-1, 3)
        xy = b"".join(np.unique(pts[:, i]).tobytes() for i in range(2))
        t["content_sha256"] = hashlib.sha256(xy + bytes(4 * 576) + bad).hexdigest()
    elif case == "crs":
        lt["horizontal_crs"] = "EPSG:4326"
    elif case == "origin":
        del lt["origin_northing_m"]
    elif case == "override":
        t.update(mode="dtm", suitability="unvalidated", experimental_dsm_override=True)
    elif case == "huge":
        m["embedding"]["requested_depth_m"] = 10**400
    elif case in ("nan", "inf"):
        t["experimental_dsm_override"] = float(case)
    elif case == "flag":
        m["pipeline_audits_required"] = "false"
    elif case == "hidden_obj":
        m["features"]["present"] = False
    elif case == "segments":
        del m["features"]["segments"]
    else:
        (out / case).write_bytes(b"{}")
    report = recheck(out, m)
    if case == "content_sha256":
        details = str(report.get_check("manifest_semantic_counts").findings)
        assert all(k in details for k in ("content_sha256", "grid_shape", "resolution_m"))
    if case == "water":
        assert "water_state code" in str(report.get_check("manifest_semantic_counts").findings)


def test_p1_14_initial_failure_and_safe_nested_metrics(baseline, monkeypatch):
    def broken(*args):
        raise OverflowError("injected")
    monkeypatch.setattr("geo2cfd.verify.runner._load_manifest", broken)
    report = verify_artifact_directory(baseline)
    assert report.get_check("manifest_initial_checks").status == VerificationStatus.FAIL
    report.checks[0].metrics["nested"] = [10**5000, float("nan"), {"x": object()}]
    report.checks[0].tolerances["bad"] = float("inf")
    json.dumps(report.to_dict(), allow_nan=False)


def test_p1_13_water_and_conflicting_terrain(tmp_path):
    with pytest.raises(ValueError, match="water_state"):
        TerrainSurface([0, 1], [0, 1], np.zeros((2, 2)), water_state=np.full((2, 2), 256))
    path = tmp_path / "conflict.tif"
    with rasterio.open(path, "w", driver="GTiff", width=2, height=2, count=1, dtype="float32",
                       transform=rasterio.transform.from_origin(0, 1, .01, .01), crs="EPSG:4326") as ds:
        ds.update_tags(SURFACE_TYPE="dtm", DESCRIPTION="Copernicus GLO-30 Digital Surface Model")
    with pytest.raises(TerrainGuardrailError, match="Conflicting"):
        build_terrain_from_raster(path, build_domain_spec_from_lonlat(*AOI)[0], mode=TerrainMode.DTM)


@pytest.mark.parametrize("offset", [0, 2500.1234])
def test_p2_15_world_pit_decisions(tmp_path, offset):
    dom = build_domain_spec_from_lonlat(*AOI, terrain_resolution_m=5)[0]
    nx, ny, _, _, _, _, transform = make_exact_affine_grid(dom.requested_aoi_local, 5, local_transform=dom.local_transform)
    z = np.full((ny, nx), 5., dtype="f8")
    z[ny - 28:ny - 25, 26:29] = -.50001
    with rasterio.open(tmp_path / "pit.tif", "w", driver="GTiff", width=nx, height=ny, count=1, dtype="float64",
                       transform=transform, crs=dom.local_transform.horizontal_crs) as ds:
        ds.write(z, 1)
        ds.update_tags(SURFACE_TYPE="dtm")
    (tmp_path / "osm.json").write_text(json.dumps([way(1, dict(building="yes", height=40))]))
    cfg = project(tmp_path, f"""aoi: {{lon_max: 0.004, lat_max: 0.004}}
coordinates: {{vertical_offset_m: {offset}}}
terrain: {{mode: dtm, path: pit.tif, resolution_m: 5, pit_repair: {{enabled: true}}}}
inputs: {{osm_json: osm.json}}
""")
    out = build_project(cfg).output_dir
    pit = json.loads((out / "pit_repair_audit.json").read_text(encoding="utf-8"))
    assert pit["total_pixels_repaired"] == 9
    assert pit["total_fill_volume_m3"] == pytest.approx(1237.5, abs=.01)


def test_p2_15_float32_collapse():
    terrain = TerrainSurface([0, 20], [0, 20], np.full((2, 2), -1e7))
    item = dict(geom=box(2, 2, 12, 12), height_m=2.3, min_height_m=1.8, source="osm", src_id="b")
    for result in [extrude_isolated_prism("g", item, terrain), build_stepped_shell_group("g", [item], terrain)]:
        assert not result.ok and result.error == "float32_z_precision_collapsed"


def test_p2_16_independent_parent_cv():
    def cv(parents):
        return run_adaptive_spatial_cv(np.column_stack((np.arange(20) * 10, np.zeros(20))),
                                       np.full(20, 40.), np.full(20, 60.), ["unknown"] * 20, np.ones(20), parents)
    result = cv(["way/1"] * 20)
    assert (result["n_donors"], result["n_unique_parents"], result["status"]) == (20, 1, "insufficient_data")
    valid = cv([f"w{i}" for i in range(20)])
    assert valid["n_unique_parents"] == valid["n_evaluated"] == 20
    assert valid["label_cv_mae_m"] == 0


def test_p2_19_units_and_strict_yaml(tmp_path):
    assert parse_height_m("-0'6\"").value == -.1524
    assert parse_height_m("1" + "0" * 306 + " km").status == "invalid"
    for raw in ["terrain: {mode: flat, mode: dtm}", "regional_experimental: {hard_triangle_budget: 0.9}",
                "regional_experimental: {soft_triangle_target: true}"]:
        with pytest.raises(ConfigValidationError):
            project(tmp_path, raw)


def test_p2_20_schema_and_digest(tmp_path):
    for name in ("synthetic_lock.json", "synthetic_osm.json", "project.yaml"):
        shutil.copyfile(QUICK / name, tmp_path / name)
    cfg = ProjectConfig.from_yaml(tmp_path / "project.yaml")
    data, verified = _load_and_verify_lockfile(cfg)
    (tmp_path / "synthetic_osm.json").write_bytes(b"{}")
    with pytest.raises(LockfileVerificationError, match="SHA256"):
        _resolve_input_path(cfg, "synthetic_osm.json", verified, "osm")
    data["schema_version"] = "999"
    (tmp_path / "synthetic_lock.json").write_text(json.dumps(data))
    with pytest.raises(LockfileVerificationError, match="schema_version"):
        _load_and_verify_lockfile(cfg)
