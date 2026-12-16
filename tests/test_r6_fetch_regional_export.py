"""R6 adversarial unit tests: Synthetic network fetchers, experimental regional thinning, and ASCII STL export."""
from __future__ import annotations

import json
import math
import pathlib

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely import affinity
from shapely.geometry import box

from geo2cfd.artifacts import write_canonical_artifact_bundle
from geo2cfd.constants import CANONICAL_FILES
from geo2cfd.contracts.audit import VerificationStatus
from geo2cfd.contracts.domain import Extent2D
from geo2cfd.contracts.terrain import WaterState
from geo2cfd.export import export_named_ascii_stl
from geo2cfd.fetch import (
    OverpassFetchError,
    copernicus_tile_name,
    discover_overture_stac_assets,
    extract_overture_parquet_subset,
    fetch_copernicus_glo30_dsm,
    fetch_overpass_buildings,
)
from geo2cfd.geometry import extrude_isolated_prism
from geo2cfd.regional import (
    ProtectionAnchor,
    RegionalThinningConfig,
    compute_directional_projected_widths,
    run_experimental_regional_thinning,
)
from geo2cfd.terrain import build_flat_terrain, inspect_raster_surface_classification
from geo2cfd.verify.catalog import verify_regional_disjoint_inventory


class _MockResponse:
    def __init__(self, status_code: int, payload=None, content: bytes | None = None, headers: dict | None = None):
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}
        if content is not None:
            self.content = content
            self.text = content.decode("utf-8", errors="replace")
        elif payload is not None:
            self.text = json.dumps(payload)
            self.content = self.text.encode("utf-8")
        else:
            self.text = ""
            self.content = b""

    def json(self):
        if self._payload is None:
            raise ValueError("Invalid JSON")
        return self._payload


def test_overpass_fetcher_handles_429_retry_http200_remark_subdivision_and_malformed(tmp_path: pathlib.Path) -> None:
    """Network CI (§8): simulated 429 + Retry-After, HTTP 200 runtime error remark -> adaptive split, malformed payload."""
    calls: list[str] = []
    slept: list[float] = []

    def mock_post(url, data, headers, timeout):
        q = data["data"]
        calls.append(q)
        if len(calls) == 1:
            return _MockResponse(429, headers={"Retry-After": "1"})
        if len(calls) == 2:
            # HTTP 200 disguised Overpass timeout -> MUST trigger adaptive tile subdivision!
            return _MockResponse(200, payload={"elements": [], "remark": "runtime error: Query timed out in 90s"})
        # Subdivided smaller tiles succeed!
        return _MockResponse(
            200,
            payload={
                "osm3s": {"timestamp_osm_base": "2026-12-16T00:00:00Z"},
                "elements": [{"type": "node", "id": len(calls), "lon": -73.985, "lat": 40.755}],
            },
            headers={"ETag": f"etag-{len(calls)}"},
        )

    out_p, lock_entry = fetch_overpass_buildings(
        -73.990,
        40.750,
        -73.980,
        40.760,
        tmp_path / "cache",
        padding_m=0.0,
        max_tile_deg=0.05,
        http_post=mock_post,
        sleep_fn=lambda s: slept.append(s),
    )
    assert out_p.exists()
    assert 1.0 in slept  # Honored Retry-After=1 on HTTP 429
    assert len(lock_entry.tiles) == 4  # Original tile split into 4 sub-tiles after HTTP 200 runtime error!
    assert lock_entry.license == "ODbL 1.0"
    assert lock_entry.data_epoch == "2026-12-16T00:00:00Z"

    # Malformed payload fails cleanly
    with pytest.raises(OverpassFetchError):
        fetch_overpass_buildings(
            -73.986,
            40.754,
            -73.984,
            40.756,
            tmp_path / "bad_cache",
            padding_m=0.0,
            http_post=lambda *a, **k: _MockResponse(200, payload={"oops": "no_elements"}),
            sleep_fn=lambda s: None,
        )


def test_overture_stac_discovery_and_miniature_parquet_bbox_overlap(tmp_path: pathlib.Path) -> None:
    """Network CI (§8): synthetic STAC catalog pruning + miniature Parquet exact bbox overlap subset."""
    stac_responses = {
        "https://stac.example/catalog.json": {
            "latest": "2026-11-01.0",
            "links": [{"rel": "child", "href": "2026-11-01.0/catalog.json", "title": "2026-11-01.0"}],
        },
        "https://stac.example/2026-11-01.0/catalog.json": {
            "links": [{"rel": "child", "href": "buildings/catalog.json"}],
        },
        "https://stac.example/2026-11-01.0/buildings/catalog.json": {
            "links": [{"rel": "child", "href": "building/collection.json"}],
        },
        "https://stac.example/2026-11-01.0/buildings/building/collection.json": {
            "links": [
                {"rel": "item", "href": "tile_hit.json"},
                {"rel": "item", "href": "tile_miss.json"},
            ]
        },
        "https://stac.example/2026-11-01.0/buildings/building/tile_hit.json": {
            "bbox": [-74.0, 40.7, -73.9, 40.8],
            "assets": {"data": {"href": "s3://bucket/hit.parquet", "type": "application/x-parquet"}},
        },
        "https://stac.example/2026-11-01.0/buildings/building/tile_miss.json": {
            "bbox": [10.0, 10.0, 11.0, 11.0],
            "assets": {"data": {"href": "s3://bucket/miss.parquet", "type": "application/x-parquet"}},
        },
    }
    rel, assets = discover_overture_stac_assets(
        "building",
        (-73.99, 40.75, -73.98, 40.76),
        stac_root_url="https://stac.example/catalog.json",
        http_get=lambda url, **kw: _MockResponse(200, payload=stac_responses[url]),
    )
    assert rel == "2026-11-01.0"
    assert assets == ["s3://bucket/hit.parquet"]

    # Miniature local Parquet subset extraction
    src_pq = tmp_path / "mini_ov.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "id": "hit_cross",
                    "geometry": box(-73.995, 40.754, -73.989, 40.756).wkb,
                    "bbox": {"xmin": -73.995, "ymin": 40.754, "xmax": -73.989, "ymax": 40.756},
                    "height": 42.0,
                },
                {
                    "id": "miss_far",
                    "geometry": box(-75.0, 40.0, -74.9, 40.1).wkb,
                    "bbox": {"xmin": -75.0, "ymin": 40.0, "xmax": -74.9, "ymax": 40.1},
                    "height": 15.0,
                },
            ]
        ),
        src_pq,
    )
    out_pq, lock_entry = extract_overture_parquet_subset(
        [str(src_pq)],
        (-73.990, 40.750, -73.980, 40.760),
        tmp_path / "subset.parquet",
        release="2026-11-01.0",
    )
    sub_tbl = pq.read_table(out_pq)
    assert sub_tbl["id"].to_pylist() == ["hit_cross"]
    assert lock_entry.release == "2026-11-01.0"


def test_copernicus_fetcher_reads_native_transform_handles_404_ocean_and_tags_dsm(tmp_path: pathlib.Path) -> None:
    """Astra audit §4.4: 404 ocean tile handled, native transform preserved, output tagged DSM."""
    # Create a real miniature GeoTIFF in memory with nontrivial pixel transform
    t_file = tmp_path / "src_cog.tif"
    native_tf = from_origin(114.0001, 23.0002, 0.01, 0.01)
    with rasterio.open(
        t_file,
        "w",
        driver="GTiff",
        height=10,
        width=10,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=native_tf,
    ) as dst:
        dst.write(np.full((10, 10), 25.0, dtype=np.float32), 1)
    tif_bytes = t_file.read_bytes()

    hit_name = copernicus_tile_name(22, 114)
    assert hit_name == "Copernicus_DSM_COG_10_N22_00_E114_00_DEM"

    def mock_get(url, **kw):
        if hit_name in url:
            return _MockResponse(200, content=tif_bytes, headers={"ETag": "abc"})
        return _MockResponse(404)

    out_tif, lock_entry = fetch_copernicus_glo30_dsm(
        113.9,
        22.5,
        114.1,
        22.6,
        tmp_path / "cop_cache",
        http_get=mock_get,
    )
    assert out_tif.exists()
    assert inspect_raster_surface_classification(out_tif) == "dsm"
    assert any(t["status"] == "missing_tile_or_ocean_404" for t in lock_entry.tiles)
    with rasterio.open(out_tif) as src:
        assert src.transform.c == pytest.approx(114.0001, abs=1e-6)
        assert src.transform.f == pytest.approx(23.0002, abs=1e-6)


def test_regional_thinning_directional_widths_partial_tiles_perimeter_and_ascii_export(tmp_path: pathlib.Path) -> None:
    """Regional family (§7 & §8): rotated slab directional width, landlocked, partial tiles, perimeter conflict, ASCII STL."""
    # 1. Exact directional projection width check: 40 m x 4 m slab rotated 45 deg
    slab_0 = box(-20, -2, 20, 2)
    slab_45 = affinity.rotate(slab_0, 45.0, origin=(0, 0))
    w45 = compute_directional_projected_widths(slab_45)
    # Wind from 45 deg (NE, along slab long axis) sees ONLY the 4 m narrow end!
    # Wind from 135 deg (SE, perpendicular to long axis) sees the full 40 m broadside!
    assert w45[2] == pytest.approx(4.0, abs=1e-4)    # sector 2 = 45 deg
    assert w45[6] == pytest.approx(40.0, abs=1e-4)   # sector 6 = 135 deg

    # 2. Full canonical bundle on 600 m x 600 m landlocked domain (partial 250 m boundary tiles: 250+250+100!)
    ext = Extent2D(0.0, 0.0, 600.0, 600.0)
    terrain, t_contract = build_flat_terrain(ext, resolution_m=30.0)
    assert np.all(terrain.water_state == WaterState.LAND)

    # 3 buildings:
    #  g1: inside center anchor [280..320]x[280..320], height 40 m -> RETAINED
    #  g2: inside 100 m perimeter strip [20..50]x[20..50] EVEN IF near an anchor -> MUST BE EXCLUDED by perimeter!
    #  g3: outside anchor [450..480]x[450..480], height 18 m -> REMOVED under tight hard budget, folded into residual z0!
    g1 = extrude_isolated_prism("G000001", {"src_id": "s1", "source": "osm", "geom": box(280, 280, 320, 320), "height_m": 40.0}, terrain).artifact
    g2 = extrude_isolated_prism("G000002", {"src_id": "s2", "source": "osm", "geom": box(20, 20, 50, 50), "height_m": 95.0}, terrain).artifact
    g3 = extrude_isolated_prism("G000003", {"src_id": "s3", "source": "osm", "geom": box(450, 450, 480, 480), "height_m": 18.0}, terrain).artifact
    assert g1 is not None and g2 is not None and g3 is not None

    full_dir = tmp_path / "full_bundle"
    write_canonical_artifact_bundle(full_dir, groups=[g1, g2, g3], terrain_surface=terrain, terrain_contract=t_contract)

    reg_cfg = RegionalThinningConfig(
        hard_triangle_budget=int(len(g1.recs)),  # Hard budget allows ONLY mandatory g1!
        perimeter_clearance_m=100.0,
        tile_size_m=250.0,
        anchors=(
            ProtectionAnchor("center", 300.0, 300.0, 60.0),
            ProtectionAnchor("perim_conflict", 35.0, 35.0, 50.0),  # Conflicts with 100 m perimeter!
        ),
    )
    reg_res = run_experimental_regional_thinning(
        full_dir / CANONICAL_FILES["buildings_stl"],
        full_dir / CANONICAL_FILES["buildings_roles"],
        full_dir / CANONICAL_FILES["buildings_catalog"],
        terrain,
        ext,
        tmp_path / "regional_out",
        config=reg_cfg,
    )

    assert reg_res.summary["retained_groups"] == 1
    assert reg_res.summary["removed_groups"] == 2
    assert reg_res.summary["tiles_total"] == 9  # 3x3 including 100 m partial east/north boundary tiles!
    assert reg_res.summary["removed_area_conserved_m2"] == pytest.approx(
        reg_res.summary["removed_area_expected_m2"], rel=1e-4
    )
    assert reg_res.summary["zero_removed_building_z0_violations"] == 0

    # Independent disjoint inventory + byte-exact STL + perimeter verification!
    inv_chk = verify_regional_disjoint_inventory(
        full_dir / CANONICAL_FILES["buildings_stl"],
        full_dir / CANONICAL_FILES["buildings_catalog"],
        reg_res.retained_stl_path,
        reg_res.retained_catalog_path,
        reg_res.removed_catalog_path,
        residual_tiles_path=reg_res.residual_tiles_path,
        perimeter_clearance_m=100.0,
        domain_bounds_xy=(0.0, 0.0, 600.0, 600.0),
    )
    assert inv_chk.status == VerificationStatus.PASS, inv_chk.findings

    # 3. Optional named ASCII STL compatibility export (9-digit float32 precision + semantic solids)
    ascii_path = tmp_path / "named.ascii.stl"
    solids = export_named_ascii_stl(full_dir, ascii_path, split_by_role=True)
    assert set(solids.keys()) == {"foundation_bottom", "facade", "roof"}
    text = ascii_path.read_text(encoding="ascii")
    assert "solid buildings_roof" in text
    assert "endsolid buildings_facade" in text
