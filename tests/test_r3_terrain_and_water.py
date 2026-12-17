"""R3-A unit tests: Terrain modes, P0 DSM guardrails, four-state water masks, and opt-in pit repair."""
from __future__ import annotations

import pathlib

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from geo2cfd.contracts.domain import (
    DomainSpec,
    Extent2D,
    LocalTransform,
    OriginPolicy,
    VerticalDatumKind,
    VerticalReference,
)
from geo2cfd.contracts.terrain import (
    GroundReferenceMethod,
    TerrainMode,
    TerrainSuitability,
    WaterState,
)
from geo2cfd.terrain import (
    TerrainGuardrailError,
    TerrainNodataError,
    TerrainSurface,
    VerticalDatumMismatchError,
    build_flat_terrain,
    build_terrain_from_raster,
    build_water_state_from_geometries,
    compute_coastal_belt_mask,
    repair_construction_pits_opt_in,
    validate_vertical_datum_compatibility,
)
from geo2cfd.verify.terrain import verify_terrain_stl


def _make_domain(xmin: float = 0.0, ymin: float = 0.0, xmax: float = 300.0, ymax: float = 300.0) -> DomainSpec:
    ext = Extent2D(xmin, ymin, xmax, ymax)
    tf = LocalTransform(
        horizontal_crs="EPSG:32649",
        origin_policy=OriginPolicy.SOUTHWEST_CORNER,
        origin_easting_m=800_000.0,
        origin_northing_m=2_500_000.0,
    )
    return DomainSpec(
        requested_aoi_local=ext,
        acquisition_halo_local=Extent2D(xmin - 60.0, ymin - 60.0, xmax + 60.0, ymax + 60.0),
        delivered_domain_local=ext,
        local_transform=tf,
        vertical_reference=VerticalReference(kind=VerticalDatumKind.ORTHOMETRIC, crs="EPSG:3855"),
    )


def _write_test_geotiff(
    path: pathlib.Path,
    z_north_up: np.ndarray,
    *,
    e_left: float = 799_900.0,
    n_top: float = 2_500_400.0,
    res_m: float = 10.0,
    crs: str = "EPSG:32649",
    nodata: float = -9999.0,
    tags: dict[str, str] | None = None,
) -> pathlib.Path:
    ny, nx = z_north_up.shape
    tf = from_origin(e_left, n_top, res_m, res_m)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=ny,
        width=nx,
        count=1,
        dtype="float32",
        crs=crs,
        transform=tf,
        nodata=nodata,
    ) as dst:
        dst.write(z_north_up.astype(np.float32), 1)
        if tags:
            dst.update_tags(**tags)
    return path


def test_coastal_belt_empty_ocean_mask_returns_zero_cells() -> None:
    """Astra audit §1.4 & §3.1 reproduced defect: 50x50 land-only raster MUST yield 0 coastal cells (not 79!)."""
    land_only = np.full((50, 50), np.uint8(WaterState.LAND), dtype=np.uint8)
    belt = compute_coastal_belt_mask(land_only, res_m=30.0, belt_m=300.0)
    assert int(belt.sum()) == 0

    # Now add a single ocean column on the left (col 0) and verify exact belt width at 50 m resolution
    coastal = land_only.copy()
    coastal[:, 0] = np.uint8(WaterState.WATER_OCEAN)
    belt_50 = compute_coastal_belt_mask(coastal, res_m=50.0, belt_m=150.0)  # 3 pixels
    assert int(belt_50[:, 0].sum()) == 0
    assert int(belt_50[:, 1:4].sum()) == 50 * 3
    assert int(belt_50[:, 4:].sum()) == 0


def test_four_state_water_mask_preserves_unknown_coverage() -> None:
    x = np.linspace(0.0, 100.0, 11)
    y = np.linspace(0.0, 100.0, 11)
    ws = build_water_state_from_geometries(
        x,
        y,
        ocean_geoms=[box(0, 0, 20, 100)],
        inland_geoms=[box(40, 40, 60, 60)],
        known_coverage_geom=box(0, 0, 80, 100),  # x > 80 is UNKNOWN
    )
    assert np.all(ws[:, :3] == WaterState.WATER_OCEAN)
    assert ws[5, 5] == WaterState.WATER_INLAND
    assert ws[1, 5] == WaterState.LAND
    assert np.all(ws[:, 9:] == WaterState.UNKNOWN)


def test_dsm_guardrail_blocks_explicit_buildings_even_if_named_dtm(tmp_path: pathlib.Path) -> None:
    """Astra audit §1.1 P0 guardrail: DSM metadata rejected under mode='dtm' and mode='dsm' without override."""
    dom = _make_domain()
    z = np.full((50, 50), 12.0, dtype=np.float32)

    # Misleading filename `dtm.tif` that actually has Copernicus DSM metadata tag!
    fake_dtm = _write_test_geotiff(
        tmp_path / "dtm.tif",
        z,
        tags={"TIFFTAG_IMAGEDESCRIPTION": "Copernicus GLO-30 DSM"},
    )
    with pytest.raises(TerrainGuardrailError):
        build_terrain_from_raster(fake_dtm, dom, mode=TerrainMode.DTM, explicit_buildings=True)

    # Explicit mode=DSM without override MUST fail standard CFD preflight
    with pytest.raises(TerrainGuardrailError):
        build_terrain_from_raster(fake_dtm, dom, mode=TerrainMode.DSM, explicit_buildings=True)

    # Explicit experimental override succeeds ONLY with suitability='unvalidated'
    surf_dsm, contract_dsm, _ = build_terrain_from_raster(
        fake_dtm,
        dom,
        mode=TerrainMode.DSM,
        explicit_buildings=True,
        experimental_dsm_override=True,
    )
    assert contract_dsm.mode == TerrainMode.DSM
    assert contract_dsm.suitability == TerrainSuitability.UNVALIDATED
    assert contract_dsm.experimental_dsm_override is True
    assert surf_dsm.z.min() == pytest.approx(12.0, abs=1e-4)

    # Metadata-tagged bare-earth DTM passes cleanly with exact affine round-trip <= 1 mm
    real_dtm = _write_test_geotiff(
        tmp_path / "bare_earth.tif",
        z,
        tags={"GEO2CFD_SURFACE_TYPE": "dtm"},
    )
    surf_dtm, contract_dtm, metrics = build_terrain_from_raster(
        real_dtm, dom, mode=TerrainMode.DTM, resolution_m=30.0
    )
    assert contract_dtm.mode == TerrainMode.DTM
    assert contract_dtm.suitability == TerrainSuitability.METADATA_SUPPORTED_DTM
    assert metrics["affine_roundtrip_max_err_m"] <= 1e-6

    # Unclassified plain GeoTIFF must be labeled user_declared_dtm (never overclaimed validated_bare_earth)
    untagged_dtm = _write_test_geotiff(tmp_path / "plain_dem.tif", z)
    _, contract_untagged, _ = build_terrain_from_raster(
        untagged_dtm, dom, mode=TerrainMode.DTM, resolution_m=30.0
    )
    assert contract_untagged.suitability == TerrainSuitability.USER_DECLARED_DTM

    stl_p = tmp_path / "terrain.stl"
    surf_dtm.write_stl(stl_p)
    v_res, _ = verify_terrain_stl(stl_p)
    assert v_res.status.value == "PASS"


def test_missing_terrain_and_nodata_never_silently_become_flat_or_sea(tmp_path: pathlib.Path) -> None:
    """Astra audit §1.1 & §1.4: missing raster or nodata void raises TerrainNodataError."""
    dom = _make_domain()
    with pytest.raises(TerrainNodataError):
        build_terrain_from_raster(tmp_path / "does_not_exist.tif", dom, mode=TerrainMode.DTM)

    z = np.full((50, 50), 10.0, dtype=np.float32)
    z[20:25, 20:25] = -9999.0  # Inland nodata hole inside domain
    p_hole = _write_test_geotiff(tmp_path / "void_dtm.tif", z, nodata=-9999.0)
    with pytest.raises(TerrainNodataError):
        build_terrain_from_raster(p_hole, dom, mode=TerrainMode.DTM, nodata_policy="error")


def test_vertical_datum_compatibility_check() -> None:
    ortho = VerticalReference(kind=VerticalDatumKind.ORTHOMETRIC, crs="EPSG:3855")
    ellip = VerticalReference(kind=VerticalDatumKind.ELLIPSOIDAL, crs="EPSG:4979")

    # AGL heights never need geoid transformation
    validate_vertical_datum_compatibility(ortho, building_heights_are_absolute=False)
    # Matching absolute datums pass
    validate_vertical_datum_compatibility(ortho, building_heights_are_absolute=True, building_vref=ortho)
    # Mismatched absolute datums without transform pipeline fail
    with pytest.raises(VerticalDatumMismatchError):
        validate_vertical_datum_compatibility(ortho, building_heights_are_absolute=True, building_vref=ellip)


def test_opt_in_pit_repair_protects_water_and_fills_built_excavation() -> None:
    """Astra audit §1.4: opt-in pit repair fills built-land pit monotonically with 0 water pixels modified."""
    x = np.arange(0, 25, dtype=np.float64) * 30.0
    y = np.arange(0, 25, dtype=np.float64) * 30.0
    z = np.full((25, 25), 4.0, dtype=np.float32)
    ws = np.full((25, 25), np.uint8(WaterState.LAND), dtype=np.uint8)

    # Ocean along rows 0..3 (y <= 90 m)
    ws[:4, :] = np.uint8(WaterState.WATER_OCEAN)
    z[:4, :] = 0.0

    # Construction pit centered at (r=14, c=14) dropping to -9.0 m, well inland of water buffer
    z[13:16, 13:16] = -9.0
    bldg_xy = np.array([[14 * 30.0, 14 * 30.0], [14.2 * 30.0, 14.1 * 30.0]])
    bldg_h = np.array([120.0, 80.0])

    res = repair_construction_pits_opt_in(x, y, z, ws, bldg_xy=bldg_xy, bldg_h=bldg_h)
    assert res.audit["repaired_pit_count"] == 1
    assert res.audit["protected_water_pixels_modified"] == 0
    assert np.all(res.z_repaired >= res.z_raw - 1e-6)
    assert float(res.z_repaired[14, 14]) > 2.0
    assert np.all(res.z_repaired[res.water_protected_mask] == res.z_raw[res.water_protected_mask])


def test_flat_terrain_and_ground_reference_methods(tmp_path: pathlib.Path) -> None:
    surf_flat, contract_flat = build_flat_terrain(Extent2D(-100, -100, 100, 100), resolution_m=20.0, constant_elevation_m=5.0)
    assert contract_flat.mode == TerrainMode.FLAT
    assert contract_flat.suitability == TerrainSuitability.FLAT_IDEALIZED
    p = box(-20, -20, 20, 20)
    st = surf_flat.polygon_z_extrema(p, ground_reference_method=GroundReferenceMethod.CONSTANT)
    assert st.t_min == pytest.approx(5.0)
    assert st.t_max == pytest.approx(5.0)
    assert st.t_ref == pytest.approx(5.0)

    # Sloped terrain distinguishes centroid vs median vs mean
    x = np.linspace(0.0, 100.0, 11)
    y = np.linspace(0.0, 100.0, 11)
    XX, YY = np.meshgrid(x, y)
    slope = TerrainSurface(x, y, (0.2 * XX).astype(np.float32), name="slope")
    st_c = slope.polygon_z_extrema(box(10, 10, 50, 50), ground_reference_method=GroundReferenceMethod.CENTROID)
    assert st_c.t_min == pytest.approx(2.0, abs=1e-5)
    assert st_c.t_max == pytest.approx(10.0, abs=1e-5)
    assert st_c.t_ref == pytest.approx(6.0, abs=1e-5)
