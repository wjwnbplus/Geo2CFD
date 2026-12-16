"""R2 unit tests: Global CRS selection, precision preflight, wind conventions, and kernel source decoupling."""
from __future__ import annotations

import pathlib

import pytest

from geo2cfd.contracts.domain import Extent2D, OriginPolicy, PrecisionPolicy
from geo2cfd.policies.crs import (
    CoordinatePrecisionError,
    UnsupportedDomainCRSError,
    build_domain_spec_from_lonlat,
    flow_unit_vector_to_wind_from_deg,
    grid_azimuth_to_true_azimuth,
    select_metric_crs,
    true_azimuth_to_grid_azimuth,
    validate_local_coordinate_precision,
    wind_from_deg_to_flow_unit_vector,
)


def test_crs_northern_and_southern_hemisphere_utm() -> None:
    """CRS family: Manhattan (UTM 18N), Shenzhen West (49N), Futian (50N), Sydney (56S)."""
    ny = select_metric_crs(-73.995, 40.745, -73.970, 40.765)
    assert ny.crs_str == "EPSG:32618"
    assert ny.is_utm and ny.hemisphere == "N"

    # 114.0 deg E is the UTM 49N / 50N meridian boundary: Nanshan is 49N, Futian is 50N
    sz_west = select_metric_crs(113.90, 22.50, 113.96, 22.55)
    assert sz_west.crs_str == "EPSG:32649"
    assert sz_west.is_utm and sz_west.hemisphere == "N"

    sz_futian = select_metric_crs(114.04, 22.52, 114.07, 22.55)
    assert sz_futian.crs_str == "EPSG:32650"
    assert sz_futian.is_utm and sz_futian.hemisphere == "N"

    # Explicit historical Shenzhen CRS across the 114 E zone boundary keeps distortion well below 0.1%
    sz_explicit = select_metric_crs(113.90, 22.50, 114.10, 22.56, preferred_crs="EPSG:32649")
    assert sz_explicit.crs_str == "EPSG:32649"
    assert sz_explicit.max_scale_distortion < 0.001

    syd = select_metric_crs(151.19, -33.88, 151.22, -33.85)
    assert syd.crs_str == "EPSG:32756"
    assert syd.is_utm and syd.hemisphere == "S"
    assert abs(syd.meridian_convergence_deg) < 5.0


def test_crs_zone_crossing_antimeridian_and_polar_rejection() -> None:
    """CRS family: UTM zone crossing, antimeridian crossing, and clean polar rejection."""
    # Narrow AOI straddling UTM zone 31N / 32N boundary (6.0 deg E): one consistent UTM zone with low distortion
    zc = select_metric_crs(5.98, 47.00, 6.02, 47.04)
    assert zc.crosses_utm_zone is True
    assert zc.max_scale_distortion <= 0.0025
    assert zc.is_utm is True

    # Antimeridian crossing (Fiji / 180 deg): falls back cleanly to centered local Transverse Mercator
    am = select_metric_crs(179.95, -16.80, -179.95, -16.70)
    assert am.crosses_antimeridian is True
    assert "+proj=tmerc" in am.crs_str
    assert am.max_scale_distortion < 0.001

    # Polar domains cleanly rejected
    with pytest.raises(UnsupportedDomainCRSError):
        select_metric_crs(10.0, 85.0, 11.0, 86.0)
    with pytest.raises(UnsupportedDomainCRSError):
        select_metric_crs(10.0, -85.0, 11.0, -82.0)


def test_domain_spec_center_origin_bad_origin_and_non_divisible_extent() -> None:
    """CRS family: default domain_center origin, bad raw-UTM origin rejected, non-divisible extent recorded."""
    spec, sel, prec = build_domain_spec_from_lonlat(
        -73.990,
        40.750,
        -73.980,
        40.760,
        acquisition_halo_m=200.0,
        terrain_resolution_m=30.0,
    )
    assert sel.crs_str == "EPSG:32618"
    assert spec.local_transform.origin_policy == OriginPolicy.DOMAIN_CENTER
    assert spec.requested_aoi_local.center == pytest.approx((0.0, 0.0), abs=1e-6)
    assert prec["float32_ulp_m"] <= PrecisionPolicy().max_float32_ulp_m
    # Delivered terrain snaps upward to integer 30 m cells -> delivered >= requested
    assert spec.delivered_domain_local.width >= spec.requested_aoi_local.width - 1e-9
    assert spec.delivered_domain_local.width % 30.0 == pytest.approx(0.0, abs=1e-6)
    assert spec.acquisition_halo_local.width == pytest.approx(spec.requested_aoi_local.width + 400.0)

    # Bad explicit origin (0, 0) puts UTM northing (~4.5M m) into local coords -> ULP=0.5 m -> MUST FAIL!
    with pytest.raises(CoordinatePrecisionError):
        build_domain_spec_from_lonlat(
            -73.990,
            40.750,
            -73.980,
            40.760,
            origin_policy=OriginPolicy.EXPLICIT,
            explicit_origin_en=(0.0, 0.0),
        )

    # Direct check on Astra's 2,480,000 m example (250 mm float32 ULP)
    with pytest.raises(CoordinatePrecisionError):
        validate_local_coordinate_precision(
            Extent2D(782_500.0, 2_480_000.0, 872_500.0, 2_532_000.0),
            PrecisionPolicy(),
        )


def test_wind_direction_and_meridian_convergence_roundtrip() -> None:
    """Astra audit §3.5: cardinal meteorological wind-from vectors and azimuth convergence round-trip."""
    expected = {
        0.0: (0.0, -1.0),    # North wind blows South
        90.0: (-1.0, 0.0),   # East wind blows West
        180.0: (0.0, 1.0),   # South wind blows North
        270.0: (1.0, 0.0),   # West wind blows East
    }
    for deg, (ex, ey) in expected.items():
        ux, uy = wind_from_deg_to_flow_unit_vector(deg)
        assert ux == pytest.approx(ex, abs=1e-12)
        assert uy == pytest.approx(ey, abs=1e-12)
        rt = flow_unit_vector_to_wind_from_deg(ux, uy)
        assert rt == pytest.approx(deg % 360.0, abs=1e-10)

    for deg in (0.0, 22.5, 45.0, 137.3, 225.0, 359.5):
        ux, uy = wind_from_deg_to_flow_unit_vector(deg)
        assert flow_unit_vector_to_wind_from_deg(ux, uy) == pytest.approx(deg, abs=1e-9)
        g_az = true_azimuth_to_grid_azimuth(deg, meridian_convergence_deg=1.35)
        assert grid_azimuth_to_true_azimuth(g_az, meridian_convergence_deg=1.35) == pytest.approx(deg, abs=1e-9)


def test_geometry_kernel_contains_no_hardcoded_source_names() -> None:
    """Astra audit §5.1: remove all source-name knowledge from geometric primitives."""
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    geom_dir = repo_root / "src" / "geo2cfd" / "geometry"
    forbidden = ("OSM_part", "OSM_cache", "Overture_OSM", "Overture_ML", "GBA_gapfill")
    for py_path in geom_dir.rglob("*.py"):
        src = py_path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in src, f"Hardcoded source token {token!r} found in {py_path.name}"
