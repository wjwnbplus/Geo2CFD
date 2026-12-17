"""Global metric CRS selection, meridian convergence, wind conventions, and float32 precision preflight.

Implements Astra audit §3.5:
- Northern & southern hemisphere UTM support;
- AOI-wide distortion evaluation (consistent single UTM zone when distortion is acceptable,
  custom local Transverse Mercator otherwise, explicit antimeridian handling, clean polar rejection);
- Meridian convergence at reference point + variation across AOI;
- Default origin at projected domain center with strict float32 ULP & round-trip collision preflight;
- Explicit meteorological wind-from direction <-> grid-north vector round-trip helpers.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pyproj

from geo2cfd.contracts.domain import (
    DomainSpec,
    Extent2D,
    LocalTransform,
    OriginPolicy,
    PrecisionPolicy,
    VerticalReference,
)


class CoordinatePrecisionError(ValueError):
    """Raised when local coordinate magnitudes exceed safe float32 quantization limits."""


class UnsupportedDomainCRSError(ValueError):
    """Raised for unsupported polar domains or invalid geographic bounds."""


@dataclass(frozen=True)
class SelectedCRS:
    crs_str: str
    is_utm: bool
    utm_zone: int | None
    hemisphere: str | None
    max_scale_distortion: float
    meridian_convergence_deg: float
    convergence_variation_deg: float
    crosses_antimeridian: bool
    crosses_utm_zone: bool
    horizontal_unit_name: str = "metre"
    horizontal_unit_to_m: float = 1.0


def _inspect_projected_crs_units(crs_str: str) -> tuple[str, float]:
    """Validate that ``crs_str`` is a projected CRS with isotropic linear horizontal axes -> (unit_name, to_m)."""
    try:
        crs = pyproj.CRS.from_user_input(crs_str)
    except Exception as exc:
        raise UnsupportedDomainCRSError(f"Invalid horizontal_crs={crs_str!r}: {exc}") from exc

    if not crs.is_projected:
        raise UnsupportedDomainCRSError(
            f"horizontal_crs={crs_str!r} is NOT a projected CRS (type={crs.type_name!r}). "
            f"Geographic/angular CRSs such as EPSG:4326 cannot be used for metric Cartesian CFD domains; "
            f"supply a projected CRS or 'auto'."
        )

    axes = list(crs.axis_info or ())
    if len(axes) < 2:
        raise UnsupportedDomainCRSError(f"Projected CRS {crs_str!r} does not define two horizontal linear axes.")

    ax0, ax1 = axes[0], axes[1]
    f0 = ax0.unit_conversion_factor
    f1 = ax1.unit_conversion_factor
    if f0 is None or f1 is None or not (math.isfinite(float(f0)) and math.isfinite(float(f1))) or f0 <= 0.0 or f1 <= 0.0:
        raise UnsupportedDomainCRSError(
            f"Projected CRS {crs_str!r} has invalid horizontal axis unit conversion factors ({f0}, {f1})."
        )
    if abs(float(f0) - float(f1)) > 1e-9:
        raise UnsupportedDomainCRSError(
            f"Projected CRS {crs_str!r} has anisotropic horizontal axis units ({ax0.unit_name}={f0}, {ax1.unit_name}={f1})."
        )
    unit_name = str(ax0.unit_name or "metre")
    return unit_name, float(f0)


def _normalize_lon_span(lon_min: float, lon_max: float) -> tuple[float, float, float, bool]:
    """Handle standard and antimeridian-crossing longitude spans."""
    if not (-180.0 <= lon_min <= 180.0 and -180.0 <= lon_max <= 180.0):
        raise UnsupportedDomainCRSError(f"Longitudes out of [-180, 180]: [{lon_min}, {lon_max}]")
    if lon_min == lon_max:
        raise UnsupportedDomainCRSError("Longitude span cannot be zero.")
    if lon_min < lon_max:
        return lon_min, lon_max, 0.5 * (lon_min + lon_max), False
    # Antimeridian crossing: e.g., lon_min=179.5, lon_max=-179.5
    lon_max_unwrapped = lon_max + 360.0
    lon_c = 0.5 * (lon_min + lon_max_unwrapped)
    if lon_c > 180.0:
        lon_c -= 360.0
    return lon_min, lon_max_unwrapped, lon_c, True


def _sample_aoi_lonlat(
    lon_min: float,
    lat_min: float,
    lon_max_unwrapped: float,
    lat_max: float,
) -> list[tuple[float, float]]:
    lons = np.linspace(lon_min, lon_max_unwrapped, 5)
    lats = np.linspace(lat_min, lat_max, 5)
    pts: list[tuple[float, float]] = []
    for lo in lons:
        lo_w = ((float(lo) + 180.0) % 360.0) - 180.0
        for la in lats:
            pts.append((lo_w, float(la)))
    return pts


def _eval_crs_factors(crs_str: str, pts: list[tuple[float, float]], lon_c: float, lat_c: float) -> tuple[float, float, float]:
    proj = pyproj.Proj(crs_str)
    max_dist = 0.0
    convs: list[float] = []
    for lo, la in pts:
        fac = proj.get_factors(lo, la)
        # Scale distortion from unity (max of meridional and parallel scale error)
        d = max(abs(float(fac.meridional_scale) - 1.0), abs(float(fac.parallel_scale) - 1.0))
        if d > max_dist:
            max_dist = d
        convs.append(float(fac.meridian_convergence))
    c_fac = proj.get_factors(lon_c, lat_c)
    conv_center = float(c_fac.meridian_convergence)
    conv_var = max(convs) - min(convs) if convs else 0.0
    return max_dist, conv_center, conv_var


def select_metric_crs(
    lon_min: float,
    lat_min: float,
    lon_max: float,
    lat_max: float,
    *,
    preferred_crs: str | None = None,
    max_utm_scale_distortion: float = 0.0025,
) -> SelectedCRS:
    """Select an appropriate metric CRS for a global geographic AOI (Astra audit §3.5)."""
    if not (-90.0 <= lat_min < lat_max <= 90.0):
        raise UnsupportedDomainCRSError(f"Invalid latitude bounds: [{lat_min}, {lat_max}]")
    if lat_max > 84.0 or lat_min < -80.0:
        raise UnsupportedDomainCRSError(
            f"Polar latitude bounds [{lat_min}, {lat_max}] are outside supported UTM/mid-latitude range [-80, 84]."
        )

    lo0, lo1_unw, lon_c, crosses_am = _normalize_lon_span(lon_min, lon_max)
    lat_c = 0.5 * (lat_min + lat_max)
    pts = _sample_aoi_lonlat(lo0, lat_min, lo1_unw, lat_max)

    if preferred_crs is not None and preferred_crs.lower() != "auto":
        unit_name, unit_to_m = _inspect_projected_crs_units(preferred_crs)
        max_d, conv_c, conv_v = _eval_crs_factors(preferred_crs, pts, lon_c, lat_c)
        return SelectedCRS(
            crs_str=preferred_crs,
            is_utm=preferred_crs.upper().startswith(("EPSG:326", "EPSG:327")),
            utm_zone=None,
            hemisphere="N" if lat_c >= 0.0 else "S",
            max_scale_distortion=max_d,
            meridian_convergence_deg=conv_c,
            convergence_variation_deg=conv_v,
            crosses_antimeridian=crosses_am,
            crosses_utm_zone=False,
            horizontal_unit_name=unit_name,
            horizontal_unit_to_m=unit_to_m,
        )

    # Determine UTM zones at endpoints and center
    def _utm_zone(lon: float) -> int:
        z = int(math.floor((lon + 180.0) / 6.0)) + 1
        return max(1, min(60, z))

    z_min = _utm_zone(((lo0 + 180.0) % 360.0) - 180.0)
    z_max = _utm_zone(((lo1_unw + 180.0) % 360.0) - 180.0)
    z_c = _utm_zone(lon_c)
    crosses_zone = (z_min != z_max) or crosses_am

    if not crosses_am:
        hemi = "N" if lat_c >= 0.0 else "S"
        epsg_code = (32600 if hemi == "N" else 32700) + z_c
        utm_crs = f"EPSG:{epsg_code}"
        max_d, conv_c, conv_v = _eval_crs_factors(utm_crs, pts, lon_c, lat_c)
        if max_d <= max_utm_scale_distortion:
            return SelectedCRS(
                crs_str=utm_crs,
                is_utm=True,
                utm_zone=z_c,
                hemisphere=hemi,
                max_scale_distortion=max_d,
                meridian_convergence_deg=conv_c,
                convergence_variation_deg=conv_v,
                crosses_antimeridian=False,
                crosses_utm_zone=crosses_zone,
            )

    # Fallback (antimeridian crossing or wide multi-zone domain): custom local Transverse Mercator
    local_tmerc = (
        f"+proj=tmerc +lat_0={lat_c:.6f} +lon_0={lon_c:.6f} "
        f"+k=1.0 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
    )
    max_d, conv_c, conv_v = _eval_crs_factors(local_tmerc, pts, lon_c, lat_c)
    return SelectedCRS(
        crs_str=local_tmerc,
        is_utm=False,
        utm_zone=None,
        hemisphere="N" if lat_c >= 0.0 else "S",
        max_scale_distortion=max_d,
        meridian_convergence_deg=conv_c,
        convergence_variation_deg=conv_v,
        crosses_antimeridian=crosses_am,
        crosses_utm_zone=crosses_zone,
    )


def validate_local_coordinate_precision(
    extent_local: Extent2D,
    policy: PrecisionPolicy,
) -> dict[str, float | bool]:
    """Preflight float32 ULP spacing and round-trip quantization collision check (Astra §3.5)."""
    max_abs = max(
        abs(extent_local.xmin),
        abs(extent_local.xmax),
        abs(extent_local.ymin),
        abs(extent_local.ymax),
    )
    ulp_m = float(np.spacing(np.float32(max_abs)))
    if ulp_m > policy.max_float32_ulp_m + 1e-12:
        raise CoordinatePrecisionError(
            f"Local coordinate magnitude {max_abs:.3f} m produces float32 ULP spacing "
            f"{ulp_m * 1000.0:.4f} mm > limit {policy.max_float32_ulp_m * 1000.0:.4f} mm. "
            f"Use origin='domain_center' or a local origin closer to the AOI."
        )

    collision = False
    if policy.check_roundtrip_collisions:
        # Test adjacent grid ticks near maximum coordinate magnitude for float32 collapse
        g = float(policy.xy_grid_m)
        base_tick = math.floor(max_abs / g) * g
        a = np.float32(base_tick)
        b = np.float32(base_tick + g)
        if a == b:
            collision = True
            raise CoordinatePrecisionError(
                f"Float32 quantization collision detected at {base_tick:.3f} m with grid {g} m."
            )

    return {
        "max_abs_coord_m": float(max_abs),
        "float32_ulp_m": ulp_m,
        "xy_grid_m": float(policy.xy_grid_m),
        "roundtrip_collision": collision,
    }


def build_domain_spec_from_lonlat(
    lon_min: float,
    lat_min: float,
    lon_max: float,
    lat_max: float,
    *,
    acquisition_halo_m: float = 250.0,
    terrain_resolution_m: float = 30.0,
    preferred_crs: str | None = None,
    origin_policy: OriginPolicy = OriginPolicy.DOMAIN_CENTER,
    explicit_origin_en: tuple[float, float] | None = None,
    vertical_offset_m: float = 0.0,
    vertical_reference: VerticalReference | None = None,
    precision_policy: PrecisionPolicy | None = None,
    boundary_clip_policy: str = "preserve_intersecting_groups",
) -> tuple[DomainSpec, SelectedCRS, dict[str, float | bool]]:
    """Project geographic AOI in float64, build local transform, and validate float32 precision."""
    sel = select_metric_crs(lon_min, lat_min, lon_max, lat_max, preferred_crs=preferred_crs)
    tf_proj = pyproj.Transformer.from_crs("EPSG:4326", sel.crs_str, always_xy=True)

    lo0, lo1_unw, _, _ = _normalize_lon_span(lon_min, lon_max)
    sample_pts = _sample_aoi_lonlat(lo0, lat_min, lo1_unw, lat_max)
    unit_to_m = float(sel.horizontal_unit_to_m)
    es, ns = [], []
    for lo, la in sample_pts:
        e, n = tf_proj.transform(lo, la)
        es.append(float(e) * unit_to_m)
        ns.append(float(n) * unit_to_m)
    e_min, e_max = min(es), max(es)
    n_min, n_max = min(ns), max(ns)

    if origin_policy == OriginPolicy.DOMAIN_CENTER:
        origin_e = 0.5 * (e_min + e_max)
        origin_n = 0.5 * (n_min + n_max)
    elif origin_policy == OriginPolicy.SOUTHWEST_CORNER:
        origin_e = e_min
        origin_n = n_min
    elif origin_policy == OriginPolicy.EXPLICIT:
        if explicit_origin_en is None:
            raise ValueError("explicit_origin_en must be supplied when origin_policy='explicit'.")
        origin_e, origin_n = float(explicit_origin_en[0]), float(explicit_origin_en[1])
    else:
        raise ValueError(f"Unsupported origin_policy={origin_policy!r}")

    req_local = Extent2D(
        xmin=e_min - origin_e,
        ymin=n_min - origin_n,
        xmax=e_max - origin_e,
        ymax=n_max - origin_n,
    )
    halo_local = Extent2D(
        xmin=req_local.xmin - acquisition_halo_m,
        ymin=req_local.ymin - acquisition_halo_m,
        xmax=req_local.xmax + acquisition_halo_m,
        ymax=req_local.ymax + acquisition_halo_m,
    )
    # Delivered terrain extent snaps upward to integer grid cell counts (Astra §2.3!)
    res = float(terrain_resolution_m)
    nx_cells = max(1, int(math.ceil(req_local.width / res - 1e-12)))
    ny_cells = max(1, int(math.ceil(req_local.height / res - 1e-12)))
    deliv_local = Extent2D(
        xmin=req_local.xmin,
        ymin=req_local.ymin,
        xmax=req_local.xmin + nx_cells * res,
        ymax=req_local.ymin + ny_cells * res,
    )

    prec = precision_policy or PrecisionPolicy()
    prec_report = validate_local_coordinate_precision(deliv_local, prec)

    local_tf = LocalTransform(
        horizontal_crs=sel.crs_str,
        origin_policy=origin_policy,
        origin_easting_m=origin_e,
        origin_northing_m=origin_n,
        vertical_offset_m=vertical_offset_m,
        meridian_convergence_deg=sel.meridian_convergence_deg,
        convergence_variation_deg=sel.convergence_variation_deg,
        horizontal_unit_name=sel.horizontal_unit_name,
        horizontal_unit_to_m=sel.horizontal_unit_to_m,
    )
    spec = DomainSpec(
        requested_aoi_local=req_local,
        acquisition_halo_local=halo_local,
        delivered_domain_local=deliv_local,
        local_transform=local_tf,
        vertical_reference=vertical_reference or VerticalReference(),
        precision_policy=prec,
        boundary_clip_policy=boundary_clip_policy,
    )
    return spec, sel, prec_report


# ---------------------------------------------------------------------------
# Wind direction & azimuth conventions (Astra audit §3.5)
# ---------------------------------------------------------------------------
def true_azimuth_to_grid_azimuth(true_azimuth_deg: float, meridian_convergence_deg: float) -> float:
    """Convert clockwise azimuth from True North to clockwise azimuth from Grid North.

    Using PROJ's meridian convergence convention (``gamma`` = angle from True North to
    Grid North, positive clockwise when Grid North lies east of True North):
        ``azimuth_grid = (azimuth_true - gamma) mod 360``.
    """
    return float((true_azimuth_deg - meridian_convergence_deg) % 360.0)


def grid_azimuth_to_true_azimuth(grid_azimuth_deg: float, meridian_convergence_deg: float) -> float:
    """Inverse of ``true_azimuth_to_grid_azimuth``."""
    return float((grid_azimuth_deg + meridian_convergence_deg) % 360.0)


def wind_from_deg_to_flow_unit_vector(wind_from_deg: float) -> tuple[float, float]:
    """Convert meteorological wind-from azimuth (deg CW from +Y North) to Cartesian flow unit vector (ux, uy).

    Examples:
      - North wind (0 deg, blowing from North to South) -> (0.0, -1.0)
      - East wind  (90 deg, blowing from East to West)  -> (-1.0, 0.0)
      - South wind (180 deg, blowing from South to North) -> (0.0, +1.0)
      - West wind  (270 deg, blowing from West to East) -> (+1.0, 0.0)
    """
    rad = math.radians(wind_from_deg)
    return (-math.sin(rad), -math.cos(rad))


def flow_unit_vector_to_wind_from_deg(ux: float, uy: float) -> float:
    """Inverse of ``wind_from_deg_to_flow_unit_vector`` -> meteorological wind-from azimuth in [0, 360)."""
    norm = math.hypot(ux, uy)
    if norm <= 1e-12:
        raise ValueError("Zero-length wind vector has undefined direction.")
    ang = math.degrees(math.atan2(-ux / norm, -uy / norm))
    return float(ang % 360.0)
