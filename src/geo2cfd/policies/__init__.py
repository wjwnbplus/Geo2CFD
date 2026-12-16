"""Source trust, geometry repair, and CRS/precision policies."""
from __future__ import annotations

from geo2cfd.policies.crs import (
    CoordinatePrecisionError,
    SelectedCRS,
    UnsupportedDomainCRSError,
    build_domain_spec_from_lonlat,
    flow_unit_vector_to_wind_from_deg,
    grid_azimuth_to_true_azimuth,
    select_metric_crs,
    true_azimuth_to_grid_azimuth,
    validate_local_coordinate_precision,
    wind_from_deg_to_flow_unit_vector,
)
from geo2cfd.policies.repair import GeometryRepairPolicy
from geo2cfd.policies.trust import DEFAULT_TRUST_RANKS, FaceArbitrationDecision, SourceTrustPolicy

__all__ = [
    "CoordinatePrecisionError",
    "DEFAULT_TRUST_RANKS",
    "FaceArbitrationDecision",
    "GeometryRepairPolicy",
    "SelectedCRS",
    "SourceTrustPolicy",
    "UnsupportedDomainCRSError",
    "build_domain_spec_from_lonlat",
    "flow_unit_vector_to_wind_from_deg",
    "grid_azimuth_to_true_azimuth",
    "select_metric_crs",
    "true_azimuth_to_grid_azimuth",
    "validate_local_coordinate_precision",
    "wind_from_deg_to_flow_unit_vector",
]
