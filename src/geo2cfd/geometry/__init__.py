"""Source-agnostic 2.5D single-shell stepped manifold, CDT, quality governance, and feature extraction."""
from __future__ import annotations

from geo2cfd.geometry.features import extract_above_ground_feature_edges, write_feature_obj
from geo2cfd.geometry.primitives import (
    canon_f32,
    clean_ring_coords,
    cluster_z_levels,
    extract_polygons,
    interval_contains,
    merge_intervals_1d,
    pack_stl_records,
    prepare_clean_polygon,
    signed_area_2d,
    triangle_quality_metrics,
    triangulate_2d_polygon_cdt,
)
from geo2cfd.geometry.stepped_shell import (
    SteppedShellResult,
    build_stepped_shell_group,
    extrude_isolated_prism,
)

__all__ = [
    "SteppedShellResult",
    "build_stepped_shell_group",
    "canon_f32",
    "clean_ring_coords",
    "cluster_z_levels",
    "extract_above_ground_feature_edges",
    "extract_polygons",
    "extrude_isolated_prism",
    "interval_contains",
    "merge_intervals_1d",
    "pack_stl_records",
    "prepare_clean_polygon",
    "signed_area_2d",
    "triangle_quality_metrics",
    "triangulate_2d_polygon_cdt",
    "write_feature_obj",
]
