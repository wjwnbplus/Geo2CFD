"""Independent byte-level verification package for Geo2CFD.

Zero runtime imports from geo2cfd production geometry, terrain, fusion, or regional modules.
"""
from __future__ import annotations

from geo2cfd.verify.catalog import (
    verify_catalog_and_group_volumes,
    verify_regional_disjoint_inventory,
    verify_roles_sidecar,
)
from geo2cfd.verify.features import eval_segment_clearance_exact, verify_above_ground_features
from geo2cfd.verify.grounding import verify_building_grounding, verify_catalog_footprint_grounding
from geo2cfd.verify.intersection import verify_self_intersections
from geo2cfd.verify.runner import verify_artifact_directory
from geo2cfd.verify.stl import (
    BinarySTLData,
    compute_triangle_quality_independent,
    read_binary_stl,
    sha256_file,
    verify_stl_structure_and_quality,
)
from geo2cfd.verify.terrain import DeliveredTerrainMesh, verify_terrain_stl
from geo2cfd.verify.topology import (
    MeshTopology,
    compute_connected_shell_volumes,
    count_vertex_link_pinches,
    reconstruct_mesh_topology,
    verify_closed_shell_topology,
    verify_with_trimesh_optional,
)

__all__ = [
    "BinarySTLData",
    "DeliveredTerrainMesh",
    "MeshTopology",
    "compute_connected_shell_volumes",
    "compute_triangle_quality_independent",
    "count_vertex_link_pinches",
    "eval_segment_clearance_exact",
    "read_binary_stl",
    "reconstruct_mesh_topology",
    "sha256_file",
    "verify_above_ground_features",
    "verify_artifact_directory",
    "verify_building_grounding",
    "verify_catalog_and_group_volumes",
    "verify_catalog_footprint_grounding",
    "verify_closed_shell_topology",
    "verify_regional_disjoint_inventory",
    "verify_roles_sidecar",
    "verify_self_intersections",
    "verify_stl_structure_and_quality",
    "verify_terrain_stl",
    "verify_with_trimesh_optional",
]
