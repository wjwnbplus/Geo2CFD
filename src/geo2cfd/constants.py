"""Shared format specifications and numeric constants for Geo2CFD.

This module intentionally holds ONLY pure data specifications and constants
(no production geometry, terrain, fusion, or regional algorithms), so both
production modules and the independent ``geo2cfd.verify`` package can agree on
wire formats and default thresholds without sharing numerical implementations.
"""
from __future__ import annotations

import numpy as np

PACKAGE_VERSION = "0.1.6"
MANIFEST_SCHEMA_VERSION = PACKAGE_VERSION
REPORT_SCHEMA_VERSION = PACKAGE_VERSION
OUTPUT_DIR_MARKER = ".geo2cfd_output_dir"

# Canonical geometry contract in v0.1.0
GEOMETRY_CONTRACT_EMBEDDED_SOLIDS = "embedded_solids"

# Binary STL wire specification (little-endian)
STL_HEADER_BYTES = 80
STL_COUNT_BYTES = 4
STL_PREFIX_BYTES = STL_HEADER_BYTES + STL_COUNT_BYTES
STL_RECORD_BYTES = 50
STL_MAX_UINT32_TRIS = 0xFFFFFFFF

STL_DTYPE = np.dtype(
    [("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attr", "<u2")],
    align=False,
)

# Canonical triangle semantic role sidecar (buildings.roles.uint8)
ROLE_FOUNDATION_BOTTOM = np.uint8(0)
ROLE_FACADE = np.uint8(1)
ROLE_ROOF = np.uint8(2)
ROLE_SOFFIT = np.uint8(3)

ROLE_NAMES: dict[int, str] = {
    int(ROLE_FOUNDATION_BOTTOM): "foundation_bottom",
    int(ROLE_FACADE): "facade",
    int(ROLE_ROOF): "roof",
    int(ROLE_SOFFIT): "soffit",
}
VALID_ROLE_VALUES = frozenset(ROLE_NAMES.keys())

# Default coordinate quantization grid (bit-exact in float32 up to ~131 km)
XY_SCALE_DEFAULT = 64
XY_GRID_DEFAULT_M = 1.0 / float(XY_SCALE_DEFAULT)

# Default geometric quality & grounding thresholds (configurable per profile)
DEFAULT_AR_LIMIT = 200.0
DEFAULT_MIN_ANGLE_DEG = 1.0
DEFAULT_DEGENERATE_BUILDING_AREA_M2 = 1e-6
DEFAULT_DEGENERATE_TERRAIN_AREA_M2 = 1e-4
DEFAULT_NORMAL_DOT_MIN = 0.99
DEFAULT_NORMAL_LEN_TOL = 1e-2

# Embedding depth semantics: requested target vs minimum acceptable measured depth
DEFAULT_EMBED_TARGET_M = 4.0
DEFAULT_MIN_ACCEPTABLE_EMBED_M = 2.5
DEFAULT_FEATURE_CLEARANCE_TOL_M = 2e-3

# Optional terrain water-state sidecar emitted whenever water_state is not constant LAND
TERRAIN_WATER_STATE_FILE = "terrain.water_state.uint8"

# Canonical artifact filenames
CANONICAL_FILES = {
    "buildings_stl": "buildings.stl",
    "buildings_roles": "buildings.roles.uint8",
    "buildings_catalog": "buildings_catalog.parquet",
    "building_members": "building_members.parquet",
    "geometry_changes": "geometry_changes.parquet",
    "terrain_stl": "terrain.stl",
    "features_obj": "buildings_above.obj",
    "manifest": "manifest.json",
}
