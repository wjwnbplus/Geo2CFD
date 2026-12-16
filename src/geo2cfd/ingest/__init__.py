"""OSM object-graph, Overture GeoParquet, and unit-aware ingestion adapters."""
from __future__ import annotations

from geo2cfd.ingest.osm_graph import OSMParseResult, parse_osm_object_graph
from geo2cfd.ingest.overture import OvertureLoadResult, load_overture_parquet, normalize_overture_osm_record_id
from geo2cfd.ingest.schema import (
    NormalizedBuildingRecord,
    classify_underground_osm,
    classify_underground_overture,
)
from geo2cfd.ingest.units import (
    FloorHeightModel,
    ParsedQuantity,
    classify_function,
    parse_height_m,
    parse_numeric_scalar,
)

__all__ = [
    "FloorHeightModel",
    "NormalizedBuildingRecord",
    "OSMParseResult",
    "OvertureLoadResult",
    "ParsedQuantity",
    "classify_function",
    "classify_underground_osm",
    "classify_underground_overture",
    "load_overture_parquet",
    "normalize_overture_osm_record_id",
    "parse_height_m",
    "parse_numeric_scalar",
    "parse_osm_object_graph",
]
