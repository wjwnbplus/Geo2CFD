"""Normalized building record schema and three-state underground semantic filter."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from shapely.geometry import Polygon

from geo2cfd.contracts.buildings import UndergroundState
from geo2cfd.ingest.units import parse_height_m, parse_numeric_scalar


@dataclass
class NormalizedBuildingRecord:
    """Normalized building or building-part record emitted by all ingestion adapters (§5.2)."""

    src_id: str
    source: str
    geom: Polygon
    osm_key: str | None = None
    parent_id: str | None = None
    is_part: bool = False
    member_role: str | None = None
    version: int | None = None
    name: str = ""
    func_cls: str = "unknown"
    h_exact_m: float | None = None
    raw_top_height_m: float | None = None
    h_raw: str = ""
    h_unit: str | None = None
    h_parse_status: str = "empty"
    height_origin_source: str | None = None
    levels: float | None = None
    levels_origin_source: str | None = None
    min_height_m: float = 0.0
    raw_min_height_m: float = 0.0
    min_height_raw: str = ""
    vertical_evidence_status: str = "unspecified"
    top_origin: str = "missing"
    bottom_origin: str = "ground"
    underground_state: UndergroundState = UndergroundState.ABOVE_GROUND
    underground_reason: str = "default_keep"
    negative_kind: str = "legacy_unspecified"
    source_object_id: str = ""
    component_index: int = 0
    osm_candidate_keys: tuple[str, ...] = ()
    input_valid_area_m2: float | None = None
    source_lineage: list[dict[str, Any]] = field(default_factory=list)
    is_osm_derived: bool = False
    plausibility_flagged: bool = False
    plausibility_reason: str = ""
    tags: dict[str, Any] = field(default_factory=dict)


def infer_negative_kind(underground_reason: str) -> str:
    """Map an underground_reason string to a structured tombstone negative_kind."""
    r = str(underground_reason or "").strip().lower()
    if "non_building" in r or "demolished" in r or "rule1" in r:
        return "demolished_or_nonbuilding"
    if "zero_levels" in r or "rule4" in r:
        return "zero_level_underground"
    if "explicit_underground" in r or "rule3" in r or "underground" in r:
        return "explicit_underground"
    return "legacy_unspecified"


def classify_underground_osm(tags: dict[str, Any], is_part: bool) -> tuple[UndergroundState, str]:
    """Six-rule three-state underground semantic filter for OSM tags."""
    bval = str(tags.get("building") or "").strip().lower()
    pval = str(tags.get("building:part") or "").strip().lower()
    loc = str(tags.get("location") or "").strip().lower()
    ug_flag = str(tags.get("underground") or "").strip().lower()
    tunnel = str(tags.get("tunnel") or "").strip().lower()
    covered = str(tags.get("covered") or "").strip().lower()

    lv_q = parse_numeric_scalar(tags.get("building:levels"))
    ug_lv_q = parse_numeric_scalar(tags.get("building:levels:underground"))
    layer_q = parse_numeric_scalar(tags.get("layer"))
    h_q = parse_height_m(tags.get("height"))

    lv_raw = lv_q.value
    ug_lv_raw = ug_lv_q.value
    layer_raw = layer_q.value
    h_raw = h_q.value

    if (not is_part and bval in ("no", "demolished", "razed", "destroyed", "ruins")) or (
        is_part and pval in ("no", "demolished", "razed")
    ):
        return UndergroundState.UNDERGROUND_TOMBSTONE, "rule1_non_building_or_demolished"

    explicit_ug = (loc == "underground") or (ug_flag in ("yes", "true", "1"))
    has_credible_above = (lv_raw is not None and lv_raw >= 1.0) or (h_raw is not None and h_raw >= 3.0)

    if explicit_ug and has_credible_above:
        return UndergroundState.UNCERTAIN, "rule2_underground_vs_above_conflict"
    if explicit_ug:
        return UndergroundState.UNDERGROUND_TOMBSTONE, "rule3_explicit_underground"
    if lv_raw is not None and abs(lv_raw) < 1e-6:
        has_ug_evid = (ug_lv_raw is not None and ug_lv_raw > 0.0) and (
            (layer_raw is not None and layer_raw < 0.0) or tunnel not in ("", "no")
        )
        if has_ug_evid:
            return UndergroundState.UNDERGROUND_TOMBSTONE, "rule4_explicit_zero_levels_with_ug_evidence"
        if h_raw is None or h_raw < 3.0:
            return UndergroundState.UNCERTAIN, "rule4_zero_levels_unconfirmed"
    if (ug_lv_raw is not None and ug_lv_raw > 0.0) or (layer_raw is not None and layer_raw < 0.0) or (covered == "yes"):
        return UndergroundState.ABOVE_GROUND, "rule5_above_ground_with_basement_or_layer"
    return UndergroundState.ABOVE_GROUND, "rule6_default_keep"


def classify_underground_overture(
    is_underground_val: object,
    num_floors_raw: object,
    num_floors_ug_raw: object,
    height_raw: object,
    level_raw: object,
) -> tuple[UndergroundState, str]:
    """Six-rule three-state underground semantic filter for Overture building records."""
    if is_underground_val is None:
        explicit_ug = False
    elif isinstance(is_underground_val, (bool, np.bool_)):
        explicit_ug = bool(is_underground_val)
    elif isinstance(is_underground_val, str) and is_underground_val.strip().lower() in {
        "true", "1", "yes", "false", "0", "no", ""
    }:
        explicit_ug = is_underground_val.strip().lower() in {"true", "1", "yes"}
    else:
        return UndergroundState.UNCERTAIN, "invalid_is_underground_type_or_value"
    lv_raw = (
        float(num_floors_raw)
        if (num_floors_raw is not None and isinstance(num_floors_raw, (int, float, np.number)) and np.isfinite(num_floors_raw))
        else None
    )
    ug_lv_raw = (
        float(num_floors_ug_raw)
        if (num_floors_ug_raw is not None and isinstance(num_floors_ug_raw, (int, float, np.number)) and np.isfinite(num_floors_ug_raw))
        else None
    )
    h_raw = (
        float(height_raw)
        if (height_raw is not None and isinstance(height_raw, (int, float, np.number)) and np.isfinite(height_raw))
        else None
    )
    lyr_raw = (
        float(level_raw)
        if (level_raw is not None and isinstance(level_raw, (int, float, np.number)) and np.isfinite(level_raw))
        else None
    )

    has_credible_above = (lv_raw is not None and lv_raw >= 1.0) or (h_raw is not None and h_raw >= 3.0)
    if explicit_ug and has_credible_above:
        return UndergroundState.UNCERTAIN, "rule2_ov_underground_vs_above_conflict"
    if explicit_ug:
        return UndergroundState.UNDERGROUND_TOMBSTONE, "rule3_ov_explicit_underground"
    if lv_raw is not None and abs(lv_raw) < 1e-6:
        if (ug_lv_raw is not None and ug_lv_raw > 0.0) and (lyr_raw is not None and lyr_raw < 0.0):
            return UndergroundState.UNDERGROUND_TOMBSTONE, "rule4_ov_zero_levels_underground"
        if h_raw is None or h_raw < 3.0:
            return UndergroundState.UNCERTAIN, "rule4_ov_zero_levels_unconfirmed"
    return UndergroundState.ABOVE_GROUND, "rule6_ov_default_keep"
