"""Unit-aware height/level parsing and configurable building function / floor-height models.

Unit-parsing invariants:
  - ``parse_height_m("120 ft")`` -> ``36.576 m`` (valid)
  - ``parse_height_m("40'6\"")`` -> ``12.3444 m`` (valid)
  - ``parse_height_m("10;20")`` -> ``None`` with ``status="ambiguous"`` (flagged, never silently 10.0)
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import re

import numpy as np

FEET_TO_M = 0.3048
INCH_TO_M = 0.0254
YARD_TO_M = 0.9144

_AMBIGUOUS_SEPARATORS_RE = re.compile(r"[;|/~]|\bto\b|\bor\b|\band\b", re.IGNORECASE)
_RANGE_RE = re.compile(r"^\s*\d+(?:\.\d+)?\s*[-–—]\s*\d+(?:\.\d+)?")
_FT_IN_RE = re.compile(
    r"^\s*(?P<ft>[+-]?\d+(?:\.\d+)?)\s*(?:'|′|ft\.?|feet|foot)\s*"
    r"(?:(?P<inc>\d+(?:\.\d+)?)\s*(?:\"|″|''|in\.?|inch|inches)?)?\s*$",
    re.IGNORECASE,
)
_SINGLE_UNIT_RE = re.compile(
    r"^\s*(?P<val>[+-]?\d+(?:\.\d+)?)\s*"
    r"(?P<unit>m|meter|meters|metre|metres|cm|mm|km|ft\.?|feet|foot|'|′|in\.?|inch|inches|\"|″|yd|yds|yard|yards)?\s*$",
    re.IGNORECASE,
)

RESIDENTIAL_CLASSES = frozenset(
    {
        "residential",
        "apartments",
        "house",
        "detached",
        "semidetached_house",
        "terrace",
        "dormitory",
        "bungalow",
        "cabin",
        "farm",
        "static_caravan",
        "residence",
        "townhouse",
    }
)

COMMERCIAL_CLASSES = frozenset(
    {
        "commercial",
        "office",
        "retail",
        "hotel",
        "hospital",
        "medical",
        "public",
        "civic",
        "school",
        "university",
        "college",
        "education",
        "educational",
        "industrial",
        "warehouse",
        "manufacture",
        "transportation",
        "train_station",
        "entertainment",
        "stadium",
        "sports_centre",
        "business",
        "public service",
        "administrative",
        "healthcare",
        "sport and art",
        "government",
        "religious",
        "church",
        "cathedral",
        "museum",
        "theater",
        "theatre",
    }
)


@dataclass(frozen=True)
class ParsedQuantity:
    value: float | None
    raw: str
    status: str  # "valid" | "ambiguous" | "empty" | "invalid"
    unit: str | None = None
    note: str = ""


def parse_height_m(val: object) -> ParsedQuantity:
    """Parse an elevation/height tag into meters with full imperial and ambiguity handling."""
    if val is None:
        return ParsedQuantity(value=None, raw="", status="empty")
    if isinstance(val, bool):
        return ParsedQuantity(value=None, raw=str(val), status="invalid", note="boolean_not_height")
    if isinstance(val, (int, float, np.number)):
        f = float(val)
        if not math.isfinite(f):
            return ParsedQuantity(value=None, raw=str(val), status="invalid", note="non_finite")
        return ParsedQuantity(value=f, raw=str(val), status="valid", unit="m")

    raw = str(val).strip()
    if not raw:
        return ParsedQuantity(value=None, raw="", status="empty")

    # Detect multi-value / ambiguous expressions BEFORE regex numeric extraction!
    if _AMBIGUOUS_SEPARATORS_RE.search(raw) or _RANGE_RE.match(raw):
        return ParsedQuantity(
            value=None,
            raw=raw,
            status="ambiguous",
            note="multi_value_or_range_height_flagged",
        )
    # Comma-separated multi-value like "10, 20" (vs European decimal "10,5" with no space)
    if re.search(r",\s+", raw):
        return ParsedQuantity(value=None, raw=raw, status="ambiguous", note="comma_list_height_flagged")
    if "," in raw and "." not in raw and re.fullmatch(r"[+-]?\d+,\d{1,2}(\s*[a-zA-Z'\"]*)?", raw):
        raw_norm = raw.replace(",", ".", 1)
    elif "," in raw:
        return ParsedQuantity(value=None, raw=raw, status="ambiguous", note="ambiguous_comma_height")
    else:
        raw_norm = raw

    # Compound feet + inches (e.g. 40'6", 40 ft 6 in, 120 ft)
    m_fi = _FT_IN_RE.match(raw_norm)
    if m_fi:
        ft = float(m_fi.group("ft"))
        inc = float(m_fi.group("inc")) if m_fi.group("inc") is not None else 0.0
        sign = -1.0 if raw_norm.startswith("-") else 1.0
        val_m = sign * (abs(ft) * FEET_TO_M + inc * INCH_TO_M)
        if not math.isfinite(val_m):
            return ParsedQuantity(value=None, raw=raw, status="invalid")
        unit_label = "ft_in" if m_fi.group("inc") is not None else "ft"
        return ParsedQuantity(value=round(val_m, 6), raw=raw, status="valid", unit=unit_label)

    # Single value + optional unit
    m_u = _SINGLE_UNIT_RE.match(raw_norm)
    if m_u:
        num = float(m_u.group("val"))
        if not math.isfinite(num):
            return ParsedQuantity(value=None, raw=raw, status="invalid")
        u_raw = (m_u.group("unit") or "m").strip().lower().rstrip(".")
        scale_map = {
            "m": 1.0,
            "meter": 1.0,
            "meters": 1.0,
            "metre": 1.0,
            "metres": 1.0,
            "cm": 0.01,
            "mm": 0.001,
            "km": 1000.0,
            "ft": FEET_TO_M,
            "feet": FEET_TO_M,
            "foot": FEET_TO_M,
            "'": FEET_TO_M,
            "′": FEET_TO_M,
            "in": INCH_TO_M,
            "inch": INCH_TO_M,
            "inches": INCH_TO_M,
            '"': INCH_TO_M,
            "″": INCH_TO_M,
            "yd": YARD_TO_M,
            "yds": YARD_TO_M,
            "yard": YARD_TO_M,
            "yards": YARD_TO_M,
        }
        scale = scale_map.get(u_raw)
        if scale is None:
            return ParsedQuantity(value=None, raw=raw, status="invalid", note=f"unknown_unit:{u_raw}")
        val_m = num * scale
        if not math.isfinite(val_m):
            return ParsedQuantity(value=None, raw=raw, status="invalid", note="non_finite")
        return ParsedQuantity(value=round(val_m, 6), raw=raw, status="valid", unit=u_raw)

    return ParsedQuantity(value=None, raw=raw, status="invalid", note="unrecognized_height_format")


def parse_numeric_scalar(val: object) -> ParsedQuantity:
    """Parse unitless scalar tags such as ``building:levels`` or ``layer`` (rejecting multi-values)."""
    if val is None:
        return ParsedQuantity(value=None, raw="", status="empty")
    if isinstance(val, bool):
        return ParsedQuantity(value=None, raw=str(val), status="invalid")
    if isinstance(val, (int, float, np.number)):
        f = float(val)
        return (
            ParsedQuantity(value=f, raw=str(val), status="valid")
            if math.isfinite(f)
            else ParsedQuantity(value=None, raw=str(val), status="invalid")
        )
    raw = str(val).strip()
    if not raw:
        return ParsedQuantity(value=None, raw="", status="empty")
    if _AMBIGUOUS_SEPARATORS_RE.search(raw) or _RANGE_RE.match(raw) or "," in raw:
        return ParsedQuantity(value=None, raw=raw, status="ambiguous", note="multi_value_scalar")
    m = re.fullmatch(r"[+-]?\d+(?:\.\d+)?", raw)
    if not m:
        return ParsedQuantity(value=None, raw=raw, status="invalid")
    f = float(raw)
    return (
        ParsedQuantity(value=f, raw=raw, status="valid")
        if math.isfinite(f)
        else ParsedQuantity(value=None, raw=raw, status="invalid")
    )


def classify_function(cls_str: str | None, subtype_str: str | None = None) -> str:
    for s in (cls_str, subtype_str):
        if not s:
            continue
        sl = str(s).strip().lower()
        if sl in RESIDENTIAL_CLASSES:
            return "residential"
        if sl in COMMERCIAL_CLASSES:
            return "commercial"
    return "unknown"


@dataclass(frozen=True)
class FloorHeightModel:
    """Region/profile-configurable floor-to-floor height model with explicit provenance (§3.3)."""

    name: str = "global_default_v01"
    provenance: str = "Generic urban engineering prior (3.05 m residential, 3.85 m commercial, 3.30 m default)"
    heights_by_class: dict[str, float] = field(
        default_factory=lambda: {
            "residential": 3.05,
            "commercial": 3.85,
            "unknown": 3.30,
        }
    )

    def floor_height_m(self, func_cls: str) -> float:
        return float(self.heights_by_class.get(func_cls, self.heights_by_class.get("unknown", 3.30)))

    @classmethod
    def manhattan_profile(cls) -> FloorHeightModel:
        return cls(
            name="manhattan_nyc_v01",
            provenance="NYC commercial/residential midtown prior (3.10 m residential, 4.00 m commercial, 3.50 m default)",
            heights_by_class={"residential": 3.10, "commercial": 4.00, "unknown": 3.50},
        )
