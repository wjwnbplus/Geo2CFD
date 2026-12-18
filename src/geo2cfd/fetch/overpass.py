"""Conservative adaptive-tiling Overpass fetcher with relation recursion and HTTP-200 remark detection."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import pathlib
import time
from typing import Any, Callable
import warnings

import requests

from geo2cfd.constants import PACKAGE_VERSION
from geo2cfd.fetch.lockfile import LockInputEntry, sha256_bytes, sha256_file, staged_file
from geo2cfd.ingest.osm_graph import merge_osm_element_snapshots


USER_AGENT = f"Geo2CFD/{PACKAGE_VERSION} (open-source urban CFD geometry builder; fair-use adaptive fetcher)"
DEFAULT_ENDPOINTS = (
    "https://overpass.openstreetmap.fr/api/interpreter",
    "https://overpass-api.de/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
)


class OverpassFetchError(RuntimeError):
    """Raised when Overpass acquisition fails after bounded retries."""


class OverpassRateLimitError(OverpassFetchError):
    """Raised on HTTP 429 rate-limit exhaustion."""


class OverpassQuerySizeError(OverpassFetchError):
    """Raised on HTTP 413 / 504 / memory-timeout oversized queries."""


def build_overpass_building_query(
    lat_min: float,
    lon_min: float,
    lat_max: float,
    lon_max: float,
    *,
    timeout_s: int = 90,
    date_iso: str | None = None,
) -> str:
    """Build Overpass QL query collecting buildings, parts, scoped parent building/multipolygon relations, and members.

    Scopes upward relation recursion strictly to ``type=building`` and building ``type=multipolygon``
    relations (avoiding unbounded recursion into city-wide administrative/site/route relations).
    """
    date_clause = f'[date:"{date_iso}"]' if date_iso else ""
    bbox = f"{lat_min:.6f},{lon_min:.6f},{lat_max:.6f},{lon_max:.6f}"
    return (
        f"[out:json][timeout:{int(timeout_s)}]{date_clause};\n"
        f"(\n"
        f'  way["building"]({bbox});\n'
        f'  relation["building"]({bbox});\n'
        f'  way["building:part"]({bbox});\n'
        f'  relation["building:part"]({bbox});\n'
        f'  relation["type"="building"]({bbox});\n'
        f")->.base;\n"
        f"(\n"
        f"  .base;\n"
        f'  rel(bw.base)["type"="building"];\n'
        f'  rel(bw.base)["type"="multipolygon"]["building"];\n'
        f'  rel(bw.base)["type"="multipolygon"]["building:part"];\n'
        f")->.all_b;\n"
        f"(.all_b; way(r.all_b); rel(r.all_b););\n"
        f"out body;\n"
        f">;\n"
        f"out skel qt;\n"
    )


def _split_bbox_tiles(
    lon_min: float,
    lat_min: float,
    lon_max: float,
    lat_max: float,
    *,
    max_tile_deg: float = 0.02,
) -> list[tuple[float, float, float, float]]:
    nx = max(1, int(math.ceil((lon_max - lon_min) / max_tile_deg)))
    ny = max(1, int(math.ceil((lat_max - lat_min) / max_tile_deg)))
    xs = [lon_min + i * (lon_max - lon_min) / nx for i in range(nx + 1)]
    ys = [lat_min + j * (lat_max - lat_min) / ny for j in range(ny + 1)]
    tiles: list[tuple[float, float, float, float]] = []
    for j in range(ny):
        for i in range(nx):
            tiles.append((xs[i], ys[j], xs[i + 1], ys[j + 1]))
    return tiles


def _validate_overpass_payload(payload: Any) -> None:
    """Apply identical structural and runtime-error checks on cache hits and HTTP responses."""
    if not isinstance(payload, dict) or not isinstance(payload.get("elements"), list):
        raise OverpassFetchError("Malformed Overpass JSON: expected an elements list.")
    if any(not isinstance(el, dict) or not el.get("type") or el.get("id") is None for el in payload["elements"]):
        raise OverpassFetchError("Malformed Overpass element.")
    remark = str(payload.get("remark") or "").strip()
    if not remark:
        return
    low = remark.lower()
    if any(tok in low for tok in ("runtime error", "timed out", "out of memory", "query aborted", "too busy")):
        raise OverpassQuerySizeError(f"Overpass HTTP 200 runtime error remark: {remark}")
    raise OverpassFetchError(f"Unexpected Overpass remark: {remark}")


def _post_overpass_with_retries(
    query: str,
    endpoints: tuple[str, ...],
    *,
    max_retries: int = 4,
    timeout_s: float = 120.0,
    http_post: Callable[..., Any] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[dict[str, Any], str, int, str]:
    post_fn = http_post or requests.post
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    last_err: Exception | None = None

    for attempt in range(max_retries):
        ep = endpoints[attempt % len(endpoints)]
        try:
            resp = post_fn(ep, data={"data": query}, headers=headers, timeout=timeout_s)
            status = int(resp.status_code)
            if status == 429:
                ra = resp.headers.get("Retry-After")
                wait = float(ra) if (ra and str(ra).replace(".", "", 1).isdigit()) else min(30.0, 2.0 ** (attempt + 1))
                last_err = OverpassRateLimitError(f"HTTP 429 from {ep} (Retry-After={ra})")
                if attempt + 1 < max_retries:
                    sleep_fn(wait)
                continue
            if status in (413, 504):
                last_err = OverpassQuerySizeError(f"HTTP {status} oversized/timeout from {ep}")
                if attempt + 1 < max_retries:
                    sleep_fn(min(15.0, 2.0 ** attempt))
                continue
            if status >= 500:
                last_err = OverpassFetchError(f"HTTP {status} server error from {ep}")
                if attempt + 1 < max_retries:
                    sleep_fn(min(15.0, 2.0 ** attempt))
                continue
            if status != 200:
                raise OverpassFetchError(f"Unexpected HTTP {status} from {ep}: {str(getattr(resp, 'text', ''))[:200]}")

            raw_bytes = resp.content if hasattr(resp, "content") and resp.content is not None else resp.text.encode("utf-8")
            payload = resp.json()
            _validate_overpass_payload(payload)
            etag = str(resp.headers.get("ETag") or "")
            return payload, ep, len(raw_bytes), etag
        except (OverpassRateLimitError, OverpassQuerySizeError, OverpassFetchError) as exc:
            last_err = exc
            if isinstance(exc, OverpassQuerySizeError) and "runtime error" in str(exc).lower():
                raise
            if attempt + 1 < max_retries:
                sleep_fn(min(15.0, 2.0 ** attempt))
        except Exception as exc:
            last_err = OverpassFetchError(f"Network/parse error from {ep}: {exc}")
            if attempt + 1 < max_retries:
                sleep_fn(min(10.0, 2.0 ** attempt))

    raise last_err or OverpassFetchError("Overpass fetch failed after max retries.")


def fetch_overpass_buildings(
    lon_min: float,
    lat_min: float,
    lon_max: float,
    lat_max: float,
    cache_dir: pathlib.Path,
    *,
    padding_m: float = 150.0,
    endpoints: tuple[str, ...] = DEFAULT_ENDPOINTS,
    max_tile_deg: float = 0.025,
    date_iso: str | None = None,
    http_post: Callable[..., Any] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[pathlib.Path, LockInputEntry]:
    """Fetch OSM buildings & relations via adaptive tiling with atomic per-tile caching."""
    cache_dir = pathlib.Path(cache_dir)
    tiles_dir = cache_dir / "overpass_tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)

    # Expand AOI by padding_m (conservative degrees approximation)
    lat_c = 0.5 * (lat_min + lat_max)
    dlat = padding_m / 111_000.0
    dlon = padding_m / max(111_000.0 * math.cos(math.radians(lat_c)), 10_000.0)
    p_lo0, p_la0, p_lo1, p_la1 = lon_min - dlon, lat_min - dlat, lon_max + dlon, lat_max + dlat

    approx_w_km = (p_lo1 - p_lo0) * 111.0 * math.cos(math.radians(lat_c))
    approx_h_km = (p_la1 - p_la0) * 111.0
    if max(approx_w_km, approx_h_km) > 10.0:
        warnings.warn(
            f"Requested AOI ({approx_w_km:.1f} km x {approx_h_km:.1f} km) exceeds 10 km; "
            f"public Overpass is intended for neighborhood scales. Consider a local OSM PBF extract for regional domains.",
            UserWarning,
            stacklevel=2,
        )

    pending_tiles = _split_bbox_tiles(p_lo0, p_la0, p_lo1, p_la1, max_tile_deg=max_tile_deg)
    snapshots: list[dict[str, Any]] = []
    tile_meta: list[dict[str, Any]] = []
    resolved_urls: list[str] = []
    etags: dict[str, str] = {}
    total_bytes = 0
    observed_epoch: str | None = date_iso

    queue = list(pending_tiles)
    while queue:
        lo0, la0, lo1, la1 = queue.pop(0)
        q_str = build_overpass_building_query(la0, lo0, la1, lo1, date_iso=date_iso)
        q_hash = sha256_bytes(q_str.encode("utf-8"))[:16]
        tile_cache = tiles_dir / f"tile_{q_hash}.json"

        if tile_cache.exists():
            payload = json.loads(tile_cache.read_text(encoding="utf-8"))
            _validate_overpass_payload(payload)
            ep_used = "cache"
            n_bytes = int(tile_cache.stat().st_size)
            etag = ""
        else:
            try:
                payload, ep_used, n_bytes, etag = _post_overpass_with_retries(
                    q_str, endpoints, http_post=http_post, sleep_fn=sleep_fn
                )
            except OverpassQuerySizeError:
                # Adaptive tile subdivision when a tile is too large/times out!
                if (lo1 - lo0) > 0.004 or (la1 - la0) > 0.004:
                    mx = 0.5 * (lo0 + lo1)
                    my = 0.5 * (la0 + la1)
                    queue = [
                        (lo0, la0, mx, my),
                        (mx, la0, lo1, my),
                        (lo0, my, mx, la1),
                        (mx, my, lo1, la1),
                    ] + queue
                    continue
                raise
            with staged_file(tile_cache) as tmp:
                tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            total_bytes += n_bytes

        if ep_used != "cache" and ep_used not in resolved_urls:
            resolved_urls.append(ep_used)
        if etag:
            etags[q_hash] = etag
        osm3s = payload.get("osm3s") or {}
        if observed_epoch is None and osm3s.get("timestamp_osm_base"):
            observed_epoch = str(osm3s["timestamp_osm_base"])

        elems = payload.get("elements") or []
        snapshots.extend(elems)

        tile_meta.append(
            {
                "tile_hash": q_hash,
                "bbox_lonlat": [round(lo0, 6), round(la0, 6), round(lo1, 6), round(la1, 6)],
                "elements": len(elems),
                "source": ep_used,
            }
        )

    merged_elements = merge_osm_element_snapshots(snapshots)
    del snapshots
    out_path = cache_dir / "osm_buildings_raw.json"
    combined_payload = {
        "generator": f"Geo2CFD/{PACKAGE_VERSION}",
        "osm3s": {"timestamp_osm_base": observed_epoch},
        "elements": [merged_elements[k] for k in sorted(merged_elements.keys())],
    }
    with staged_file(out_path) as tmp_out:
        tmp_out.write_text(json.dumps(combined_payload, ensure_ascii=False), encoding="utf-8")

    req_params = {
        "aoi_lonlat": [lon_min, lat_min, lon_max, lat_max],
        "padding_m": padding_m,
        "max_tile_deg": max_tile_deg,
        "date_iso": date_iso,
    }
    entry = LockInputEntry(
        provider="overpass_osm",
        dataset="openstreetmap_buildings",
        release=observed_epoch or "live",
        path=str(out_path),
        sha256=sha256_file(out_path),
        retrieved_utc=datetime.now(timezone.utc).isoformat(),
        data_epoch=observed_epoch,
        request_params=req_params,
        query_hash=sha256_bytes(json.dumps(req_params, sort_keys=True).encode("utf-8")),
        aoi_lonlat=(lon_min, lat_min, lon_max, lat_max),
        padding_m=padding_m,
        tiles=tile_meta,
        resolved_urls=resolved_urls or list(endpoints[:1]),
        etags=etags,
        bytes_transferred=total_bytes,
        schema_fingerprint="overpass_json_v1:elements[node,way,relation]",
        license="ODbL 1.0",
        attribution="© OpenStreetMap contributors (https://www.openstreetmap.org/copyright)",
    )
    return out_path, entry
