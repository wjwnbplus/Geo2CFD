"""Overture Maps STAC discovery + exact-bbox-overlap Parquet fetcher (Astra audit §4.3).

Supports both ``building`` and ``building_part`` feature types, preserves full ``sources``
and ``building_id`` columns, prunes STAC assets by spatial bbox overlap, and records
files scanned, row groups selected, bytes transferred, and schema fingerprint.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import pathlib
from typing import Any, Callable
from urllib.parse import urljoin

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.fs as pafs
import pyarrow.parquet as pq
import requests

from geo2cfd.fetch.lockfile import LockInputEntry, sha256_bytes, sha256_file
from geo2cfd.fetch.overpass import USER_AGENT


OVERTURE_STAC_ROOT = "https://stac.overturemaps.org/catalog.json"

OVERTURE_BUILDING_COLUMNS = [
    "id",
    "geometry",
    "bbox",
    "height",
    "num_floors",
    "num_floors_underground",
    "min_height",
    "min_floor",
    "is_underground",
    "level",
    "class",
    "subtype",
    "names",
    "sources",
]

OVERTURE_PART_COLUMNS = [
    "id",
    "building_id",
    "geometry",
    "bbox",
    "height",
    "num_floors",
    "num_floors_underground",
    "min_height",
    "min_floor",
    "is_underground",
    "level",
    "names",
    "sources",
]


def _bboxes_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    return (a[0] <= b[2]) and (a[2] >= b[0]) and (a[1] <= b[3]) and (a[3] >= b[1])


def discover_overture_stac_assets(
    feature_type: str,
    aoi_lonlat: tuple[float, float, float, float],
    *,
    release: str | None = None,
    stac_root_url: str = OVERTURE_STAC_ROOT,
    http_get: Callable[..., Any] | None = None,
    timeout_s: float = 30.0,
) -> tuple[str, list[str]]:
    """Walk Overture STAC catalog to find release and matching GeoParquet asset URLs overlapping AOI."""
    get_fn = http_get or requests.get
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}

    root = get_fn(stac_root_url, headers=headers, timeout=timeout_s).json()
    latest = root.get("latest")
    child_links = [lk for lk in (root.get("links") or []) if lk.get("rel") == "child"]

    target_release = release or (str(latest) if latest else None)
    rel_url = None
    for lk in child_links:
        href = str(lk.get("href") or "")
        title = str(lk.get("title") or "")
        if target_release and (target_release in href or target_release == title):
            rel_url = urljoin(stac_root_url, href)
            break
    if rel_url is None and child_links:
        rel_url = urljoin(stac_root_url, str(child_links[-1]["href"]))
        target_release = str(child_links[-1].get("title") or "latest")
    if rel_url is None:
        raise RuntimeError(f"Could not resolve Overture release from STAC catalog {stac_root_url}")

    rel_cat = get_fn(rel_url, headers=headers, timeout=timeout_s).json()
    # Locate buildings theme catalog
    theme_url = None
    for lk in rel_cat.get("links") or []:
        if lk.get("rel") == "child" and "buildings" in str(lk.get("href", "")).lower():
            theme_url = urljoin(rel_url, str(lk["href"]))
            break
    if theme_url is None:
        raise RuntimeError(f"Could not find `buildings` theme under {rel_url}")

    theme_cat = get_fn(theme_url, headers=headers, timeout=timeout_s).json()
    col_url = None
    for lk in theme_cat.get("links") or []:
        href = str(lk.get("href") or "")
        if lk.get("rel") == "child" and f"/{feature_type}/" in f"/{href.strip('/')}/":
            col_url = urljoin(theme_url, href)
            break
    if col_url is None:
        for lk in theme_cat.get("links") or []:
            href = str(lk.get("href") or "")
            if lk.get("rel") == "child" and feature_type in href:
                col_url = urljoin(theme_url, href)
                break
    if col_url is None:
        raise RuntimeError(f"Could not find collection `{feature_type}` under {theme_url}")

    col = get_fn(col_url, headers=headers, timeout=timeout_s).json()
    assets: list[str] = []
    # Support both item-based STAC collections and direct assets
    for lk in col.get("links") or []:
        if lk.get("rel") != "item":
            continue
        item_url = urljoin(col_url, str(lk["href"]))
        item = get_fn(item_url, headers=headers, timeout=timeout_s).json()
        ib = item.get("bbox")
        if ib and len(ib) >= 4:
            if not _bboxes_overlap((float(ib[0]), float(ib[1]), float(ib[2]), float(ib[3])), aoi_lonlat):
                continue
        for asset in (item.get("assets") or {}).values():
            href = str(asset.get("href") or "")
            if href.endswith(".parquet") or "parquet" in str(asset.get("type", "")).lower():
                assets.append(href)

    # Direct collection assets fallback
    if not assets:
        for asset in (col.get("assets") or {}).values():
            href = str(asset.get("href") or "")
            if href:
                assets.append(href)

    return str(target_release), assets


def extract_overture_parquet_subset(
    source_paths_or_urls: list[str],
    aoi_lonlat: tuple[float, float, float, float],
    out_parquet_path: pathlib.Path,
    *,
    feature_type: str = "building",
    release: str = "unknown",
    filesystem: Any | None = None,
) -> tuple[pathlib.Path, LockInputEntry]:
    """Stream-filter Overture GeoParquet files with exact bbox overlap into a local cached Parquet."""
    out_parquet_path = pathlib.Path(out_parquet_path)
    out_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    lo0, la0, lo1, la1 = aoi_lonlat

    desired_cols = OVERTURE_PART_COLUMNS if feature_type == "building_part" else OVERTURE_BUILDING_COLUMNS

    if filesystem is None and source_paths_or_urls and source_paths_or_urls[0].startswith("s3://"):
        filesystem = pafs.S3FileSystem(anonymous=True, region="us-west-2")
        clean_paths = [p[5:] if p.startswith("s3://") else p for p in source_paths_or_urls]
    else:
        clean_paths = list(source_paths_or_urls)

    files_scanned = 0
    row_groups_selected = 0
    tables: list[pa.Table] = []

    for spath in clean_paths:
        files_scanned += 1
        dataset = ds.dataset(spath, format="parquet", filesystem=filesystem)
        avail = set(dataset.schema.names)
        cols = [c for c in desired_cols if c in avail]
        flt = None
        if "bbox" in avail and hasattr(dataset.schema.field("bbox").type, "get_field_index"):
            flt = (
                (ds.field("bbox", "xmin") <= float(lo1))
                & (ds.field("bbox", "xmax") >= float(lo0))
                & (ds.field("bbox", "ymin") <= float(la1))
                & (ds.field("bbox", "ymax") >= float(la0))
            )
        scanner = dataset.scanner(columns=cols, filter=flt)
        batches = list(scanner.to_batches())
        if batches:
            row_groups_selected += len(batches)
            tables.append(pa.Table.from_batches(batches))

    if tables:
        combined = pa.concat_tables(tables, promote_options="default")
    else:
        combined = pa.table({"id": pa.array([], type=pa.string()), "geometry": pa.array([], type=pa.binary())})

    tmp = out_parquet_path.with_suffix(".tmp")
    pq.write_table(combined, tmp)
    tmp.replace(out_parquet_path)

    schema_fp = sha256_bytes(str(combined.schema).encode("utf-8"))[:16]
    req_params = {"feature_type": feature_type, "aoi_lonlat": list(aoi_lonlat), "release": release}
    entry = LockInputEntry(
        provider="overture_maps",
        dataset=f"overture_{feature_type}",
        release=release,
        path=str(out_parquet_path),
        sha256=sha256_file(out_parquet_path),
        retrieved_utc=datetime.now(timezone.utc).isoformat(),
        data_epoch=release,
        request_params=req_params,
        query_hash=sha256_bytes(json.dumps(req_params, sort_keys=True).encode("utf-8")),
        aoi_lonlat=aoi_lonlat,
        padding_m=0.0,
        tiles=[{"files_scanned": files_scanned, "row_groups_selected": row_groups_selected, "rows_kept": len(combined)}],
        resolved_urls=list(source_paths_or_urls),
        etags={},
        bytes_transferred=int(out_parquet_path.stat().st_size),
        schema_fingerprint=schema_fp,
        license="ODbL 1.0 (with upstream source attributions)",
        attribution="© Overture Maps Foundation and upstream contributors (https://docs.overturemaps.org/guides/buildings/)",
    )
    return out_parquet_path, entry
