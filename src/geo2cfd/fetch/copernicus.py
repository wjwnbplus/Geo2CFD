"""Copernicus GLO-30 COG DSM fetcher reading native raster transforms.

Explicitly tags every materialized GeoTIFF with ``GEO2CFD_SURFACE_TYPE=dsm`` and Copernicus
attribution so the P0 DSM guardrail ALWAYS recognizes it (never mistaken for bare-earth DTM).
Distinguishes HTTP 404 missing ocean tiles from HTTP 5xx failures and corrupt tiles.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import pathlib
from typing import Any, Callable

import numpy as np
import rasterio
from rasterio.merge import merge as rio_merge
import requests

from geo2cfd.fetch.lockfile import LockInputEntry, sha256_bytes, sha256_file, staged_file
from geo2cfd.fetch.overpass import USER_AGENT


COPERNICUS_GLO30_BASE_URL = "https://copernicus-dem-30m.s3.amazonaws.com"


def copernicus_tile_name(lat_floor: int, lon_floor: int) -> str:
    ns = "N" if lat_floor >= 0 else "S"
    ew = "E" if lon_floor >= 0 else "W"
    return f"Copernicus_DSM_COG_10_{ns}{abs(lat_floor):02d}_00_{ew}{abs(lon_floor):03d}_00_DEM"


def copernicus_tile_url(lat_floor: int, lon_floor: int, base_url: str = COPERNICUS_GLO30_BASE_URL) -> str:
    tname = copernicus_tile_name(lat_floor, lon_floor)
    return f"{base_url.rstrip('/')}/{tname}/{tname}.tif"


def fetch_copernicus_glo30_dsm(
    lon_min: float,
    lat_min: float,
    lon_max: float,
    lat_max: float,
    cache_dir: pathlib.Path,
    *,
    base_url: str = COPERNICUS_GLO30_BASE_URL,
    http_get: Callable[..., Any] | None = None,
    timeout_s: float = 60.0,
) -> tuple[pathlib.Path, LockInputEntry]:
    """Download intersecting Copernicus GLO-30 COG tiles and mosaic using their NATIVE GeoTIFF transforms."""
    get_fn = http_get or requests.get
    cache_dir = pathlib.Path(cache_dir)
    tile_dir = cache_dir / "copernicus_tiles"
    tile_dir.mkdir(parents=True, exist_ok=True)

    lat0 = int(math.floor(lat_min))
    lat1 = int(math.floor(lat_max))
    lon0 = int(math.floor(lon_min))
    lon1 = int(math.floor(lon_max))

    local_tiles: list[pathlib.Path] = []
    tile_records: list[dict[str, Any]] = []
    resolved_urls: list[str] = []
    etags: dict[str, str] = {}
    failures: list[dict[str, Any]] = []
    total_bytes = 0

    for la in range(lat0, lat1 + 1):
        for lo in range(lon0, lon1 + 1):
            tname = copernicus_tile_name(la, lo)
            url = copernicus_tile_url(la, lo, base_url=base_url)
            resolved_urls.append(url)
            tpath = tile_dir / f"{tname}.tif"

            if not tpath.exists():
                resp = get_fn(url, headers={"User-Agent": USER_AGENT}, timeout=timeout_s)
                code = int(resp.status_code)
                if code == 404:
                    tile_records.append({"tile": tname, "status": "missing_tile_or_ocean_404"})
                    continue
                if code != 200:
                    failures.append({"tile": tname, "url": url, "http_status": code})
                    raise RuntimeError(f"Copernicus GLO-30 tile fetch error HTTP {code} for {url}")
                content = resp.content
                with staged_file(tpath) as tmp:
                    tmp.write_bytes(content)
                total_bytes += len(content)
                if resp.headers.get("ETag"):
                    etags[tname] = str(resp.headers["ETag"])

            # Validate native GeoTIFF readability & transform directly from file
            try:
                with rasterio.open(tpath) as src:
                    tf = src.transform
                    tile_records.append(
                        {
                            "tile": tname,
                            "status": "ok",
                            "width": src.width,
                            "height": src.height,
                            "crs": str(src.crs),
                            "native_transform_6": list(tf)[:6],
                        }
                    )
                local_tiles.append(tpath)
            except Exception as exc:
                failures.append({"tile": tname, "error": f"corrupt_geotiff:{exc}"})
                raise RuntimeError(f"Corrupt Copernicus GeoTIFF tile {tname}: {exc}") from exc

    if not local_tiles:
        raise RuntimeError("No Copernicus GLO-30 tiles available for requested AOI (all 404/ocean).")

    srcs = [rasterio.open(p) for p in local_tiles]
    try:
        mosaic, out_tf = rio_merge(srcs, nodata=np.nan)
        out_crs = srcs[0].crs
    finally:
        for s in srcs:
            s.close()

    out_path = cache_dir / "copernicus_glo30_dsm.tif"
    with staged_file(out_path) as tmp_out:
        with rasterio.open(
            tmp_out,
            "w",
            driver="GTiff",
            height=mosaic.shape[1],
            width=mosaic.shape[2],
            count=1,
            dtype="float32",
            crs=out_crs,
            transform=out_tf,
            nodata=np.nan,
            compress="deflate",
        ) as dst:
            dst.write(mosaic[0].astype(np.float32), 1)
            dst.update_tags(
                GEO2CFD_SURFACE_TYPE="dsm",
                TIFFTAG_IMAGEDESCRIPTION="Copernicus GLO-30 DSM (EGM2008 orthometric; NOT bare-earth DTM)",
                VERTICAL_DATUM="EPSG:3855 (EGM2008)",
            )

    req_params = {"aoi_lonlat": [lon_min, lat_min, lon_max, lat_max], "base_url": base_url}
    entry = LockInputEntry(
        provider="copernicus_aws_cog",
        dataset="copernicus_glo30_dsm",
        release="GLO-30_COG",
        path=str(out_path),
        sha256=sha256_file(out_path),
        retrieved_utc=datetime.now(timezone.utc).isoformat(),
        data_epoch="2010-2018",
        request_params=req_params,
        query_hash=sha256_bytes(json.dumps(req_params, sort_keys=True).encode("utf-8")),
        aoi_lonlat=(lon_min, lat_min, lon_max, lat_max),
        padding_m=0.0,
        tiles=tile_records,
        resolved_urls=resolved_urls,
        etags=etags,
        bytes_transferred=total_bytes,
        schema_fingerprint="geotiff_float32_band1_egm2008_dsm",
        license="Copernicus DEM Free-Use Terms",
        attribution="© DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA",
        completeness={"status": "complete" if not failures else "partial", "failures": failures},
    )
    return out_path, entry
