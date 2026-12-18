"""Overture Maps STAC discovery + exact-bbox-overlap Parquet fetcher.

Supports both ``building`` and ``building_part`` feature types, preserves full ``sources``
and ``building_id`` columns, prunes STAC assets by spatial bbox overlap, and records
files scanned, row groups selected, bytes transferred, and schema fingerprint.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import io
import json
import pathlib
import re
from typing import Any, Callable
from urllib.parse import urljoin, urlparse

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import requests

from geo2cfd.fetch.lockfile import LockInputEntry, sha256_bytes, sha256_file, staged_file
from geo2cfd.fetch.overpass import USER_AGENT


OVERTURE_STAC_ROOT = "https://stac.overturemaps.org/catalog.json"
_S3_HTTPS_RE = re.compile(r"^https://([^.]+)\.s3\.([^.]+)\.amazonaws\.com/(.+)$")
_S3_URI_RE = re.compile(r"^s3://([^/]+)/(.+)$")


def _normalize_asset_href(href: str) -> str:
    m = _S3_HTTPS_RE.match(href)
    if m:
        bucket, _region, key = m.group(1), m.group(2), m.group(3)
        return f"s3://{bucket}/{key}"
    return href


def _s3_to_https(url: str, region: str = "us-west-2") -> str:
    m = _S3_URI_RE.match(url)
    if m:
        return f"https://{m.group(1)}.s3.{region}.amazonaws.com/{m.group(2)}"
    return url


class _HTTPRangeFile(io.RawIOBase):
    """Seekable HTTP Range reader for remote GeoParquet files with exact byte-transfer accounting."""

    def __init__(self, url: str, *, session: requests.Session | None = None, timeout_s: float = 60.0) -> None:
        self.url = url
        self._sess = session or requests.Session()
        self._owns_sess = session is None
        self._timeout_s = timeout_s
        self._headers = {"User-Agent": USER_AGENT}
        self._pos = 0
        self.bytes_transferred = 0
        self.range_requests = 0
        self._cache_start = 0
        self._cache_data = b""

        resp = self._sess.head(self.url, headers=self._headers, timeout=self._timeout_s, allow_redirects=True)
        resp.raise_for_status()
        cl = resp.headers.get("Content-Length")
        if cl is None:
            r2 = self._sess.get(self.url, headers={**self._headers, "Range": "bytes=0-0"}, timeout=self._timeout_s)
            r2.raise_for_status()
            cr = r2.headers.get("Content-Range", "")
            self._size = int(cr.split("/")[-1])
        else:
            self._size = int(cl)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new_pos = offset
        elif whence == io.SEEK_CUR:
            new_pos = self._pos + offset
        elif whence == io.SEEK_END:
            new_pos = self._size + offset
        else:
            raise ValueError(f"Unsupported whence={whence}")
        if new_pos < 0:
            raise ValueError("Cannot seek before start of stream")
        self._pos = min(new_pos, self._size)
        return self._pos

    def _fetch_range(self, start: int, end_inclusive: int) -> bytes:
        exp_len = end_inclusive - start + 1
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                r = self._sess.get(
                    self.url,
                    headers={**self._headers, "Range": f"bytes={start}-{end_inclusive}"},
                    timeout=self._timeout_s,
                )
                r.raise_for_status()
                if r.status_code != 206:
                    raise IOError(
                        f"HTTP Range protocol violation for {self.url}: requested bytes={start}-{end_inclusive}, "
                        f"expected HTTP 206 Partial Content but got HTTP {r.status_code}."
                    )
                cr = str(r.headers.get("Content-Range") or "").strip()
                m_cr = re.match(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", cr, flags=re.IGNORECASE)
                if not m_cr:
                    raise IOError(
                        f"HTTP 206 response for {self.url} missing valid Content-Range header (got {cr!r})."
                    )
                r_start, r_end = int(m_cr.group(1)), int(m_cr.group(2))
                r_tot_str = m_cr.group(3)
                expected_end = min(end_inclusive, int(r_tot_str) - 1) if r_tot_str != "*" else end_inclusive
                if r_start != start or r_end != expected_end:
                    raise IOError(
                        f"HTTP Content-Range mismatch for {self.url}: requested {start}-{end_inclusive}, "
                        f"received {r_start}-{r_end}/{r_tot_str}."
                    )
                data = r.content
                if len(data) != (r_end - r_start + 1) or len(data) > exp_len:
                    raise IOError(
                        f"HTTP Range body length mismatch for {self.url}: expected {r_end - r_start + 1} bytes, "
                        f"received {len(data)} bytes."
                    )
                self.bytes_transferred += len(data)
                self.range_requests += 1
                return data
            except requests.RequestException as exc:
                last_exc = exc
                if self._owns_sess:
                    try:
                        self._sess.close()
                    except Exception:
                        pass
                    self._sess = requests.Session()
                if attempt == 3:
                    raise
        raise last_exc or RuntimeError("HTTP Range read failed.")

    def prefetch_window(self, start: int, end_inclusive: int) -> None:
        """Fetch an entire row-group byte window in ONE HTTP Range request into RAM."""
        s = max(0, int(start))
        e = min(self._size - 1, int(end_inclusive))
        if e < s:
            return
        self._cache_data = self._fetch_range(s, e)
        self._cache_start = s

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self._size:
            return b""
        if size is None or size < 0:
            end = self._size - 1
        else:
            if size == 0:
                return b""
            end = min(self._size - 1, self._pos + size - 1)

        c_end = self._cache_start + len(self._cache_data) - 1
        if self._cache_data and self._pos >= self._cache_start and end <= c_end:
            rel0 = self._pos - self._cache_start
            rel1 = end - self._cache_start + 1
            out = self._cache_data[rel0:rel1]
            self._pos += len(out)
            return out

        data = self._fetch_range(self._pos, end)
        self._pos += len(data)
        return data

    def readinto(self, b: bytearray | memoryview) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n

    def close(self) -> None:
        if self._owns_sess:
            self._sess.close()
        super().close()


def _is_parquet_asset(asset: dict[str, Any]) -> bool:
    href = str(asset.get("href") or "").strip()
    if not href:
        return False
    path_lower = urlparse(href).path.lower()
    if path_lower.endswith(".parquet"):
        return True
    media_type = str(asset.get("type") or "").partition(";")[0].strip().lower()
    return media_type in {"application/vnd.apache.parquet", "application/x-parquet", "application/parquet"}


def _pick_single_parquet_asset(assets_dict: dict[str, Any]) -> str | None:
    """Pick one verified Parquet asset URL per STAC item (preferring AWS S3 to avoid duplicate mirrors)."""
    if not isinstance(assets_dict, dict) or not assets_dict:
        return None
    for pref in ("aws", "data", "parquet"):
        asset = assets_dict.get(pref)
        if isinstance(asset, dict) and _is_parquet_asset(asset):
            return _normalize_asset_href(str(asset.get("href") or ""))
    for asset in assets_dict.values():
        if isinstance(asset, dict) and _is_parquet_asset(asset):
            return _normalize_asset_href(str(asset.get("href") or ""))
    return None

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


def _stac_bbox_to_2d(ib: Any) -> tuple[float, float, float, float] | None:
    """Convert a 4-element (2D) or 6-element (3D) STAC/GeoJSON bbox to (xmin, ymin, xmax, ymax)."""
    if not isinstance(ib, (list, tuple)):
        return None
    if len(ib) == 6:
        return (float(ib[0]), float(ib[1]), float(ib[3]), float(ib[4]))
    if len(ib) == 4:
        return (float(ib[0]), float(ib[1]), float(ib[2]), float(ib[3]))
    if len(ib) > 6 and len(ib) % 2 == 0:
        half = len(ib) // 2
        return (float(ib[0]), float(ib[1]), float(ib[half]), float(ib[half + 1]))
    return None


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

    def page(url: str, getter: Callable[..., Any]) -> dict[str, Any]:
        data = getter(url, headers=headers, timeout=timeout_s).json()
        if any(link.get("rel") == "next" for link in data.get("links") or []):
            raise NotImplementedError(f"Paginated STAC catalog is unsupported (next link at {url}).")
        return data

    root = page(stac_root_url, get_fn)
    latest = root.get("latest")
    child_links = [lk for lk in (root.get("links") or []) if lk.get("rel") == "child"]

    target_release = release or (str(latest) if latest else None)
    rel_url = None
    available_releases: list[str] = []
    for lk in child_links:
        href = str(lk.get("href") or "")
        title = str(lk.get("title") or "").strip()
        href_parts = [seg for seg in urlparse(href).path.split("/") if seg]
        if title:
            available_releases.append(title)
        elif href_parts:
            available_releases.append(href_parts[0])
        if target_release and (title == target_release or target_release in href_parts):
            rel_url = urljoin(stac_root_url, href)
            break
    if rel_url is None and release is not None:
        raise RuntimeError(
            f"Requested Overture release {release!r} was not found in STAC catalog {stac_root_url} "
            f"(available: {available_releases[:10]}). Refusing to silently substitute another release."
        )
    if rel_url is None and child_links:
        rel_url = urljoin(stac_root_url, str(child_links[-1]["href"]))
        target_release = str(child_links[-1].get("title") or "latest")
    if rel_url is None:
        raise RuntimeError(f"Could not resolve Overture release from STAC catalog {stac_root_url}")

    rel_cat = page(rel_url, get_fn)
    # Locate buildings theme catalog
    theme_url = None
    for lk in rel_cat.get("links") or []:
        if lk.get("rel") == "child" and "buildings" in str(lk.get("href", "")).lower():
            theme_url = urljoin(rel_url, str(lk["href"]))
            break
    if theme_url is None:
        raise RuntimeError(f"Could not find `buildings` theme under {rel_url}")

    theme_cat = page(theme_url, get_fn)
    target_ft = str(feature_type).strip().lower()
    if target_ft not in ("building", "building_part"):
        raise ValueError(f"Unsupported Overture buildings feature_type={feature_type!r} (expected 'building' or 'building_part').")

    def _matches_exact_collection(lk: dict[str, Any]) -> bool:
        if lk.get("rel") != "child":
            return False
        href = str(lk.get("href") or "")
        segs = [s.lower() for s in urlparse(href).path.split("/") if s and s not in (".", "..")]
        # Exact path segment match (e.g. "building/collection.json", "type=building/catalog.json")
        for seg in segs:
            if seg == target_ft or seg == f"type={target_ft}":
                return True
            if seg.endswith(".json") and seg[:-5] == target_ft:
                return True
        title = str(lk.get("title") or "").strip().lower()
        if title == target_ft:
            return True
        return False

    matched_col_urls: list[str] = []
    for lk in theme_cat.get("links") or []:
        if isinstance(lk, dict) and _matches_exact_collection(lk):
            matched_col_urls.append(urljoin(theme_url, str(lk["href"])))

    if len(matched_col_urls) > 1:
        raise RuntimeError(
            f"Ambiguous Overture STAC collection match for exact feature_type={target_ft!r} under {theme_url}: "
            f"{matched_col_urls}"
        )
    if not matched_col_urls:
        raise RuntimeError(
            f"Could not find exact STAC collection `{target_ft}` under {theme_url} "
            f"(substring fallback is disabled to prevent building/building_part cross-binding)."
        )
    col_url = matched_col_urls[0]

    col = page(col_url, get_fn)
    assets: list[str] = []
    item_urls = [urljoin(col_url, str(lk["href"])) for lk in (col.get("links") or []) if lk.get("rel") == "item"]

    def _inspect_item(item_url: str, getter: Callable[..., Any]) -> str | None:
        item = page(item_url, getter)
        bbox_2d = _stac_bbox_to_2d(item.get("bbox"))
        if bbox_2d is not None and not _bboxes_overlap(bbox_2d, aoi_lonlat):
            return None
        picked_item = _pick_single_parquet_asset(item.get("assets") or {})
        if picked_item is None:
            raise RuntimeError(f"Overlapping Overture STAC item {item_url} has no valid Parquet asset.")
        return _normalize_asset_href(urljoin(item_url, picked_item))

    if item_urls:
        if http_get is None and len(item_urls) > 8:
            with requests.Session() as sess:
                adapter = requests.adapters.HTTPAdapter(pool_connections=24, pool_maxsize=24)
                sess.mount("https://", adapter)
                with ThreadPoolExecutor(max_workers=16) as pool:
                    for hit in pool.map(lambda u: _inspect_item(u, sess.get), item_urls):
                        if hit:
                            assets.append(hit)
        else:
            for u in item_urls:
                hit = _inspect_item(u, get_fn)
                if hit:
                    assets.append(hit)
    else:
        # Direct collection assets fallback ONLY when no STAC items exist
        picked = _pick_single_parquet_asset(col.get("assets") or {})
        if picked:
            assets.append(_normalize_asset_href(urljoin(col_url, picked)))
        else:
            raise RuntimeError(
                f"Overture STAC collection {col_url} exposes neither STAC items nor direct Parquet assets."
            )

    return str(target_release), assets


def _row_group_overlaps_aoi(
    rg_meta: Any,
    col_indices: dict[str, int],
    aoi_lonlat: tuple[float, float, float, float],
) -> bool:
    """Prune Parquet row groups using nested ``bbox.{xmin,xmax,ymin,ymax}`` min/max statistics."""
    lo0, la0, lo1, la1 = aoi_lonlat
    checks = [
        ("bbox.xmin", lambda mn, mx: mn <= lo1),
        ("bbox.xmax", lambda mn, mx: mx >= lo0),
        ("bbox.ymin", lambda mn, mx: mn <= la1),
        ("bbox.ymax", lambda mn, mx: mx >= la0),
    ]
    for cname, pred in checks:
        idx = col_indices.get(cname)
        if idx is None:
            continue
        col_chunk = rg_meta.column(idx)
        stats = col_chunk.statistics
        if stats is None or not stats.has_min_max:
            continue
        try:
            if not pred(float(stats.min), float(stats.max)):
                return False
        except Exception:
            continue
    return True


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

    files_scanned = 0
    row_groups_total = 0
    row_groups_selected = 0
    wire_bytes = 0
    tables: list[pa.Table] = []

    for spath in source_paths_or_urls:
        files_scanned += 1
        is_remote = spath.startswith(("s3://", "https://", "http://")) and filesystem is None
        if is_remote:
            http_url = _s3_to_https(spath) if spath.startswith("s3://") else spath
            with _HTTPRangeFile(http_url) as rfile:
                pf = pq.ParquetFile(rfile, pre_buffer=False)
                schema_arrow = pf.schema_arrow
                avail = set(schema_arrow.names)
                cols = [c for c in desired_cols if c in avail]

                # Build leaf column-name -> index map for bbox row-group statistics pruning
                pq_schema = pf.metadata.schema
                col_indices = {pq_schema.column(k).path: k for k in range(pf.metadata.num_columns)}
                n_rgs = pf.metadata.num_row_groups
                row_groups_total += n_rgs
                keep_rgs = [
                    rg_i
                    for rg_i in range(n_rgs)
                    if _row_group_overlaps_aoi(pf.metadata.row_group(rg_i), col_indices, aoi_lonlat)
                ]
                row_groups_selected += len(keep_rgs)

                # Identify leaf indices belonging to requested top-level columns for 1-GET row-group prefetch
                req_leaf_idxs = [
                    k
                    for k in range(pf.metadata.num_columns)
                    if pq_schema.column(k).path.split(".")[0] in cols
                ]

                for rg_i in keep_rgs:
                    rg_meta = pf.metadata.row_group(rg_i)
                    if req_leaf_idxs:
                        starts, ends = [], []
                        for k in req_leaf_idxs:
                            cc = rg_meta.column(k)
                            c0 = (
                                min(cc.dictionary_page_offset, cc.data_page_offset)
                                if cc.has_dictionary_page
                                else cc.data_page_offset
                            )
                            starts.append(int(c0))
                            ends.append(int(c0) + int(cc.total_compressed_size) - 1)
                        # Coalesce into 1 HTTP Range GET when span is reasonably compact (< 48 MiB)
                        w0, w1 = min(starts), max(ends)
                        if (w1 - w0) <= 48 * 1024 * 1024:
                            rfile.prefetch_window(w0, w1)
                    tbl_rg = pf.read_row_group(rg_i, columns=cols, use_threads=False)
                    if "bbox" in tbl_rg.column_names and len(tbl_rg) > 0:
                        bb = tbl_rg["bbox"]
                        mask = pc.and_(
                            pc.and_(
                                pc.less_equal(pc.struct_field(bb, "xmin"), float(lo1)),
                                pc.greater_equal(pc.struct_field(bb, "xmax"), float(lo0)),
                            ),
                            pc.and_(
                                pc.less_equal(pc.struct_field(bb, "ymin"), float(la1)),
                                pc.greater_equal(pc.struct_field(bb, "ymax"), float(la0)),
                            ),
                        )
                        tbl_rg = tbl_rg.filter(mask)
                    if len(tbl_rg) > 0:
                        tables.append(tbl_rg)
                wire_bytes += rfile.bytes_transferred
        else:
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
        empty_cols: dict[str, pa.Array] = {
            "id": pa.array([], type=pa.string()),
            "geometry": pa.array([], type=pa.binary()),
            "height": pa.array([], type=pa.float64()),
            "num_floors": pa.array([], type=pa.int64()),
            "min_height": pa.array([], type=pa.float64()),
            "min_floor": pa.array([], type=pa.int64()),
            "is_underground": pa.array([], type=pa.bool_()),
            "level": pa.array([], type=pa.int64()),
        }
        if feature_type == "building_part":
            empty_cols["building_id"] = pa.array([], type=pa.string())
        else:
            empty_cols["class"] = pa.array([], type=pa.string())
            empty_cols["subtype"] = pa.array([], type=pa.string())
        combined = pa.table(empty_cols)

    with staged_file(out_parquet_path) as tmp:
        pq.write_table(combined, tmp)

    schema_fp = sha256_bytes(str(combined.schema).encode("utf-8"))[:16]
    req_params = {
        "feature_type": feature_type,
        "aoi_lonlat": list(aoi_lonlat),
        "release": release,
        "coverage_result": "empty" if len(combined) == 0 else "non_empty",
    }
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
        tiles=[
            {
                "files_scanned": files_scanned,
                "row_groups_total": row_groups_total,
                "row_groups_selected": row_groups_selected,
                "rows_kept": len(combined),
            }
        ],
        resolved_urls=list(source_paths_or_urls),
        etags={},
        bytes_transferred=wire_bytes if wire_bytes > 0 else int(out_parquet_path.stat().st_size),
        schema_fingerprint=schema_fp,
        license="ODbL 1.0 (with upstream source attributions)",
        attribution="© Overture Maps Foundation and upstream contributors (https://docs.overturemaps.org/guides/buildings/)",
    )
    return out_parquet_path, entry
