"""Schema-versioned ``inputs.lock.json`` manager for offline-reproducible builds (Astra §4.1)."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import pathlib
from typing import Any


LOCKFILE_SCHEMA_VERSION = "0.1.0"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: pathlib.Path, chunk_size: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class LockInputEntry:
    provider: str
    dataset: str
    release: str
    path: str
    sha256: str
    retrieved_utc: str
    data_epoch: str | None
    request_params: dict[str, Any]
    query_hash: str
    aoi_lonlat: tuple[float, float, float, float]
    padding_m: float
    tiles: list[dict[str, Any]]
    resolved_urls: list[str]
    etags: dict[str, str]
    bytes_transferred: int
    schema_fingerprint: str
    license: str
    attribution: str
    completeness: dict[str, Any] = field(default_factory=lambda: {"status": "complete", "failures": []})

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "dataset": self.dataset,
            "release": self.release,
            "path": self.path,
            "sha256": self.sha256,
            "retrieved_utc": self.retrieved_utc,
            "data_epoch": self.data_epoch,
            "request_params": self.request_params,
            "query_hash": self.query_hash,
            "aoi_lonlat": list(self.aoi_lonlat),
            "padding_m": float(self.padding_m),
            "tiles": self.tiles,
            "resolved_urls": self.resolved_urls,
            "etags": self.etags,
            "bytes_transferred": int(self.bytes_transferred),
            "schema_fingerprint": self.schema_fingerprint,
            "license": self.license,
            "attribution": self.attribution,
            "completeness": self.completeness,
        }


def write_lockfile(
    lock_path: pathlib.Path,
    *,
    project_name: str,
    aoi_lonlat: tuple[float, float, float, float],
    inputs: dict[str, LockInputEntry],
) -> dict[str, Any]:
    payload = {
        "schema_version": LOCKFILE_SCHEMA_VERSION,
        "project_name": project_name,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "aoi_lonlat": list(aoi_lonlat),
        "inputs": {k: v.to_dict() for k, v in sorted(inputs.items())},
    }
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = lock_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(lock_path)
    return payload
