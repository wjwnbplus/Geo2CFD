"""Schema-versioned ``inputs.lock.json`` manager for offline-reproducible builds."""
from __future__ import annotations

from contextlib import contextmanager
import tempfile
from typing import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import pathlib
from typing import Any


LOCKFILE_SCHEMA_VERSION = "0.1.0"


@contextmanager
def staged_file(target: pathlib.Path) -> Iterator[pathlib.Path]:
    """Reserve a unique sibling exclusively and publish only a successful write."""
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp", delete=False) as f:
        tmp = pathlib.Path(f.name)
    try:
        yield tmp
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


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


def make_local_lock_entry(
    key: str,
    file_path: pathlib.Path,
    *,
    lock_dir: pathlib.Path,
    aoi_lonlat: tuple[float, float, float, float],
    dataset: str | None = None,
    license_str: str = "User-supplied local file (verify upstream license)",
    attribution: str = "Local user-supplied file; verify upstream attribution.",
) -> LockInputEntry:
    """Create a verified LockInputEntry for an explicit local file referenced in project.yaml."""
    resolved = pathlib.Path(file_path).resolve()
    if not resolved.exists() or not resolved.is_file():
        raise FileNotFoundError(f"Configured local input '{key}' not found: {resolved}")
    lock_base = pathlib.Path(lock_dir).resolve()
    try:
        rel_str = resolved.relative_to(lock_base).as_posix()
    except ValueError:
        rel_str = str(resolved)
    digest = sha256_file(resolved)
    size_bytes = int(resolved.stat().st_size)
    return LockInputEntry(
        provider="local_file",
        dataset=dataset or f"local:{key}",
        release="local",
        path=rel_str,
        sha256=digest,
        retrieved_utc=datetime.now(timezone.utc).isoformat(),
        data_epoch=None,
        request_params={"local_key": key},
        query_hash=digest,
        aoi_lonlat=aoi_lonlat,
        padding_m=0.0,
        tiles=[],
        resolved_urls=[],
        etags={},
        bytes_transferred=size_bytes,
        schema_fingerprint=resolved.suffix.lower().lstrip("."),
        license=license_str,
        attribution=attribution,
        completeness={"status": "complete", "failures": []},
    )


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
    with staged_file(lock_path) as tmp:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload
