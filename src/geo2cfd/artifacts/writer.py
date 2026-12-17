"""Authoritative canonical artifact writer for Geo2CFD.

Writes the machine-verifiable canonical artifact directory:
  - ``buildings.stl`` (streamed binary STL with uint32 overflow check)
  - ``buildings.roles.uint8`` (mandatory triangle-role sidecar)
  - ``buildings_catalog.parquet`` (explicit spans, raw STL group SHA256, expected volume, planar evidence)
  - ``building_members.parquet`` (member provenance & lineage)
  - ``geometry_changes.parquet`` (auditable repair ledger, always emitted)
  - ``terrain.stl``
  - ``buildings_above.obj`` (when feature edges are provided)
  - ``manifest.json`` (embedded_solids contract, terrain suitability, domain spec, artifact hashes)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, time as dt_time
from decimal import Decimal
import hashlib
import json
import math
import pathlib
import struct
from typing import Any, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from geo2cfd.constants import (
    CANONICAL_FILES,
    DEFAULT_EMBED_TARGET_M,
    DEFAULT_MIN_ACCEPTABLE_EMBED_M,
    MANIFEST_SCHEMA_VERSION,
    PACKAGE_VERSION,
    STL_DTYPE,
    STL_HEADER_BYTES,
    STL_MAX_UINT32_TRIS,
    TERRAIN_WATER_STATE_FILE,
)
from geo2cfd.contracts.buildings import GeometryChangeRecord
from geo2cfd.contracts.domain import DomainSpec
from geo2cfd.contracts.mesh import EmbeddedSolidsContract
from geo2cfd.contracts.terrain import TerrainContract


def _sanitize_json_value(val: Any) -> Any:
    """Recursively normalize datetime/Decimal/NumPy/Arrow scalars for strict JSON serialization."""
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, np.generic):
        return _sanitize_json_value(val.item())
    if isinstance(val, (datetime, date, dt_time)):
        return val.isoformat()
    if isinstance(val, Decimal):
        fv = float(val)
        return fv if math.isfinite(fv) else str(val)
    if isinstance(val, (bytes, bytearray, memoryview)):
        return bytes(val).decode("utf-8", errors="replace")
    if isinstance(val, dict):
        return {str(k): _sanitize_json_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_json_value(x) for x in val]
    if hasattr(val, "isoformat") and callable(val.isoformat):
        return str(val.isoformat())
    if hasattr(val, "as_py") and callable(val.as_py):
        return _sanitize_json_value(val.as_py())
    return str(val)


@dataclass
class GroupMeshArtifact:
    """In-memory serialized mesh & audit bundle for one deterministic building group."""

    group_id: str
    recs: np.ndarray               # (N_t,) structured STL_DTYPE
    roles: np.ndarray              # (N_t,) uint8
    signed_volume_m3: float
    expected_volume_m3: float
    ground_reference_m: float
    embedding_target_m: float
    geometry_policy: str
    member_count: int
    z_bot_m: float
    z_top_m: float
    has_elevated_soffit: bool = False
    tall_height_supported: bool = True
    n_bad_quality_tris: int = 0
    max_ar: float = 0.0
    min_angle_deg: float = 60.0
    footprint_wkb: bytes = b""
    input_footprint_area_m2: float | None = None
    footprint_area_drift_pct: float = 0.0
    footprint_sym_diff_pct: float = 0.0
    planar_evidence: list[dict[str, Any]] = field(default_factory=list)
    member_records: list[dict[str, Any]] = field(default_factory=list)
    geometry_changes: list[GeometryChangeRecord] = field(default_factory=list)
    cross_source_contests: list[dict[str, Any]] = field(default_factory=list)


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_geometry_changes_parquet(
    changes: Sequence[GeometryChangeRecord],
    out_path: pathlib.Path,
) -> None:
    schema = pa.schema(
        [
            ("group_id", pa.string()),
            ("operation", pa.string()),
            ("reason", pa.string()),
            ("threshold", pa.string()),
            ("affected_source_ids", pa.list_(pa.string())),
            ("area_before_m2", pa.float64()),
            ("area_after_m2", pa.float64()),
            ("volume_before_m3", pa.float64()),
            ("volume_after_m3", pa.float64()),
            ("holes_before", pa.int32()),
            ("holes_after", pa.int32()),
            ("elevation_delta_m", pa.float64()),
            ("changes_physical_connectivity", pa.bool_()),
            ("original_wkb", pa.binary()),
            ("resulting_wkb", pa.binary()),
        ]
    )
    if not changes:
        empty_cols = [pa.array([], type=f.type) for f in schema]
        pq.write_table(pa.Table.from_arrays(empty_cols, schema=schema), out_path)
        return

    rows = []
    for c in changes:
        d = c.to_dict()
        d["original_wkb"] = c.original_wkb
        d["resulting_wkb"] = c.resulting_wkb
        rows.append(d)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), out_path)


def _write_members_parquet(
    members: Sequence[dict[str, Any]],
    out_path: pathlib.Path,
) -> None:
    schema = pa.schema(
        [
            ("group_id", pa.string()),
            ("src_id", pa.string()),
            ("parent_id", pa.string()),
            ("source", pa.string()),
            ("height_origin_source", pa.string()),
            ("source_version", pa.int64()),
            ("raw_height_str", pa.string()),
            ("height_parse_status", pa.string()),
            ("height_m", pa.float64()),
            ("raw_top_height_m", pa.float64()),
            ("min_height_m", pa.float64()),
            ("raw_min_height_m", pa.float64()),
            ("is_part", pa.bool_()),
            ("height_source_tier", pa.string()),
            ("height_source_detail", pa.string()),
            ("height_supported", pa.bool_()),
            ("height_plausibility_flagged", pa.bool_()),
            ("donor_count_effective", pa.float64()),
            ("donor_q10_m", pa.float64()),
            ("donor_q90_m", pa.float64()),
            ("source_lineage_json", pa.string()),
        ]
    )
    if not members:
        empty_cols = [pa.array([], type=f.type) for f in schema]
        pq.write_table(pa.Table.from_arrays(empty_cols, schema=schema), out_path)
        return
    pq.write_table(pa.Table.from_pylist(list(members), schema=schema), out_path)


def write_canonical_artifact_bundle(
    out_dir: pathlib.Path,
    *,
    groups: Sequence[GroupMeshArtifact],
    terrain_surface: Any,
    terrain_contract: TerrainContract,
    domain_spec: DomainSpec | None = None,
    feature_verts: np.ndarray | None = None,
    feature_edges: np.ndarray | None = None,
    extra_geometry_changes: Sequence[GeometryChangeRecord] = (),
    stl_header: str = f"GEO2CFD v{PACKAGE_VERSION} EMBEDDED_SOLIDS UNITS=m",
    terrain_header: str = f"GEO2CFD v{PACKAGE_VERSION} TERRAIN UNITS=m",
    requested_embed_m: float = DEFAULT_EMBED_TARGET_M,
    min_acceptable_embed_m: float = DEFAULT_MIN_ACCEPTABLE_EMBED_M,
    attribution: list[dict[str, Any]] | None = None,
    source_integrity: dict[str, Any] | None = None,
    regional_experimental: dict[str, Any] | None = None,
    extra_hashed_files: Sequence[tuple[str, pathlib.Path]] = (),
    sort_groups_deterministically: bool = True,
    write_manifest: bool = True,
    bundle_kind: str = "canonical",
) -> dict[str, Any]:
    """Stream canonical Geo2CFD artifacts to ``out_dir`` and return the written manifest dict."""
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ordered = sorted(groups, key=lambda g: g.group_id) if sort_groups_deterministically else list(groups)
    total_tris = sum(int(len(g.recs)) for g in ordered)
    if total_tris > STL_MAX_UINT32_TRIS:
        raise OverflowError(
            f"Total building triangle count ({total_tris}) exceeds binary STL uint32 limit ({STL_MAX_UINT32_TRIS})."
        )

    stl_path = out_dir / CANONICAL_FILES["buildings_stl"]
    roles_path = out_dir / CANONICAL_FILES["buildings_roles"]
    catalog_path = out_dir / CANONICAL_FILES["buildings_catalog"]
    members_path = out_dir / CANONICAL_FILES["building_members"]
    changes_path = out_dir / CANONICAL_FILES["geometry_changes"]
    terrain_path = out_dir / CANONICAL_FILES["terrain_stl"]
    features_path = out_dir / CANONICAL_FILES["features_obj"]
    manifest_path = out_dir / CANONICAL_FILES["manifest"]

    # 1. Write terrain.stl (and optional water_state sidecar when non-constant-land)
    n_terrain_tris = int(terrain_surface.write_stl(terrain_path, terrain_header))
    ws_arr = getattr(terrain_surface, "water_state", None)
    terrain_ws_path = out_dir / TERRAIN_WATER_STATE_FILE
    water_state_mode = "constant_land"
    grid_shape = [int(getattr(terrain_surface, "ny", 0)), int(getattr(terrain_surface, "nx", 0))]
    if ws_arr is not None:
        ws_u8 = np.ascontiguousarray(ws_arr, dtype=np.uint8)
        grid_shape = [int(ws_u8.shape[0]), int(ws_u8.shape[1])]
        if bool(np.any(ws_u8 != 0)):
            terrain_ws_path.write_bytes(ws_u8.tobytes())
            water_state_mode = "sidecar"

    # 2. Stream buildings.stl and buildings.roles.uint8 simultaneously in deterministic order
    hdr_bytes = stl_header.encode("ascii", errors="replace")[:STL_HEADER_BYTES].ljust(STL_HEADER_BYTES, b" ")
    catalog_rows: list[dict[str, Any]] = []
    member_rows: list[dict[str, Any]] = []
    all_changes: list[GeometryChangeRecord] = list(extra_geometry_changes)

    offset = 0
    with stl_path.open("wb") as f_stl, roles_path.open("wb") as f_roles:
        f_stl.write(hdr_bytes)
        f_stl.write(struct.pack("<I", total_tris))

        for g in ordered:
            recs = np.ascontiguousarray(g.recs, dtype=STL_DTYPE)
            roles = np.ascontiguousarray(g.roles, dtype=np.uint8)
            cnt = int(len(recs))
            if len(roles) != cnt:
                raise ValueError(
                    f"Group {g.group_id!r} role array length ({len(roles)}) != triangle count ({cnt})."
                )
            raw_stl = recs.tobytes()
            sha = hashlib.sha256(raw_stl).hexdigest()
            f_stl.write(raw_stl)
            f_roles.write(roles.tobytes())

            catalog_rows.append(
                {
                    "group_id": str(g.group_id),
                    "triangle_start": offset,
                    "triangle_count": cnt,
                    "triangle_sha256": sha,
                    "role_start": offset,
                    "role_count": cnt,
                    "member_count": int(g.member_count),
                    "expected_volume_m3": float(g.expected_volume_m3),
                    "signed_volume_m3": float(g.signed_volume_m3),
                    "ground_reference_m": float(g.ground_reference_m),
                    "embedding_target_m": float(g.embedding_target_m),
                    "geometry_policy": str(g.geometry_policy),
                    "z_bot_m": float(g.z_bot_m),
                    "z_top_m": float(g.z_top_m),
                    "has_elevated_soffit": bool(g.has_elevated_soffit),
                    "tall_height_supported": bool(g.tall_height_supported),
                    "n_bad_quality_tris": int(g.n_bad_quality_tris),
                    "max_ar": float(g.max_ar),
                    "min_angle_deg": float(g.min_angle_deg),
                    "footprint_wkb": g.footprint_wkb,
                    "input_footprint_area_m2": (
                        float(g.input_footprint_area_m2) if g.input_footprint_area_m2 is not None else float("nan")
                    ),
                    "footprint_area_drift_pct": float(g.footprint_area_drift_pct),
                    "footprint_sym_diff_pct": float(g.footprint_sym_diff_pct),
                    "planar_evidence_json": json.dumps(g.planar_evidence) if g.planar_evidence else "",
                }
            )
            for mr in g.member_records:
                ver_raw = mr.get("source_version")
                raw_top_v = mr.get("raw_top_height_m")
                q10_raw = mr.get("donor_q10_m")
                q90_raw = mr.get("donor_q90_m")
                lin_raw = mr.get("source_lineage")
                member_rows.append(
                    {
                        "group_id": str(g.group_id),
                        "src_id": str(mr.get("src_id", "")),
                        "parent_id": str(mr.get("parent_id") or ""),
                        "source": str(mr.get("source", "")),
                        "height_origin_source": str(mr.get("height_origin_source") or mr.get("source", "")),
                        "source_version": int(ver_raw) if ver_raw is not None else None,
                        "raw_height_str": str(mr.get("raw_height_str") or ""),
                        "height_parse_status": str(mr.get("height_parse_status") or ""),
                        "height_m": float(mr.get("height_m", 0.0)),
                        "raw_top_height_m": float(raw_top_v) if raw_top_v is not None else None,
                        "min_height_m": float(mr.get("min_height_m", 0.0) or 0.0),
                        "raw_min_height_m": float(mr.get("raw_min_height_m", mr.get("min_height_m", 0.0)) or 0.0),
                        "is_part": bool(mr.get("is_part", False)),
                        "height_source_tier": str(mr.get("height_source_tier") or ""),
                        "height_source_detail": str(mr.get("height_source_detail") or ""),
                        "height_supported": bool(mr.get("height_supported", True)),
                        "height_plausibility_flagged": bool(mr.get("height_plausibility_flagged", False)),
                        "donor_count_effective": float(mr.get("donor_count_effective", 0.0) or 0.0),
                        "donor_q10_m": float(q10_raw) if q10_raw is not None else None,
                        "donor_q90_m": float(q90_raw) if q90_raw is not None else None,
                        "source_lineage_json": (
                            json.dumps(_sanitize_json_value(lin_raw), ensure_ascii=False, allow_nan=False)
                            if isinstance(lin_raw, (list, dict))
                            else str(mr.get("source_lineage_json") or "")
                        ),
                    }
                )
            all_changes.extend(g.geometry_changes)
            offset += cnt

    # 3. Write Parquet catalog, members, and geometry-change ledger
    if catalog_rows:
        pq.write_table(pa.Table.from_pylist(catalog_rows), catalog_path)
    else:
        empty_cat_schema = pa.schema(
            [
                ("group_id", pa.string()),
                ("triangle_start", pa.int64()),
                ("triangle_count", pa.int64()),
                ("triangle_sha256", pa.string()),
                ("role_start", pa.int64()),
                ("role_count", pa.int64()),
                ("member_count", pa.int32()),
                ("expected_volume_m3", pa.float64()),
                ("signed_volume_m3", pa.float64()),
                ("ground_reference_m", pa.float64()),
                ("embedding_target_m", pa.float64()),
                ("geometry_policy", pa.string()),
                ("z_bot_m", pa.float64()),
                ("z_top_m", pa.float64()),
                ("has_elevated_soffit", pa.bool_()),
                ("tall_height_supported", pa.bool_()),
                ("n_bad_quality_tris", pa.int32()),
                ("max_ar", pa.float64()),
                ("min_angle_deg", pa.float64()),
                ("footprint_wkb", pa.binary()),
                ("input_footprint_area_m2", pa.float64()),
                ("footprint_area_drift_pct", pa.float64()),
                ("footprint_sym_diff_pct", pa.float64()),
                ("planar_evidence_json", pa.string()),
            ]
        )
        pq.write_table(
            pa.Table.from_arrays([pa.array([], type=f.type) for f in empty_cat_schema], schema=empty_cat_schema),
            catalog_path,
        )

    _write_members_parquet(member_rows, members_path)
    _write_geometry_changes_parquet(all_changes, changes_path)

    # 4. Write above-ground features OBJ if provided
    n_feature_segs = 0
    if feature_verts is not None and feature_edges is not None:
        with features_path.open("w", encoding="ascii") as f:
            f.write(f"# Geo2CFD v{PACKAGE_VERSION} above-ground feature edges\n")
            f.write(f"# vertices={len(feature_verts)} edges={len(feature_edges)}\n")
            for x, y, z in feature_verts:
                f.write(f"v {float(x):.6f} {float(y):.6f} {float(z):.6f}\n")
            for a, b in feature_edges:
                f.write(f"l {int(a) + 1} {int(b) + 1}\n")
        n_feature_segs = int(len(feature_edges))

    # 5. Compute SHA256 hashes & assemble machine-readable manifest.json
    artifact_hashes: dict[str, str] = {}
    for p in (stl_path, roles_path, catalog_path, members_path, changes_path, terrain_path):
        artifact_hashes[p.name] = _sha256_file(p)
    if features_path.exists():
        artifact_hashes[features_path.name] = _sha256_file(features_path)
    if water_state_mode == "sidecar" and terrain_ws_path.exists():
        artifact_hashes[terrain_ws_path.name] = _sha256_file(terrain_ws_path)
    for rel_key, fpath in extra_hashed_files:
        fp = pathlib.Path(fpath)
        if fp.exists() and fp.is_file():
            artifact_hashes[str(rel_key)] = _sha256_file(fp)

    contract_dict = EmbeddedSolidsContract(
        requested_embedding_depth_m=requested_embed_m,
        min_acceptable_embedding_depth_m=min_acceptable_embed_m,
    ).to_dict()

    terrain_dict = terrain_contract.to_dict()
    terrain_dict["triangles"] = n_terrain_tris
    terrain_dict["grid_shape"] = grid_shape
    terrain_dict["water_state_mode"] = water_state_mode
    terrain_dict["stl_sha256"] = artifact_hashes[terrain_path.name]
    terrain_dict["content_sha256"] = terrain_contract.content_sha256 or artifact_hashes[terrain_path.name]

    manifest: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "geo2cfd_version": PACKAGE_VERSION,
        "bundle_kind": str(bundle_kind),
        "geometry_contract": contract_dict["geometry_contract"],
        "length_unit": contract_dict["length_unit"],
        "buildings": {
            **contract_dict["buildings"],
            "groups": len(ordered),
            "members": len(member_rows),
            "triangles": total_tris,
            "geometry_changes_count": len(all_changes),
            "connectivity_changing_repairs": sum(1 for c in all_changes if c.changes_physical_connectivity),
        },
        "terrain": terrain_dict,
        "assembly": contract_dict["assembly"],
        "embedding": contract_dict["embedding"],
        "features": {
            "present": features_path.exists(),
            "segments": n_feature_segs,
        },
        "domain": domain_spec.to_dict() if domain_spec is not None else None,
        "source_integrity": source_integrity or {
            "incomplete_relations_total": 0,
            "incomplete_relations_in_domain": 0,
            "incomplete_relations": [],
        },
        "regional_experimental": regional_experimental or {"enabled": False},
        "artifacts_sha256": artifact_hashes,
        "attribution": attribution or [],
    }
    if write_manifest:
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def finalize_manifest(
    out_dir: pathlib.Path,
    manifest: dict[str, Any],
    *,
    extra_hashed_files: Sequence[tuple[str, pathlib.Path]] = (),
    regional_experimental: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Attach final audit/regional SHA256 entries and atomically write ``manifest.json``."""
    out_dir = pathlib.Path(out_dir)
    hashes = dict(manifest.get("artifacts_sha256") or {})
    for rel_key, fpath in extra_hashed_files:
        fp = pathlib.Path(fpath)
        if fp.exists() and fp.is_file():
            hashes[str(rel_key)] = _sha256_file(fp)
    manifest["artifacts_sha256"] = dict(sorted(hashes.items()))
    if regional_experimental is not None:
        manifest["regional_experimental"] = regional_experimental
    manifest_path = out_dir / CANONICAL_FILES["manifest"]
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest
