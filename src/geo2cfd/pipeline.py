"""Offline-reproducible end-to-end Geo2CFD build pipeline (zero implicit network access).

Consumes local cached inputs (strictly verified when ``inputs.lock.json`` is present) and
atomically commits the authoritative canonical artifact bundle, audit JSONs, optional regional
thinning outputs, and complete SHA256-verified ``manifest.json``.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
import gc
import hashlib
import json
import math
import os
import pathlib
import re
import shutil
import time
from typing import Any, Sequence

import numpy as np
import pyproj
from shapely.geometry import shape as shapely_shape
from shapely.ops import transform as shapely_transform

from geo2cfd.artifacts import GroupMeshArtifact, finalize_manifest, write_canonical_artifact_bundle
from geo2cfd.config import ProjectConfig
from geo2cfd.constants import CANONICAL_FILES, OUTPUT_DIR_MARKER
from geo2cfd.contracts.buildings import GeometryChangeRecord
from geo2cfd.contracts.domain import DomainSpec
from geo2cfd.contracts.terrain import TerrainMode
from geo2cfd.fusion import (
    DeduplicationResult,
    HeightFusionResult,
    build_group_plans,
    deduplicate_sources_with_tombstones,
    fuse_building_heights,
    suppress_outlines_covered_by_parts,
)
from geo2cfd.fusion.grouping import domain_clip_boxes, replacement_footprint
from geo2cfd.fusion.heights import ResolvedBuildingRecord
from geo2cfd.geometry import build_stepped_shell_group, extract_above_ground_feature_edges, extrude_isolated_prism
from geo2cfd.ingest import (
    FloorHeightModel,
    NormalizedBuildingRecord,
    load_overture_parquet,
    parse_osm_object_graph,
)
from geo2cfd.policies import GeometryRepairPolicy, SourceTrustPolicy, build_domain_spec_from_lonlat
from geo2cfd.policies.repair import DeclaredIntervalStatus, classify_declared_interval
from geo2cfd.regional import ProtectionAnchor, RegionalThinningConfig, run_experimental_regional_thinning
from geo2cfd.terrain import (
    TerrainSurface,
    build_flat_terrain,
    build_terrain_from_raster,
    build_water_state_from_geometries,
    repair_construction_pits_opt_in,
)


class LockfileVerificationError(ValueError):
    """Raised when inputs.lock.json fails schema, existence, SHA256, AOI, completeness, or conflict checks."""


class OutputDirectorySafetyError(ValueError):
    """Raised when a configured output_dir would overwrite an unsafe, input, project, or unowned directory."""


class EmptyBuildError(ValueError):
    """Raised when a build produces 0 building groups or 0 building triangles (refusing to overwrite valid outputs)."""


@dataclass
class BuildResult:
    output_dir: pathlib.Path
    manifest: dict[str, Any]
    groups_built: int
    groups_quarantined: int
    total_triangles: int
    elapsed_s: float
    audits: dict[str, Any] = field(default_factory=dict)


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_and_verify_lockfile(cfg: ProjectConfig) -> tuple[dict[str, Any], dict[str, tuple[pathlib.Path, str]]]:
    """Load inputs.lock.json (if declared or present) and strictly verify schema, AOI, completeness, and SHA256."""
    lock_p: pathlib.Path | None = None
    if cfg.inputs.lockfile:
        lock_p = cfg.resolve_path(cfg.inputs.lockfile)
        if lock_p is None or not lock_p.exists():
            raise FileNotFoundError(f"Declared inputs.lock.json not found: {lock_p}")
    else:
        cand = cfg.base_dir / "inputs.lock.json"
        if cand.exists():
            lock_p = cand

    if lock_p is None:
        return {}, {}

    lock_data = json.loads(lock_p.read_text(encoding="utf-8"))
    if not isinstance(lock_data, dict):
        raise LockfileVerificationError(f"Invalid lockfile JSON object: {lock_p}")
    version = lock_data.get("schema_version")
    if not isinstance(version, str) or not re.fullmatch(r"0[.]1[.][0-9]+", version):
        raise LockfileVerificationError(f"Unsupported lockfile schema_version: {version!r}")

    # Strictly require 4-element finite numeric aoi_lonlat matching project config within 1e-6 deg
    lock_aoi = lock_data.get("aoi_lonlat")
    if not isinstance(lock_aoi, list) or len(lock_aoi) != 4:
        raise LockfileVerificationError(
            f"Lockfile {lock_p.name} is missing required 4-element 'aoi_lonlat' list (got {lock_aoi!r})."
        )
    try:
        lock_aoi_f = [float(x) for x in lock_aoi]
    except (TypeError, ValueError) as exc:
        raise LockfileVerificationError(f"Lockfile 'aoi_lonlat' contains non-numeric coordinates: {lock_aoi!r}") from exc
    if not all(math.isfinite(x) for x in lock_aoi_f):
        raise LockfileVerificationError(f"Lockfile 'aoi_lonlat' contains non-finite values: {lock_aoi!r}")
    cfg_aoi = [cfg.aoi.lon_min, cfg.aoi.lat_min, cfg.aoi.lon_max, cfg.aoi.lat_max]
    if any(abs(a - b) > 1e-6 for a, b in zip(lock_aoi_f, cfg_aoi)):
        raise LockfileVerificationError(
            f"Lockfile AOI {lock_aoi_f} does not match project configuration AOI {cfg_aoi} (tolerance 1e-6 deg)."
        )

    verified: dict[str, tuple[pathlib.Path, str]] = {}
    inputs_map = lock_data.get("inputs")
    if not isinstance(inputs_map, dict) or not inputs_map:
        raise LockfileVerificationError("Lockfile 'inputs' field must be a non-empty JSON object.")

    for key, entry in inputs_map.items():
        if not isinstance(entry, dict):
            raise LockfileVerificationError(f"Lockfile entry '{key}' is malformed.")

        comp = entry.get("completeness")
        if not isinstance(comp, dict) or "status" not in comp:
            raise LockfileVerificationError(
                f"Lockfile input '{key}' is missing required 'completeness.status' declaration."
            )
        c_status = str(comp.get("status") or "").strip().lower()
        c_fails = comp.get("failures")
        if c_fails is None:
            c_fails = []
        if not isinstance(c_fails, list):
            raise LockfileVerificationError(f"Lockfile input '{key}' has non-list 'completeness.failures'.")
        if c_status != "complete" or len(c_fails) > 0:
            raise LockfileVerificationError(
                f"Lockfile input '{key}' is marked incomplete/failed (status={c_status!r}, failures={c_fails})."
            )

        entry_aoi = entry.get("aoi_lonlat")
        if entry_aoi is not None:
            if not isinstance(entry_aoi, list) or len(entry_aoi) != 4:
                raise LockfileVerificationError(
                    f"Lockfile input '{key}' has malformed 'aoi_lonlat': {entry_aoi!r}."
                )
            try:
                ea_f = [float(x) for x in entry_aoi]
            except (TypeError, ValueError) as exc:
                raise LockfileVerificationError(
                    f"Lockfile input '{key}' has non-numeric 'aoi_lonlat': {entry_aoi!r}."
                ) from exc
            if not all(math.isfinite(x) for x in ea_f):
                raise LockfileVerificationError(
                    f"Lockfile input '{key}' has non-finite 'aoi_lonlat': {entry_aoi!r}."
                )
            # Entry AOI must cover the configured project AOI (within 1e-6 deg)
            if (
                ea_f[0] > cfg_aoi[0] + 1e-6
                or ea_f[1] > cfg_aoi[1] + 1e-6
                or ea_f[2] < cfg_aoi[2] - 1e-6
                or ea_f[3] < cfg_aoi[3] - 1e-6
            ):
                raise LockfileVerificationError(
                    f"Lockfile input '{key}' AOI {ea_f} does not cover project AOI {cfg_aoi}."
                )

        raw_path = entry.get("path")
        if not raw_path:
            raise LockfileVerificationError(f"Lockfile input '{key}' is missing required 'path'.")
        p = pathlib.Path(str(raw_path))
        if not p.is_absolute():
            p = (lock_p.parent / p).resolve()
        if not p.exists() or not p.is_file():
            raise FileNotFoundError(f"Lockfile input '{key}' missing on disk: {p}")

        exp_sha = str(entry.get("sha256") or "").strip().lower()
        if len(exp_sha) != 64 or any(ch not in "0123456789abcdef" for ch in exp_sha):
            raise LockfileVerificationError(f"Lockfile input '{key}' missing valid 64-hex SHA256 (got {exp_sha!r}).")
        act_sha = _sha256_file(p)
        if act_sha != exp_sha:
            raise LockfileVerificationError(
                f"Lockfile SHA256 mismatch for input '{key}' ({p.name}): expected {exp_sha}, actual {act_sha}."
            )
        verified[str(key)] = (p, act_sha)

    # Reject conflicts or unpinned YAML explicit paths when a lockfile is active
    explicit_map = {
        "osm": cfg.inputs.osm_json,
        "overture_buildings": cfg.inputs.overture_buildings,
        "overture_parts": cfg.inputs.overture_parts,
        "terrain": cfg.terrain.path,
        "water_polygons": cfg.terrain.water_polygons_geojson,
    }
    for key, exp_str in explicit_map.items():
        if not exp_str:
            continue
        if key not in verified:
            raise LockfileVerificationError(
                f"Input '{key}' is specified in YAML ({exp_str}) but is not pinned in {lock_p.name}."
            )
        exp_p = cfg.resolve_path(exp_str)
        if exp_p is not None and exp_p.resolve() != verified[key][0].resolve():
            raise LockfileVerificationError(
                f"Conflict for input '{key}': YAML specifies {exp_p}, but {lock_p.name} pins {verified[key][0]}."
            )

    return lock_data, verified


def _resolve_input_path(
    cfg: ProjectConfig,
    explicit: str | None,
    verified_lock: dict[str, tuple[pathlib.Path, str]],
    lock_key: str,
) -> tuple[pathlib.Path | None, str | None]:
    """Resolve input file path and verified SHA256; never silently skip a missing declared file."""
    if explicit:
        p = cfg.resolve_path(explicit)
        if p is None or not p.exists() or not p.is_file():
            raise FileNotFoundError(f"Configured input '{lock_key}' does not exist on disk: {p}")
        digest = _sha256_file(p)
        if lock_key in verified_lock and digest != verified_lock[lock_key][1]:
            raise LockfileVerificationError(f"Input '{lock_key}' SHA256 changed after lock verification.")
        return p, digest
    if lock_key in verified_lock:
        return verified_lock[lock_key]
    return None, None


def _load_water_state_from_geojson(
    geojson_path: pathlib.Path,
    domain_spec: DomainSpec,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
) -> np.ndarray:
    """Load ocean/inland water polygons from GeoJSON and rasterize onto the local terrain grid."""
    payload = json.loads(geojson_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Water GeoJSON must be a JSON object: {geojson_path}")

    is_local = str(payload.get("crs") or "").strip().lower() == "local"
    local_tf = domain_spec.local_transform
    to_proj = None if is_local else pyproj.Transformer.from_crs("EPSG:4326", local_tf.horizontal_crs, always_xy=True)
    origin_e = float(local_tf.origin_easting_m)
    origin_n = float(local_tf.origin_northing_m)
    unit_to_m = float(local_tf.horizontal_unit_to_m)

    def _to_local_geom(geom_dict: dict[str, Any]) -> Any:
        g = shapely_shape(geom_dict)
        if is_local or to_proj is None:
            return g

        def _tx(xs: Any, ys: Any, zs: Any = None) -> Any:
            e, n = to_proj.transform(xs, ys)
            lx = np.asarray(e, dtype=np.float64) * unit_to_m - origin_e
            ly = np.asarray(n, dtype=np.float64) * unit_to_m - origin_n
            if isinstance(xs, (int, float)):
                return (float(lx), float(ly)) if zs is None else (float(lx), float(ly), zs)
            return (lx, ly) if zs is None else (lx, ly, zs)

        return shapely_transform(_tx, g)

    features: list[dict[str, Any]]
    gtype = payload.get("type")
    if gtype == "FeatureCollection":
        features = [f for f in (payload.get("features") or []) if isinstance(f, dict)]
    elif gtype == "Feature":
        features = [payload]
    elif gtype in ("Polygon", "MultiPolygon"):
        features = [{"type": "Feature", "properties": {}, "geometry": payload}]
    else:
        raise ValueError(f"Unsupported GeoJSON root type for water polygons: {gtype!r}")

    ocean_geoms = []
    inland_geoms = []
    for feat in features:
        gdict = feat.get("geometry")
        if not isinstance(gdict, dict):
            continue
        props = feat.get("properties") or {}
        kind = str(props.get("water_kind") or props.get("water_type") or props.get("water") or "ocean").strip().lower()
        geom_loc = _to_local_geom(gdict)
        if geom_loc.is_empty:
            continue
        if kind in ("inland", "lake", "river", "reservoir", "pond", "canal"):
            inland_geoms.append(geom_loc)
        else:
            ocean_geoms.append(geom_loc)

    return build_water_state_from_geometries(
        x_arr,
        y_arr,
        ocean_geoms=ocean_geoms or None,
        inland_geoms=inland_geoms or None,
    )


def _is_synthetic_non_osm_input(lock_data: dict[str, Any]) -> bool:
    osm_entry = (lock_data.get("inputs") or {}).get("osm")
    if not isinstance(osm_entry, dict):
        return False
    provider = str(osm_entry.get("provider") or "").strip().lower()
    lic = str(osm_entry.get("license") or "").strip().lower()
    return ("synthetic" in provider) or (lic == "mit" and "odbl" not in lic and "osm" not in provider)


def _build_attribution_report(
    cfg: ProjectConfig,
    lock_data: dict[str, Any],
    verified_input_shas: dict[str, str],
    used_sources: set[str],
    terrain_mode: TerrainMode,
) -> list[dict[str, Any]]:
    report: list[dict[str, Any]] = []
    used_lower = {str(s).strip().lower() for s in used_sources if s}
    synthetic_only_osm = _is_synthetic_non_osm_input(lock_data) and not any(
        s == "overture_osm" for s in used_lower
    )

    if any(s.startswith("osm") or s == "overture_osm" or s == "openstreetmap" for s in used_lower) and not synthetic_only_osm:
        report.append(
            {
                "dataset": "OpenStreetMap",
                "license": "ODbL 1.0",
                "attribution": "© OpenStreetMap contributors (https://www.openstreetmap.org/copyright)",
                "redistribution_note": "Derived structured databases/catalogs may carry ODbL share-alike obligations; do NOT mark derived outputs as MIT.",
            }
        )
    if any(s.startswith("overture") or "overture" in s for s in used_lower):
        report.append(
            {
                "dataset": "Overture Maps Buildings",
                "license": "ODbL 1.0 (with upstream source attributions)",
                "attribution": "© Overture Maps Foundation and upstream contributors (https://docs.overturemaps.org/guides/buildings/)",
                "redistribution_note": "Building parts derive from OpenStreetMap; preserve source lineage and applicable ODbL terms.",
            }
        )
    if terrain_mode == TerrainMode.DSM:
        t_entry = (lock_data.get("inputs") or {}).get("terrain")
        t_hint = " ".join(
            str(x or "")
            for x in (
                cfg.terrain.path,
                t_entry.get("provider") if isinstance(t_entry, dict) else "",
                t_entry.get("dataset") if isinstance(t_entry, dict) else "",
                t_entry.get("attribution") if isinstance(t_entry, dict) else "",
            )
        ).lower()
        if "copernicus" in t_hint or "glo-30" in t_hint or "glo-90" in t_hint:
            report.append(
                {
                    "dataset": "Copernicus DEM / Surface Model",
                    "license": "Copernicus Free-Use Terms (check exact raster provenance)",
                    "attribution": "© DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA",
                    "redistribution_note": "DSM is not bare-earth terrain; suitability recorded as unvalidated.",
                }
            )
        else:
            report.append(
                {
                    "dataset": "User-Supplied Digital Surface Model (DSM)",
                    "license": "User-supplied (verify upstream license & provenance)",
                    "attribution": "Check upstream DSM source metadata for required attribution.",
                    "redistribution_note": "DSM is not bare-earth terrain; suitability recorded as unvalidated.",
                }
            )
    for k, entry in (lock_data.get("inputs") or {}).items():
        if isinstance(entry, dict) and entry.get("license") and k in verified_input_shas:
            report.append(
                {
                    "lock_key": k,
                    "provider": entry.get("provider"),
                    "release": entry.get("release"),
                    "license": entry.get("license"),
                    "attribution": entry.get("attribution"),
                    "verified_sha256": verified_input_shas[k],
                }
            )
    return report


def _member_to_shell_dict(m: ResolvedBuildingRecord) -> dict[str, Any]:
    return {
        "src_id": m.record.src_id,
        "parent_id": m.record.parent_id or "",
        "source": m.record.source,
        "height_origin_source": m.height_origin_source or m.record.height_origin_source or m.record.source,
        "source_version": m.record.version,
        "raw_height_str": m.record.h_raw,
        "height_parse_status": m.record.h_parse_status,
        "geom": m.record.geom,
        "height_m": m.height_m,
        "min_height_m": m.min_height_m,
        "raw_min_height_m": m.record.raw_min_height_m,
        "raw_top_height_m": m.record.raw_top_height_m,
        "vertical_evidence_status": m.record.vertical_evidence_status,
        "source_object_id": m.record.source_object_id or m.record.src_id,
        "component_index": m.record.component_index,
        "is_part": m.record.is_part,
        "height_source_tier": m.height_source_tier,
        "height_source_detail": m.height_source_detail,
        "height_supported": bool(m.height_supported),
        "height_plausibility_flagged": m.record.plausibility_flagged,
        "donor_count_effective": m.donor_count_effective,
        "donor_q10_m": m.donor_q10_m,
        "donor_q90_m": m.donor_q90_m,
        "source_lineage": m.record.source_lineage,
    }


def _is_same_or_ancestor(candidate: pathlib.Path, target: pathlib.Path) -> bool:
    """Return True if ``candidate`` equals ``target`` or is a parent directory of ``target``."""
    try:
        target.relative_to(candidate)
        return True
    except ValueError:
        return False


def _is_existing_geo2cfd_output_dir(out_res: pathlib.Path) -> bool:
    """Return True only if ``out_res`` carries Geo2CFD's ownership marker or embedded_solids manifest."""
    if (out_res / OUTPUT_DIR_MARKER).is_file():
        return True
    man_p = out_res / CANONICAL_FILES["manifest"]
    if man_p.is_file():
        try:
            data = json.loads(man_p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("geometry_contract") == "embedded_solids":
                return True
        except Exception:
            return False
    return False


def _validate_output_directory_safety(
    out_dir: pathlib.Path,
    cfg: ProjectConfig,
    protected_paths: list[pathlib.Path],
) -> None:
    """Refuse to overwrite unsafe, symlinked, project, input, VCS, or unowned non-empty directories."""
    if out_dir.is_symlink():
        raise OutputDirectorySafetyError(f"Refusing to write output through symlink directory: {out_dir}")

    out_res = out_dir.resolve()
    if out_res == out_res.parent:
        raise OutputDirectorySafetyError(f"Refusing to use filesystem root as output_dir: {out_res}")

    base_res = cfg.base_dir.resolve()
    if _is_same_or_ancestor(out_res, base_res):
        raise OutputDirectorySafetyError(
            f"Refusing unsafe output_dir ({out_res}): equals or contains project directory ({base_res}). "
            f"Use a dedicated subdirectory such as 'output'."
        )

    cwd_res = pathlib.Path.cwd().resolve()
    if _is_same_or_ancestor(out_res, cwd_res):
        raise OutputDirectorySafetyError(
            f"Refusing unsafe output_dir ({out_res}): equals or contains current working directory ({cwd_res})."
        )

    for prot in protected_paths:
        prot_res = prot.resolve()
        prot_dir = prot_res.parent if prot_res.is_file() else prot_res
        if _is_same_or_ancestor(out_res, prot_dir) or _is_same_or_ancestor(out_res, prot_res):
            raise OutputDirectorySafetyError(
                f"Refusing unsafe output_dir ({out_res}): equals or contains protected input/cache path ({prot_res})."
            )

    if not out_res.exists():
        return
    if not out_res.is_dir():
        raise OutputDirectorySafetyError(f"Configured output_dir exists and is not a directory: {out_res}")

    entries = list(out_res.iterdir())
    if not entries:
        return

    forbidden_names = {".git", ".hg", ".svn", "project.yaml", "project.yml", "inputs.lock.json", "pyproject.toml"}
    for ent in entries:
        if ent.name in forbidden_names:
            raise OutputDirectorySafetyError(
                f"Refusing to overwrite directory containing protected file/folder '{ent.name}': {out_res}"
            )

    if not _is_existing_geo2cfd_output_dir(out_res):
        raise OutputDirectorySafetyError(
            f"Refusing to overwrite non-empty directory not created by Geo2CFD: {out_res}. "
            f"Choose an empty or dedicated output directory (missing {OUTPUT_DIR_MARKER} / manifest.json)."
        )


def _rename_with_retry(src: pathlib.Path, dst: pathlib.Path, retries: int = 12) -> bool:
    """Rename ``src`` to ``dst`` with bounded retry for transient Windows file/indexer locks."""
    for attempt in range(retries):
        try:
            src.rename(dst)
            return True
        except PermissionError:
            if attempt + 1 >= retries:
                return False
            gc.collect()
            time.sleep(min(0.25, 0.02 * (2 ** attempt)))
        except OSError:
            return False
    return False


def _commit_staged_output(stage_dir: pathlib.Path, out_dir: pathlib.Path) -> None:
    """Commit staged output directory into ``out_dir`` via rename-with-backup rollback.

    Never deletes existing output files prior to successful directory rename; if moving the existing
    directory fails, it is preserved untouched and ``OSError`` is raised. If moving the staged
    directory into place fails after backing up, the backup is restored automatically.
    Note: because replacing an existing directory uses two sequential renames, this provides
    staged commit with backup rollback (preventing mixed stale artifacts) rather than POSIX
    single-syscall crash-consistent atomicity.
    """
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    if not out_dir.exists():
        if not _rename_with_retry(stage_dir, out_dir):
            raise OSError(
                f"Failed to commit staged output directory to {out_dir} "
                f"(directory locked or cross-device rename)."
            )
        return

    backup_dir = out_dir.parent / f".{out_dir.name}.backup_{os.getpid()}_{time.time_ns()}"
    if not _rename_with_retry(out_dir, backup_dir):
        raise OSError(
            f"Cannot replace existing output directory {out_dir} "
            f"(directory in use or permission denied); previous output preserved untouched."
        )

    if not _rename_with_retry(stage_dir, out_dir):
        restored = _rename_with_retry(backup_dir, out_dir, retries=16) if (not out_dir.exists() and backup_dir.exists()) else False
        raise OSError(
            f"Failed to move staged output into {out_dir}; "
            + ("previous output successfully restored." if restored else f"previous output preserved at {backup_dir}.")
        )

    shutil.rmtree(backup_dir, ignore_errors=True)


def build_project(
    cfg: ProjectConfig,
    *,
    offline: bool = True,
    repair_policy: GeometryRepairPolicy | None = None,
    trust_policy: SourceTrustPolicy | None = None,
    output_dir_override: pathlib.Path | None = None,
    allow_empty_build: bool = False,
) -> BuildResult:
    """Execute the complete offline Geo2CFD build pipeline from cached local inputs."""
    if not offline:
        raise ValueError(
            "Implicit network downloads during `build` are disabled by design. "
            "Run `geo2cfd fetch <project.yaml>` first, then `geo2cfd build <project.yaml> --offline`."
        )

    t0 = time.perf_counter()
    out_dir = (
        pathlib.Path(output_dir_override)
        if output_dir_override
        else (cfg.resolve_path(cfg.output_dir) or (cfg.base_dir / "output"))
    )

    rp = repair_policy or GeometryRepairPolicy.from_profile(cfg.profile)
    tp = trust_policy or SourceTrustPolicy()

    # 0. Strict lockfile integrity check & output-directory safety check before constructing outputs
    lock_data, verified_lock = _load_and_verify_lockfile(cfg)
    verified_input_shas: dict[str, str] = {}

    protected_paths: list[pathlib.Path] = [p for p, _ in verified_lock.values()]
    for raw_p in (
        cfg.inputs.osm_json,
        cfg.inputs.overture_buildings,
        cfg.inputs.overture_parts,
        cfg.inputs.lockfile,
        cfg.terrain.path,
        cfg.terrain.water_polygons_geojson,
        cfg.fetch.cache_dir,
    ):
        rp_path = cfg.resolve_path(raw_p)
        if rp_path is not None:
            protected_paths.append(rp_path)
    _validate_output_directory_safety(out_dir, cfg, protected_paths)

    # 1. DomainSpec + CRS + float32 precision preflight
    pref_crs = None if cfg.aoi.horizontal_crs.lower() == "auto" else cfg.aoi.horizontal_crs
    domain_spec, crs_sel, prec_report = build_domain_spec_from_lonlat(
        cfg.aoi.lon_min,
        cfg.aoi.lat_min,
        cfg.aoi.lon_max,
        cfg.aoi.lat_max,
        acquisition_halo_m=cfg.aoi.acquisition_halo_m,
        terrain_resolution_m=cfg.terrain.resolution_m,
        preferred_crs=pref_crs,
        origin_policy=cfg.aoi.origin_policy,
        explicit_origin_en=cfg.aoi.explicit_origin_en,
        vertical_offset_m=cfg.aoi.vertical_offset_m,
        vertical_reference=cfg.terrain.vertical_reference,
        boundary_clip_policy=cfg.aoi.boundary_clip_policy,
    )

    # 2. Terrain construction (with DSM guardrail, strict nodata policy & float64 FABDEM water profile)
    v_off_m = float(domain_spec.local_transform.vertical_offset_m)
    water_path, water_sha = _resolve_input_path(cfg, cfg.terrain.water_polygons_geojson, verified_lock, "water_polygons")
    use_fabdem_profile = bool(cfg.terrain.fabdem_water_profile and cfg.terrain.mode != TerrainMode.FLAT and water_path is None)
    if cfg.terrain.mode == TerrainMode.FLAT:
        terrain_surf, terrain_contract = build_flat_terrain(
            domain_spec.requested_aoi_local,
            resolution_m=cfg.terrain.resolution_m,
            constant_elevation_m=cfg.terrain.constant_elevation_m,
            vertical_offset_m=v_off_m,
            name=f"{cfg.name}_flat",
        )
        terrain_metrics: dict[str, Any] = {
            "mode": "flat",
            "constant_elevation_m": cfg.terrain.constant_elevation_m,
            "vertical_offset_m": v_off_m,
            "z_local_m": float(cfg.terrain.constant_elevation_m) - v_off_m,
        }
    else:
        t_path, t_sha = _resolve_input_path(cfg, cfg.terrain.path, verified_lock, "terrain")
        if t_path is None:
            raise ValueError(
                f"terrain.mode='{cfg.terrain.mode.value}' requires an explicit local raster path "
                f"(missing terrain never silently falls back to flat)."
            )
        if t_sha:
            verified_input_shas["terrain"] = t_sha
        terrain_surf, terrain_contract, terrain_metrics = build_terrain_from_raster(
            t_path,
            domain_spec,
            mode=cfg.terrain.mode,
            resolution_m=cfg.terrain.resolution_m,
            explicit_buildings=True,
            experimental_dsm_override=cfg.terrain.experimental_dsm_override,
            nodata_policy=cfg.terrain.nodata_policy,
            elevation_units=cfg.terrain.elevation_units,
            fabdem_water_profile=use_fabdem_profile,
            ground_reference_method=cfg.terrain.ground_reference_method,
            name=f"{cfg.name}_{cfg.terrain.mode.value}",
            retain_world_z=cfg.terrain.pit_repair_enabled,
        )

    pit_world_z = terrain_surf.world_z_f64
    # 2b. Optional water-state wiring from GeoJSON polygons (takes precedence over FABDEM profile)
    if water_path is not None:
        if water_sha:
            verified_input_shas["water_polygons"] = water_sha
        ws = _load_water_state_from_geojson(water_path, domain_spec, terrain_surf.x, terrain_surf.y)
        terrain_surf = TerrainSurface(
            terrain_surf.x_f32,
            terrain_surf.y_f32,
            terrain_surf.z_f32,
            water_state=ws,
            name=terrain_surf.name,
        )
        terrain_contract = replace(terrain_contract, content_sha256=terrain_surf.content_sha256)
        terrain_metrics["water_source"] = "water_polygons_geojson"
    elif use_fabdem_profile:
        terrain_metrics["water_source"] = "fabdem_zero_ocean_profile"

    # 3. Ingestion (OSM object graph + Overture building / building_part)
    fhm = (
        FloorHeightModel.manhattan_profile()
        if cfg.heights.floor_height_profile == "manhattan_nyc_v01"
        else FloorHeightModel()
    )

    pri_b: list[NormalizedBuildingRecord] = []
    pri_p: list[NormalizedBuildingRecord] = []
    deferred_relation_outlines: list[NormalizedBuildingRecord] = []
    sec_b: list[NormalizedBuildingRecord] = []
    sec_p: list[NormalizedBuildingRecord] = []
    tombstones: list[NormalizedBuildingRecord] = []
    uncertain: list[NormalizedBuildingRecord] = []
    incomplete_relations: list[dict[str, Any]] = []
    osm_dropped_records: list[dict[str, Any]] = []
    ingest_stats: dict[str, Any] = {}
    n_input_sources_loaded = 0

    osm_path, osm_sha = _resolve_input_path(cfg, cfg.inputs.osm_json, verified_lock, "osm")
    if osm_path is not None:
        n_input_sources_loaded += 1
        if osm_sha:
            verified_input_shas["osm"] = osm_sha
        osm_payload = json.loads(osm_path.read_text(encoding="utf-8"))
        elems = osm_payload.get("elements", osm_payload) if isinstance(osm_payload, dict) else osm_payload
        osm_res = parse_osm_object_graph(
            elems,
            domain_spec,
            floor_height_model=fhm,
            height_min_m=cfg.heights.min_height_m,
            height_plausibility_max_m=cfg.heights.height_plausibility_max_m,
        )
        pri_b.extend(osm_res.buildings)
        pri_p.extend(osm_res.parts)
        deferred_relation_outlines.extend(osm_res.deferred_outlines)
        tombstones.extend(osm_res.tombstones)
        uncertain.extend(osm_res.uncertain)
        incomplete_relations.extend(osm_res.incomplete_relations)
        osm_dropped_records.extend(osm_res.dropped_records)
        ingest_stats["osm"] = osm_res.stats

    aoi_bbox = (cfg.aoi.lon_min, cfg.aoi.lat_min, cfg.aoi.lon_max, cfg.aoi.lat_max)
    ov_b_path, ov_b_sha = _resolve_input_path(cfg, cfg.inputs.overture_buildings, verified_lock, "overture_buildings")
    if ov_b_path is not None:
        n_input_sources_loaded += 1
        if ov_b_sha:
            verified_input_shas["overture_buildings"] = ov_b_sha
        ov_b_res = load_overture_parquet(
            ov_b_path,
            domain_spec,
            is_part_dataset=False,
            aoi_lonlat_bbox=aoi_bbox,
            floor_height_model=fhm,
            height_min_m=cfg.heights.min_height_m,
            height_plausibility_max_m=cfg.heights.height_plausibility_max_m,
        )
        sec_b.extend(ov_b_res.buildings)
        tombstones.extend(ov_b_res.tombstones)
        uncertain.extend(ov_b_res.uncertain)
        ingest_stats["overture_buildings"] = ov_b_res.stats

    ov_p_path, ov_p_sha = _resolve_input_path(cfg, cfg.inputs.overture_parts, verified_lock, "overture_parts")
    if ov_p_path is not None:
        n_input_sources_loaded += 1
        if ov_p_sha:
            verified_input_shas["overture_parts"] = ov_p_sha
        ov_p_res = load_overture_parquet(
            ov_p_path,
            domain_spec,
            is_part_dataset=True,
            aoi_lonlat_bbox=aoi_bbox,
            floor_height_model=fhm,
            height_min_m=cfg.heights.min_height_m,
            height_plausibility_max_m=cfg.heights.height_plausibility_max_m,
        )
        sec_p.extend(ov_p_res.parts)
        tombstones.extend(ov_p_res.tombstones)
        uncertain.extend(ov_p_res.uncertain)
        ingest_stats["overture_parts"] = ov_p_res.stats

    if n_input_sources_loaded == 0:
        raise ValueError(
            "No building inputs configured or resolved from YAML or inputs.lock.json; "
            "refusing to emit an empty build."
        )

    # 4. Underground tombstone suppression + trust-ordered dedup + adaptive height fusion
    #    Parent-outline replacement is deferred until AFTER height fusion so quarantined/invalid
    #    parts never silently delete valid parent outlines (P1-08).
    boxes = domain_clip_boxes(domain_spec)

    def _is_part_deliverable(item: ResolvedBuildingRecord) -> bool:
        if item.quarantined_unresolved:
            return False
        iv = classify_declared_interval(
            raw_top_m=item.height_m,
            raw_bottom_m=item.record.raw_min_height_m or item.min_height_m,
            min_ground_building_height_m=cfg.heights.min_height_m,
            min_elevated_min_height_m=rp.min_elevated_min_height_m,
            min_soffit_thickness_m=rp.min_soffit_thickness_m,
        )
        return iv.status in (
            DeclaredIntervalStatus.EXPLICIT_GROUNDED, DeclaredIntervalStatus.EXPLICIT_ELEVATED
        ) or (iv.status == DeclaredIntervalStatus.TOO_THIN_ELEVATED and rp.allow_thin_soffit_grounding)

    def _replacement_parts(result: HeightFusionResult) -> list[NormalizedBuildingRecord]:
        candidates = []
        for item in result.resolved:
            if item.record.is_part and _is_part_deliverable(item):
                footprint = replacement_footprint(item.record.geom, boxes)
                if footprint is not None:
                    candidates.append(replace(item.record, geom=footprint))
        return candidates

    def _run_dedup_and_heights(
        buildings_pri: Sequence[NormalizedBuildingRecord],
        parts_pri: Sequence[NormalizedBuildingRecord],
    ) -> tuple[DeduplicationResult, HeightFusionResult]:
        d_res = deduplicate_sources_with_tombstones(
            buildings_pri,
            parts_pri,
            sec_b,
            sec_p,
            tombstones,
            trust_policy=tp,
            floor_height_model=fhm,
            suppress_outlines_by_parts=False,
            allow_thin_soffit_grounding=rp.allow_thin_soffit_grounding,
        )
        h_res = fuse_building_heights(
            d_res.kept_buildings,
            d_res.kept_parts,
            floor_height_model=fhm,
            trust_policy=tp,
            unresolved_policy=cfg.heights.unresolved_policy,
            min_height_m=cfg.heights.min_height_m,
            run_cv=True,
        )
        return d_res, h_res

    dedup_res, height_res = _run_dedup_and_heights(pri_b, pri_p)

    restored_outlines: list[NormalizedBuildingRecord] = []
    deferred_log: list[dict[str, Any]] = []
    if deferred_relation_outlines:
        parents = [replace(d, tags={**d.tags, "relation_parent_id": str(
            d.tags.get("relation_parent_id") or d.osm_key or d.src_id
        )}) for d in deferred_relation_outlines]
        # Only actual children can discharge a deferred relation. Spatial suppression runs below.
        remaining, _, deferred_log = suppress_outlines_covered_by_parts(
            parents, _replacement_parts(height_res), trust_policy=tp, floor_height_model=fhm,
            allow_thin_soffit_grounding=rp.allow_thin_soffit_grounding, explicit_only=True,
        )
        restored_outlines = [
            replace(d, tags={**d.tags, "restored_from_deferred_outline": "no_deliverable_parts"})
            for d in remaining
        ]
        if restored_outlines:
            dedup_res, height_res = _run_dedup_and_heights(list(pri_b) + restored_outlines, pri_p)

    resolved_buildings = [r for r in height_res.resolved if not r.record.is_part]
    resolved_parts = [r for r in height_res.resolved if r.record.is_part]
    deliverable_parts = _replacement_parts(height_res)
    resolved_intervals_by_id = {
        r.record.src_id: (float(r.min_height_m), float(r.height_m))
        for r in height_res.resolved
    }
    kept_bldg_recs, n_outlines_sup, suppressed_outlines_log = suppress_outlines_covered_by_parts(
        [r.record for r in resolved_buildings],
        deliverable_parts,
        trust_policy=tp,
        floor_height_model=fhm,
        allow_thin_soffit_grounding=rp.allow_thin_soffit_grounding,
        resolved_intervals_by_src_id=resolved_intervals_by_id,
    )
    kept_bldg_obj_ids = {id(r) for r in kept_bldg_recs}
    kept_resolved_buildings = [r for r in resolved_buildings if id(r.record) in kept_bldg_obj_ids]
    suppressed_outlines_log.extend(deferred_log)
    n_outlines_sup += len(deferred_log)
    kept_resolved_parts = []
    for item in resolved_parts:
        if _is_part_deliverable(item):
            kept_resolved_parts.append(item)
            continue
        height_res.quarantined_unresolved.append(replace(
            item, height_source_tier="Thin_elevated_quarantined",
            height_source_detail="non_deliverable_part_vertical_interval",
            height_supported=False, quarantined_unresolved=True,
        ))

    height_res.resolved = kept_resolved_parts + kept_resolved_buildings
    height_res.stats["tier_counts"] = dict(Counter(
        r.height_source_tier for r in height_res.resolved + height_res.quarantined_unresolved
    ))
    height_res.stats["resolved_count"] = len(height_res.resolved)
    height_res.stats["quarantined_unresolved_count"] = len(height_res.quarantined_unresolved)
    dedup_res.suppressed_outlines = suppressed_outlines_log
    dedup_res.stats["outlines_superseded_by_parts"] = int(n_outlines_sup)
    dedup_res.stats["deferred_outlines_restored"] = len(restored_outlines)
    dedup_res.stats["final_buildings"] = len(kept_resolved_buildings)
    dedup_res.stats["final_parts"] = len(kept_resolved_parts)

    # 4b. Opt-in construction pit repair when explicitly enabled in YAML
    pit_repair_audit: dict[str, Any] | None = None
    if cfg.terrain.pit_repair_enabled and cfg.terrain.mode != TerrainMode.FLAT:
        b_xy = (
            np.array([[float(r.record.geom.centroid.x), float(r.record.geom.centroid.y)] for r in height_res.resolved], dtype=np.float64)
            if height_res.resolved
            else np.empty((0, 2), dtype=np.float64)
        )
        b_h = (
            np.array([float(r.height_m) for r in height_res.resolved], dtype=np.float64)
            if height_res.resolved
            else np.empty((0,), dtype=np.float64)
        )
        pit_res = repair_construction_pits_opt_in(
            terrain_surf.x,
            terrain_surf.y,
            terrain_surf.z_f32,
            terrain_surf.water_state,
            bldg_xy=b_xy,
            bldg_h=b_h,
            vertical_offset_m=v_off_m,
            world_z_f64=pit_world_z,
        )
        del pit_world_z
        terrain_surf = TerrainSurface(
            terrain_surf.x_f32,
            terrain_surf.y_f32,
            pit_res.z_repaired,
            water_state=terrain_surf.water_state,
            name=f"{terrain_surf.name}_pit_repaired",
        )
        terrain_contract = replace(
            terrain_contract,
            pit_repair_enabled=True,
            content_sha256=terrain_surf.content_sha256,
        )
        pit_repair_audit = pit_res.audit

    # 5. Deterministic grouping & watertight 2.5D shell extrusion
    dropped_clip_slivers: list[dict[str, Any]] = []
    plans = build_group_plans(height_res.resolved, domain_spec, dropped_clip_slivers=dropped_clip_slivers)
    built_artifacts: list[GroupMeshArtifact] = []
    quarantined: list[dict[str, Any]] = []
    extra_geometry_changes: list[GeometryChangeRecord] = []
    all_cross_source_contests: list[dict[str, Any]] = []
    used_sources: set[str] = set()

    dom_cx, dom_cy = domain_spec.requested_aoi_local.center

    # Record quarantined incomplete OSM multipolygons
    for inc in incomplete_relations:
        if inc.get("decision") == "quarantined_incomplete_multipolygon":
            quarantined.append(
                {
                    "group_id": f"INCOMPLETE_RELATION:{inc['relation_id']}",
                    "stage": "osm_relation_integrity",
                    "member_count": int(inc.get("declared_members", 0)),
                    "src_ids": [str(inc["relation_id"])],
                    "error": (
                        f"incomplete_multipolygon("
                        f"missing_outer={inc.get('missing_outer_refs', [])}, "
                        f"missing_inner={inc.get('missing_inner_refs', [])})"
                    ),
                    "area_m2": 0.0,
                    "estimated_volume_m3": 0.0,
                    "max_height_m": 0.0,
                    "distance_to_domain_center_m": 0.0,
                    "pinch_xy": [],
                }
            )

    # Record unresolved-height quarantined records with physical impact metrics
    for q_rec in height_res.quarantined_unresolved:
        q_area = float(q_rec.record.geom.area)
        q_h = float(q_rec.height_m)
        qc = q_rec.record.geom.centroid
        quarantined.append(
            {
                "group_id": f"UNRESOLVED:{q_rec.record.src_id}",
                "stage": "height_fusion",
                "member_count": 1,
                "src_ids": [q_rec.record.src_id],
                "error": q_rec.height_source_detail,
                "area_m2": round(q_area, 3),
                "estimated_volume_m3": round(q_area * q_h, 3),
                "max_height_m": round(q_h, 3),
                "distance_to_domain_center_m": round(math.hypot(float(qc.x) - dom_cx, float(qc.y) - dom_cy), 2),
                "pinch_xy": [],
            }
        )

    for plan in plans:
        for m in plan.members:
            used_sources.add(m.record.source)
            if m.height_origin_source:
                used_sources.add(m.height_origin_source)
            if m.record.height_origin_source:
                used_sources.add(m.record.height_origin_source)
            for lin in m.record.source_lineage:
                if isinstance(lin, dict):
                    for lkey in ("source", "dataset"):
                        lv = str(lin.get(lkey) or "").strip()
                        if lv:
                            used_sources.add(lv)
        extra_geometry_changes.extend(plan.clip_changes)
        member_dicts = [_member_to_shell_dict(m) for m in plan.members]

        if plan.use_isolated_prism_fastpath:
            r = extrude_isolated_prism(
                plan.group_id,
                member_dicts[0],
                terrain_surf,
                repair_policy=rp,
                ground_reference_method=cfg.terrain.ground_reference_method,
            )
            if not r.ok:
                r = build_stepped_shell_group(
                    plan.group_id,
                    member_dicts,
                    terrain_surf,
                    trust_policy=tp,
                    repair_policy=rp,
                    ground_reference_method=cfg.terrain.ground_reference_method,
                )
        else:
            r = build_stepped_shell_group(
                plan.group_id,
                member_dicts,
                terrain_surf,
                trust_policy=tp,
                repair_policy=rp,
                ground_reference_method=cfg.terrain.ground_reference_method,
            )

        if r.ok and r.artifact is not None:
            built_artifacts.append(r.artifact)
            for c_rec in r.artifact.cross_source_contests:
                all_cross_source_contests.append({"group_id": plan.group_id, **c_rec})
        else:
            g_area = sum(float(m.record.geom.area) for m in plan.members)
            g_est_vol = sum(
                float(m.record.geom.area) * max(float(m.height_m) - float(m.min_height_m), 0.0)
                for m in plan.members
            )
            g_max_h = max((float(m.height_m) for m in plan.members), default=0.0)
            g_dist = min(
                (
                    math.hypot(float(m.record.geom.centroid.x) - dom_cx, float(m.record.geom.centroid.y) - dom_cy)
                    for m in plan.members
                ),
                default=0.0,
            )
            quarantined.append(
                {
                    "group_id": plan.group_id,
                    "stage": "shell_extrusion",
                    "member_count": len(plan.members),
                    "src_ids": [m.record.src_id for m in plan.members],
                    "error": r.error or "unknown_shell_failure",
                    "area_m2": round(g_area, 3),
                    "estimated_volume_m3": round(g_est_vol, 3),
                    "max_height_m": round(g_max_h, 3),
                    "distance_to_domain_center_m": round(g_dist, 2),
                    "pinch_xy": [[round(px, 3), round(py, 3)] for px, py in r.pinch_xy],
                }
            )

    total_built_tris = sum(int(len(g.recs)) for g in built_artifacts)
    if (len(built_artifacts) == 0 or total_built_tris == 0) and not allow_empty_build:
        raise EmptyBuildError(
            f"Build produced 0 valid building groups / 0 triangles "
            f"(planned={len(plans)}, quarantined={len(quarantined)}); "
            f"refusing to commit an empty unverifiable bundle or overwrite existing outputs. "
            f"Check AOI/input coverage, or pass allow_empty_build=True for diagnostic inspection."
        )

    # 6. Extract pure above-ground feature edges
    if built_artifacts:
        all_recs = np.concatenate([g.recs for g in built_artifacts], axis=0)
        all_roles = np.concatenate([g.roles for g in built_artifacts], axis=0)
        f_verts, f_edges, feat_stats = extract_above_ground_feature_edges(all_recs, all_roles, terrain_surf)
    else:
        f_verts = np.empty((0, 3), dtype=np.float64)
        f_edges = np.empty((0, 2), dtype=np.int32)
        feat_stats = {"above_ground_segments": 0, "total_length_m": 0.0}

    attribution = _build_attribution_report(cfg, lock_data, verified_input_shas, used_sources, cfg.terrain.mode)
    source_integrity = {
        "incomplete_relations_total": len(incomplete_relations),
        "incomplete_relations_in_domain": sum(1 for inc in incomplete_relations if inc.get("in_requested_aoi")),
        "incomplete_relations": incomplete_relations[:200],
    }

    # 7. Stage all canonical, regional, audit, and manifest outputs atomically before commit
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = out_dir.parent / f".{out_dir.name}.staging_{os.getpid()}_{time.time_ns()}"
    stage_dir.mkdir(parents=True, exist_ok=False)

    regional_summary: dict[str, Any] | None = None
    try:
        manifest = write_canonical_artifact_bundle(
            stage_dir,
            groups=built_artifacts,
            terrain_surface=terrain_surf,
            terrain_contract=terrain_contract,
            domain_spec=domain_spec,
            feature_verts=f_verts,
            feature_edges=f_edges,
            extra_geometry_changes=extra_geometry_changes,
            requested_embed_m=rp.embed_target_m,
            min_acceptable_embed_m=rp.min_acceptable_embed_m,
            attribution=attribution,
            source_integrity=source_integrity,
            write_manifest=False,
            bundle_kind="pipeline",
        )
        manifest["pipeline_audits_required"] = True

        extra_hashed: list[tuple[str, pathlib.Path]] = []
        regional_meta: dict[str, Any] = {"enabled": False}

        # 7b. Optional experimental regional thinning wired directly from YAML & hashed into manifest
        if cfg.regional_experimental.enabled and built_artifacts:
            reg_cfg = RegionalThinningConfig(
                hard_triangle_budget=cfg.regional_experimental.hard_triangle_budget,
                soft_triangle_target=cfg.regional_experimental.soft_triangle_target,
                perimeter_clearance_m=cfg.regional_experimental.perimeter_clearance_m,
                coastal_belt_m=cfg.regional_experimental.coastal_belt_m,
                tile_size_m=cfg.regional_experimental.tile_size_m,
                z0_land_background_m=cfg.regional_experimental.z0_land_background_m,
                z0_water_background_m=cfg.regional_experimental.z0_water_background_m,
                z0_policy_cap_m=cfg.regional_experimental.z0_policy_cap_m,
                anchors=tuple(
                    ProtectionAnchor(a.name, a.x_local_m, a.y_local_m, a.radius_m)
                    for a in cfg.regional_experimental.anchors
                ),
            )
            reg_dir = stage_dir / "regional_experimental"
            reg_res = run_experimental_regional_thinning(
                stage_dir / CANONICAL_FILES["buildings_stl"],
                stage_dir / CANONICAL_FILES["buildings_roles"],
                stage_dir / CANONICAL_FILES["buildings_catalog"],
                terrain_surf,
                domain_spec.delivered_domain_local,
                reg_dir,
                config=reg_cfg,
                meridian_convergence_deg=crs_sel.meridian_convergence_deg,
            )
            regional_summary = reg_res.summary
            reg_sum_path = reg_dir / "regional_summary.json"
            reg_sum_path.write_text(json.dumps(regional_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

            reg_files = [
                reg_res.retained_stl_path,
                reg_res.retained_roles_path,
                reg_res.retained_catalog_path,
                reg_res.removed_catalog_path,
                reg_res.residual_tiles_path,
                reg_sum_path,
            ]
            reg_hashes = {fp.name: _sha256_file(fp) for fp in reg_files}
            dl = domain_spec.delivered_domain_local
            reg_manifest_payload = {
                "enabled": True,
                "perimeter_clearance_m": float(cfg.regional_experimental.perimeter_clearance_m),
                "domain_bounds_xy": [float(dl.xmin), float(dl.ymin), float(dl.xmax), float(dl.ymax)],
                "hard_triangle_budget": cfg.regional_experimental.hard_triangle_budget,
                "soft_triangle_target": int(cfg.regional_experimental.soft_triangle_target),
                "tile_size_m": float(cfg.regional_experimental.tile_size_m),
                "z0_policy_cap_m": (
                    float(cfg.regional_experimental.z0_policy_cap_m)
                    if cfg.regional_experimental.z0_policy_cap_m is not None
                    else None
                ),
                "macdonald_params": regional_summary.get("macdonald_params", {}),
                "summary": regional_summary,
                "artifacts_sha256": reg_hashes,
            }
            reg_manifest_path = reg_dir / "regional_manifest.json"
            reg_manifest_path.write_text(
                json.dumps(reg_manifest_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )

            for fp in reg_files + [reg_manifest_path]:
                extra_hashed.append((f"regional_experimental/{fp.name}", fp))
            regional_meta = {
                "enabled": True,
                "manifest_path": "regional_experimental/regional_manifest.json",
                "perimeter_clearance_m": float(cfg.regional_experimental.perimeter_clearance_m),
                "retained_groups": int(regional_summary.get("retained_groups", 0)),
                "retained_triangles": int(regional_summary.get("retained_triangles", 0)),
                "removed_groups": int(regional_summary.get("removed_groups", 0)),
            }

        underground_audit = {
            "tombstones_count": len(tombstones),
            "uncertain_count": len(uncertain),
            "suppressed_by_tombstone_count": len(dedup_res.suppressed_by_tombstone),
            "suppressed_records": dedup_res.suppressed_by_tombstone[:200],
        }
        fusion_audit = {
            "crs": crs_sel.__dict__,
            "precision_preflight": prec_report,
            "terrain_metrics": terrain_metrics,
            "ingest_stats": ingest_stats,
            "osm_dropped_records_count": len(osm_dropped_records),
            "osm_dropped_records_sample": osm_dropped_records[:200],
            "dropped_clip_slivers_count": len(dropped_clip_slivers),
            "dropped_clip_slivers_sample": dropped_clip_slivers[:200],
            "dedup_stats": dedup_res.stats,
            "restored_relation_outlines": [
                {
                    "src_id": r.src_id,
                    "osm_key": r.osm_key,
                    "relation_parent_id": r.tags.get("relation_parent_id"),
                    "reason": "no_deliverable_parts",
                }
                for r in restored_outlines[:200]
            ],
            "suppressed_outlines_sample": dedup_res.suppressed_outlines[:200],
            "rejected_height_enrichments": dedup_res.rejected_height_enrichments[:200],
            "height_stats": height_res.stats,
            "height_cv_audit": height_res.cv_audit,
            "cross_source_contests_count": len(all_cross_source_contests),
            "cross_source_contests": all_cross_source_contests[:500],
            "feature_stats": feat_stats,
            "verified_input_sha256": verified_input_shas,
        }
        quarantine_audit = {
            "profile": cfg.profile.value,
            "groups_planned": len(plans),
            "groups_built": len(built_artifacts),
            "groups_quarantined": len(quarantined),
            "quarantined_total_area_m2": round(sum(float(q["area_m2"]) for q in quarantined), 3),
            "quarantined_total_estimated_volume_m3": round(sum(float(q["estimated_volume_m3"]) for q in quarantined), 3),
            "quarantined_max_height_m": round(max((float(q["max_height_m"]) for q in quarantined), default=0.0), 3),
            "incomplete_relations_total": source_integrity["incomplete_relations_total"],
            "incomplete_relations_in_domain": source_integrity["incomplete_relations_in_domain"],
            "incomplete_relations": incomplete_relations,
            "quarantined_groups": quarantined,
        }

        audit_file_payloads: list[tuple[str, Any]] = [
            ("underground_audit.json", underground_audit),
            ("fusion_and_height_audit.json", fusion_audit),
            ("quarantine_audit.json", quarantine_audit),
            ("attribution_report.json", attribution),
        ]
        if pit_repair_audit is not None:
            audit_file_payloads.append(("pit_repair_audit.json", pit_repair_audit))

        def _audit_json_default(obj: Any) -> Any:
            if isinstance(obj, np.generic):
                return obj.item()
            if hasattr(obj, "isoformat") and callable(obj.isoformat):
                return obj.isoformat()
            return str(obj)

        for fname, payload in audit_file_payloads:
            ap = stage_dir / fname
            ap.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False, default=_audit_json_default) + "\n",
                encoding="utf-8",
            )
            extra_hashed.append((fname, ap))

        # Write ownership marker and final authoritative manifest.json covering ALL artifacts
        (stage_dir / OUTPUT_DIR_MARKER).write_text("geo2cfd-managed-output-dir\n", encoding="utf-8")
        manifest = finalize_manifest(
            stage_dir,
            manifest,
            extra_hashed_files=extra_hashed,
            regional_experimental=regional_meta,
        )

        _validate_output_directory_safety(out_dir, cfg, protected_paths)
        _commit_staged_output(stage_dir, out_dir)
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    audits_out: dict[str, Any] = {
        "underground": underground_audit,
        "fusion": fusion_audit,
        "quarantine": quarantine_audit,
    }
    if pit_repair_audit is not None:
        audits_out["pit_repair"] = pit_repair_audit
    if regional_summary is not None:
        audits_out["regional_experimental"] = regional_summary

    return BuildResult(
        output_dir=out_dir,
        manifest=manifest,
        groups_built=len(built_artifacts),
        groups_quarantined=len(quarantined),
        total_triangles=sum(int(len(g.recs)) for g in built_artifacts),
        elapsed_s=round(time.perf_counter() - t0, 3),
        audits=audits_out,
    )


__all__ = ["BuildResult", "EmptyBuildError", "LockfileVerificationError", "OutputDirectorySafetyError", "build_project"]
