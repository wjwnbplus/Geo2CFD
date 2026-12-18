"""Top-level independent verification runner with --quick / --full / --profile levels.

Computes five orthogonal assessments:
  1. geometry_validity
  2. terrain_suitability
  3. input_completeness
  4. modeling_fidelity
  5. solver_acceptance

In FULL and PROFILE modes, any missing required artifact, incomplete SHA256 coverage,
manifest semantic mismatch, corrupted binary/Parquet/JSON file, unverified regional output,
or FAIL / SKIPPED / INCONCLUSIVE required check prevents ``overall_acceptance == PASS``.

Zero runtime imports from geo2cfd production geometry/terrain/fusion/regional modules.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import time
from typing import Any, Callable, TypeVar

import numpy as np
import pyarrow.parquet as pq
from pyproj import CRS

from geo2cfd.constants import (
    CANONICAL_FILES,
    DEFAULT_EMBED_TARGET_M,
    DEFAULT_MIN_ACCEPTABLE_EMBED_M,
    GEOMETRY_CONTRACT_EMBEDDED_SOLIDS,
    TERRAIN_WATER_STATE_FILE,
)
from geo2cfd.contracts.audit import (
    AssessmentCategory,
    CheckResult,
    CoverageInfo,
    VerificationLevel,
    VerificationReport,
    VerificationStatus,
)
from geo2cfd.contracts.terrain import TerrainMode, TerrainSuitability
from geo2cfd.verify.catalog import (
    verify_catalog_and_group_volumes,
    verify_members_and_changes_parquets,
    verify_regional_disjoint_inventory,
    verify_roles_sidecar,
)
from geo2cfd.verify.features import verify_above_ground_features
from geo2cfd.verify.grounding import verify_building_grounding, verify_catalog_footprint_grounding
from geo2cfd.verify.intersection import verify_self_intersections
from geo2cfd.verify.stl import sha256_file, verify_stl_structure_and_quality
from geo2cfd.verify.terrain import verify_terrain_stl
from geo2cfd.verify.topology import verify_closed_shell_topology, verify_with_trimesh_optional

_T = TypeVar("_T")

SUPPORTED_VERIFICATION_PROFILES = frozenset({"shenzhen-v31", "strict-quality"})
PIPELINE_AUDIT_JSON_FILES = (
    "underground_audit.json",
    "fusion_and_height_audit.json",
    "quarantine_audit.json",
    "attribution_report.json",
)
REGIONAL_REQUIRED_FILES = (
    "regional_experimental/buildings_retained.stl",
    "regional_experimental/buildings_retained.roles.uint8",
    "regional_experimental/buildings_retained_catalog.parquet",
    "regional_experimental/buildings_removed_catalog.parquet",
    "regional_experimental/z0_residual_tiles.parquet",
    "regional_experimental/regional_summary.json",
    "regional_experimental/regional_manifest.json",
)


class UnknownVerificationProfileError(ValueError):
    """Raised when an unsupported verification ``--profile`` name is requested."""


def _run_checked_stage(
    check_name: str,
    category: AssessmentCategory,
    fn: Callable[[], _T],
    *,
    required_for_full: bool = True,
) -> tuple[_T | None, CheckResult | None]:
    """Execute a verification stage under a structured exception boundary (never crashes CLI on corrupt artifacts)."""
    try:
        return fn(), None
    except Exception as exc:
        return (
            None,
            CheckResult(
                check=check_name,
                category=category,
                status=VerificationStatus.FAIL,
                required_for_full=required_for_full,
                coverage=CoverageInfo(tested=0, total=1, sampling=False),
                findings=(f"Verification stage '{check_name}' failed with {type(exc).__name__}: {exc}",),
            ),
        )


def _safe_dict(mapping: dict[str, Any] | None, key: str) -> dict[str, Any]:
    """Return mapping[key] if it is a dict, else an empty dict (never raises AttributeError on bad types)."""
    if not isinstance(mapping, dict):
        return {}
    val = mapping.get(key)
    return val if isinstance(val, dict) else {}


def _is_safe_relative_artifact_path(base_dir: pathlib.Path, rel_key: str) -> tuple[pathlib.Path | None, str | None]:
    """Reject absolute paths, parent traversal ('..'), drive prefixes, backslashes, and symlinks."""
    if not isinstance(rel_key, str) or not rel_key.strip():
        return None, f"Empty or non-string artifact path key: {rel_key!r}."
    if "\\" in rel_key or rel_key.startswith("/") or ":" in rel_key:
        return None, f"Unsafe or non-POSIX relative artifact path key: {rel_key!r}."
    p_rel = pathlib.PurePosixPath(rel_key)
    if p_rel.is_absolute() or any(part in ("..", "") for part in p_rel.parts):
        return None, f"Path traversal or absolute path disallowed in artifacts_sha256: {rel_key!r}."
    base_res = base_dir.resolve()
    cand = base_dir.joinpath(*p_rel.parts)
    # Check symlink on every component up to cand
    cur = base_dir
    for part in p_rel.parts:
        cur = cur / part
        if cur.is_symlink():
            return None, f"Symlink artifact path disallowed in artifacts_sha256: {rel_key!r}."
    try:
        cand_res = cand.resolve()
        cand_res.relative_to(base_res)
    except Exception:
        return None, f"Artifact path escapes bundle directory: {rel_key!r}."
    return cand, None


def _parse_finite_manifest_number(raw: Any, field_name: str, *, min_val: float | None = None) -> tuple[float | None, str | None]:
    """Strictly parse a JSON number from manifest (rejects bool, strings like 'NaN', None, NaN, Inf)."""
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None, f"Manifest field '{field_name}' must be a finite JSON number, got {type(raw).__name__}: {raw!r}."
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None, f"Manifest field '{field_name}' is outside the finite float range."
    if not math.isfinite(val):
        return None, f"Manifest field '{field_name}' must be finite, got {raw!r}."
    if min_val is not None and val < min_val:
        return None, f"Manifest field '{field_name}' must be >= {min_val}, got {val}."
    return val, None


# Single declarative embedded_solids manifest schema rules
_MANIFEST_REQUIRED_SECTIONS: tuple[str, ...] = ("buildings", "terrain", "assembly", "embedding", "features")
_MANIFEST_EXACT_FIELD_RULES: tuple[tuple[str, str, Any, str], ...] = (
    ("buildings", "closed", True, "boolean true"),
    ("buildings", "oriented", True, "boolean true"),
    ("terrain", "closed", False, "boolean false"),
    ("terrain", "boundary_loops", 1, "integer 1"),
    ("terrain", "normal_direction", "up", "string 'up'"),
    ("assembly", "intentional_intersections", True, "boolean true"),
    ("assembly", "conformal", False, "boolean false"),
    ("assembly", "closed_fluid_domain", False, "boolean false"),
)
_ALLOWED_TERRAIN_SUITABILITY_BY_MODE: dict[str, frozenset[str]] = {
    TerrainMode.FLAT.value: frozenset({TerrainSuitability.FLAT_IDEALIZED.value}),
    TerrainMode.DTM.value: frozenset(
        {
            TerrainSuitability.METADATA_SUPPORTED_DTM.value,
            TerrainSuitability.VALIDATED_BARE_EARTH.value,
            TerrainSuitability.USER_DECLARED_DTM.value,
            TerrainSuitability.UNVALIDATED.value,
        }
    ),
    TerrainMode.DSM.value: frozenset({TerrainSuitability.UNVALIDATED.value}),
}


def _check_extent_dict(ext: Any, field_name: str) -> tuple[dict[str, float] | None, list[str]]:
    if not isinstance(ext, dict):
        return None, [f"Manifest field '{field_name}' must be an extent object with xmin/ymin/xmax/ymax."]
    errs: list[str] = []
    vals: dict[str, float] = {}
    for k in ("xmin", "ymin", "xmax", "ymax"):
        if k not in ext:
            errs.append(f"Manifest '{field_name}' missing required numeric key '{k}'.")
            continue
        v, err = _parse_finite_manifest_number(ext[k], f"{field_name}.{k}")
        if err:
            errs.append(err)
        elif v is not None:
            vals[k] = v
    if len(vals) == 4 and (vals["xmax"] <= vals["xmin"] or vals["ymax"] <= vals["ymin"]):
        errs.append(f"Manifest '{field_name}' has degenerate bounds (require xmax > xmin and ymax > ymin).")
    return (vals if len(vals) == 4 and not errs else None), errs


def _validate_manifest_terrain_consistency(terrain_meta: dict[str, Any]) -> list[str]:
    """Validate terrain.mode, terrain.suitability, and experimental_dsm_override mutual consistency."""
    errs: list[str] = []
    mode_raw = terrain_meta.get("mode")
    suit_raw = terrain_meta.get("suitability")
    exp_raw = terrain_meta.get("experimental_dsm_override", False)

    if not isinstance(mode_raw, str) or mode_raw.strip().lower() not in _ALLOWED_TERRAIN_SUITABILITY_BY_MODE:
        errs.append(
            f"Manifest terrain.mode must be one of {sorted(_ALLOWED_TERRAIN_SUITABILITY_BY_MODE)}, got {mode_raw!r}."
        )
        return errs
    mode_str = mode_raw.strip().lower()
    if not isinstance(suit_raw, str) or not suit_raw.strip():
        errs.append(f"Manifest terrain.suitability must be a non-empty string, got {suit_raw!r}.")
        return errs
    suit_str = suit_raw.strip().lower()

    if not isinstance(exp_raw, bool):
        errs.append(f"Manifest terrain.experimental_dsm_override must be boolean, got {exp_raw!r}.")

    allowed_suits = _ALLOWED_TERRAIN_SUITABILITY_BY_MODE[mode_str]
    if suit_str not in allowed_suits:
        errs.append(
            f"Contradictory manifest terrain declaration: mode={mode_str!r} is incompatible with "
            f"suitability={suit_str!r} (allowed: {sorted(allowed_suits)})."
        )
    if exp_raw is True and suit_str != TerrainSuitability.UNVALIDATED.value:
        errs.append(
            f"Manifest terrain.experimental_dsm_override=true requires suitability='unvalidated', got {suit_str!r}."
        )
    if exp_raw is True and mode_str != TerrainMode.DSM.value:
        errs.append("Manifest terrain.experimental_dsm_override=true requires mode='dsm'.")
    return errs


def _recompute_terrain_content_sha256_independent(
    terrain_mesh: Any,
    output_dir: pathlib.Path,
    terrain_meta: dict[str, Any],
) -> tuple[str | None, list[str]]:
    """Independently recover (x_f32, y_f32, z_f32, water_state) from terrain.stl + optional sidecar and hash it."""
    errs: list[str] = []
    pts_f32 = np.asarray(terrain_mesh.verts, dtype=np.float32).reshape(-1, 3)
    pts_f32 = np.where(pts_f32 == 0.0, np.float32(0.0), pts_f32)
    ux = np.unique(pts_f32[:, 0])
    uy = np.unique(pts_f32[:, 1])
    nx = int(len(ux))
    ny = int(len(uy))
    expected_tris = 2 * max(nx - 1, 0) * max(ny - 1, 0)
    if nx < 2 or ny < 2 or expected_tris != int(len(terrain_mesh.verts)):
        return None, [
            f"Cannot reconstruct regular terrain grid for content_sha256 check "
            f"(unique_x={nx}, unique_y={ny}, tris={len(terrain_mesh.verts)})."
        ]

    # Map every STL vertex onto (iy, ix) and verify single-valued Z
    ix = np.searchsorted(ux, pts_f32[:, 0])
    iy = np.searchsorted(uy, pts_f32[:, 1])
    z_grid = np.full((ny, nx), np.nan, dtype=np.float32)
    z_grid[iy, ix] = pts_f32[:, 2]
    if not np.all(np.isfinite(z_grid)):
        return None, ["Reconstructed terrain grid has missing grid nodes."]
    z_grid = np.where(z_grid == 0.0, np.float32(0.0), z_grid)

    ws_mode = str(terrain_meta.get("water_state_mode") or "constant_land").strip().lower()
    ws_path = output_dir / TERRAIN_WATER_STATE_FILE
    if ws_mode == "sidecar":
        if not ws_path.exists() or not ws_path.is_file():
            return None, [f"Manifest declares terrain.water_state_mode='sidecar', but {TERRAIN_WATER_STATE_FILE} is missing."]
        raw_ws = ws_path.read_bytes()
        if len(raw_ws) != ny * nx:
            return None, [
                f"{TERRAIN_WATER_STATE_FILE} length ({len(raw_ws)}) != terrain grid nodes ({ny * nx})."
            ]
        ws = np.frombuffer(raw_ws, dtype=np.uint8).reshape((ny, nx))
        if np.any(ws > 3):
            errs.append("Invalid terrain water_state code outside 0..3.")
    elif ws_mode == "constant_land":
        if ws_path.exists():
            errs.append(f"Unexpected {TERRAIN_WATER_STATE_FILE} present while terrain.water_state_mode='constant_land'.")
        ws = np.zeros((ny, nx), dtype=np.uint8)
    else:
        return None, [f"Unknown terrain.water_state_mode={ws_mode!r} (expected 'constant_land' or 'sidecar')."]

    # Optional grid_shape check
    gs = terrain_meta.get("grid_shape")
    if gs is not None and gs != [ny, nx]:
        errs.append(f"Manifest terrain.grid_shape ({gs}) disagrees with reconstructed grid [{ny}, {nx}].")

    # Optional resolution_m check against grid spacing
    res_decl = terrain_meta.get("resolution_m")
    if res_decl is not None:
        rv, rerr = _parse_finite_manifest_number(res_decl, "terrain.resolution_m")
        if rerr:
            errs.append(rerr)
        elif rv is not None and rv > 0.0:
            dx = float(np.median(np.diff(ux.astype(np.float64))))
            dy = float(np.median(np.diff(uy.astype(np.float64))))
            if abs(dx - rv) > 1e-2 or abs(dy - rv) > 1e-2:
                errs.append(
                    f"Manifest terrain.resolution_m ({rv}) disagrees with terrain.stl grid spacing (dx={dx:.4f}, dy={dy:.4f})."
                )
        else:
            errs.append(f"Manifest terrain.resolution_m must be > 0, got {res_decl!r}.")

    h = hashlib.sha256()
    h.update(np.ascontiguousarray(ux, dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(uy, dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(z_grid, dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(ws, dtype=np.uint8).tobytes())
    return h.hexdigest(), errs


def _read_json(path: pathlib.Path) -> Any:
    def reject(token: str):
        raise ValueError(f"Non-finite JSON constant: {token}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def _load_manifest(output_dir: pathlib.Path) -> tuple[dict[str, Any] | None, str | None]:
    mpath = output_dir / CANONICAL_FILES["manifest"]
    if not mpath.exists():
        return None, f"Missing manifest file: {mpath.name}"
    try:
        data = _read_json(mpath)
        if not isinstance(data, dict):
            return None, "manifest.json root is not a JSON object."
        return data, None
    except Exception as exc:
        return None, f"Invalid JSON in manifest.json: {exc}"


def _evaluate_terrain_suitability(manifest: dict[str, Any] | None) -> CheckResult:
    """Evaluate terrain suitability independently from geometric correctness."""
    if manifest is None:
        return CheckResult(
            check="terrain_suitability_declaration",
            category=AssessmentCategory.TERRAIN_SUITABILITY,
            status=VerificationStatus.INCONCLUSIVE,
            required_for_full=False,
            coverage=CoverageInfo(tested=0, total=1, sampling=False),
            findings=("Cannot assess terrain suitability because manifest.json is missing or invalid.",),
        )

    terrain_meta = _safe_dict(manifest, "terrain")
    consistency_errs = _validate_manifest_terrain_consistency(terrain_meta)
    if consistency_errs:
        return CheckResult(
            check="terrain_suitability_declaration",
            category=AssessmentCategory.TERRAIN_SUITABILITY,
            status=VerificationStatus.FAIL,
            required_for_full=True,
            coverage=CoverageInfo(tested=1, total=1, sampling=False),
            metrics={
                "terrain_mode": terrain_meta.get("mode"),
                "terrain_suitability": terrain_meta.get("suitability"),
                "experimental_dsm_override": terrain_meta.get("experimental_dsm_override"),
            },
            findings=tuple(consistency_errs),
        )

    mode_str = str(terrain_meta.get("mode", "")).lower()
    suit_str = str(terrain_meta.get("suitability", "")).lower()
    exp_override = bool(terrain_meta.get("experimental_dsm_override", False))

    if mode_str == TerrainMode.DSM.value or suit_str == TerrainSuitability.UNVALIDATED.value or exp_override:
        return CheckResult(
            check="terrain_suitability_declaration",
            category=AssessmentCategory.TERRAIN_SUITABILITY,
            status=VerificationStatus.INCONCLUSIVE,
            required_for_full=False,
            coverage=CoverageInfo(tested=1, total=1, sampling=False),
            metrics={
                "terrain_mode": mode_str or "unknown",
                "terrain_suitability": suit_str or TerrainSuitability.UNVALIDATED.value,
                "experimental_dsm_override": exp_override,
            },
            findings=(
                "Terrain is a DSM or explicitly marked unvalidated; explicit building extrusion on a DSM "
                "can double-count urban morphology and is NOT eligible for standard bare-earth CFD pass.",
            ),
        )

    if mode_str in (TerrainMode.FLAT.value, TerrainMode.DTM.value) and suit_str in (
        TerrainSuitability.FLAT_IDEALIZED.value,
        TerrainSuitability.VALIDATED_BARE_EARTH.value,
        TerrainSuitability.METADATA_SUPPORTED_DTM.value,
    ):
        return CheckResult(
            check="terrain_suitability_declaration",
            category=AssessmentCategory.TERRAIN_SUITABILITY,
            status=VerificationStatus.PASS,
            required_for_full=False,
            coverage=CoverageInfo(tested=1, total=1, sampling=False),
            metrics={"terrain_mode": mode_str, "terrain_suitability": suit_str},
        )

    if mode_str == TerrainMode.DTM.value and suit_str == TerrainSuitability.USER_DECLARED_DTM.value:
        return CheckResult(
            check="terrain_suitability_declaration",
            category=AssessmentCategory.TERRAIN_SUITABILITY,
            status=VerificationStatus.INCONCLUSIVE,
            required_for_full=False,
            coverage=CoverageInfo(tested=1, total=1, sampling=False),
            metrics={"terrain_mode": mode_str, "terrain_suitability": suit_str},
            findings=(
                "Terrain raster metadata is unclassified (no DSM markers detected); bare-earth DTM suitability "
                "is user-declared rather than metadata-supported or independently verified.",
            ),
        )

    return CheckResult(
        check="terrain_suitability_declaration",
        category=AssessmentCategory.TERRAIN_SUITABILITY,
        status=VerificationStatus.INCONCLUSIVE,
        required_for_full=False,
        coverage=CoverageInfo(tested=1, total=1, sampling=False),
        metrics={"terrain_mode": mode_str or "unspecified", "terrain_suitability": suit_str or "unspecified"},
        findings=("Terrain mode or suitability classification is missing or unrecognized in manifest.json.",),
    )


def _evaluate_contract_and_completeness(
    output_dir: pathlib.Path,
    manifest: dict[str, Any] | None,
    manifest_err: str | None,
    actual_hashes: dict[str, str],
) -> tuple[CheckResult, CheckResult, CheckResult, CheckResult, bool]:
    """Check canonical artifact presence, complete SHA256 coverage, source relation integrity, and contract."""
    required_files = [
        CANONICAL_FILES["terrain_stl"],
        CANONICAL_FILES["buildings_stl"],
        CANONICAL_FILES["buildings_roles"],
        CANONICAL_FILES["buildings_catalog"],
        CANONICAL_FILES["building_members"],
        CANONICAL_FILES["geometry_changes"],
        CANONICAL_FILES["manifest"],
    ]
    features_declared = bool(_safe_dict(manifest, "features").get("present") is True)
    if features_declared:
        required_files.append(CANONICAL_FILES["features_obj"])

    terrain_meta = _safe_dict(manifest, "terrain")
    if str(terrain_meta.get("water_state_mode") or "").strip().lower() == "sidecar":
        required_files.append(TERRAIN_WATER_STATE_FILE)

    # Detect pipeline bundle via explicit flag, bundle_kind, OR presence of any pipeline audit file on disk (H17)
    any_pipeline_audit_on_disk = any((output_dir / af).exists() for af in PIPELINE_AUDIT_JSON_FILES)
    bundle_kind_raw = (manifest or {}).get("bundle_kind")
    flag_pipeline = bool((manifest or {}).get("pipeline_audits_required", False))
    is_pipeline_bundle = flag_pipeline or (str(bundle_kind_raw or "").strip().lower() == "pipeline") or any_pipeline_audit_on_disk
    if is_pipeline_bundle:
        required_files.extend(PIPELINE_AUDIT_JSON_FILES)

    reg_meta = _safe_dict(manifest, "regional_experimental")
    reg_enabled = (reg_meta.get("enabled") is True) or (output_dir / "regional_experimental").exists()
    reg_zero_retained = (
        reg_meta.get("enabled") is True
        and reg_meta.get("retained_groups") == 0
        and reg_meta.get("retained_triangles") == 0
    )
    if reg_enabled:
        required_files.extend(REGIONAL_REQUIRED_FILES)

    def _file_present_ok(rel_f: str) -> bool:
        fp = output_dir / rel_f
        if not fp.exists() or not fp.is_file():
            return False
        if reg_zero_retained and rel_f == "regional_experimental/buildings_retained.roles.uint8":
            return True
        return fp.stat().st_size > 0

    present = [f for f in required_files if _file_present_ok(f)]
    missing = [f for f in required_files if f not in present]

    comp_check = CheckResult(
        check="canonical_artifacts_completeness",
        category=AssessmentCategory.INPUT_COMPLETENESS,
        status=VerificationStatus.PASS if not missing else VerificationStatus.FAIL,
        required_for_full=True,
        coverage=CoverageInfo(tested=len(present), total=len(required_files), sampling=False),
        metrics={"present": present, "missing": missing},
        findings=tuple(f"Missing or empty required artifact: {m}" for m in missing),
    )

    # Full manifest artifacts_sha256 integrity check with strict path containment & symlink rejection (H18)
    required_hashed = [f for f in required_files if f != CANONICAL_FILES["manifest"]]
    declared_hashes = (manifest or {}).get("artifacts_sha256")
    if manifest is None:
        hash_check = CheckResult(
            check="manifest_artifacts_integrity",
            category=AssessmentCategory.INPUT_COMPLETENESS,
            status=VerificationStatus.FAIL,
            required_for_full=True,
            coverage=CoverageInfo(tested=0, total=len(required_hashed), sampling=False),
            findings=(manifest_err or "Cannot verify artifact hashes without manifest.json.",),
        )
    elif not isinstance(declared_hashes, dict) or not declared_hashes:
        hash_check = CheckResult(
            check="manifest_artifacts_integrity",
            category=AssessmentCategory.INPUT_COMPLETENESS,
            status=VerificationStatus.FAIL,
            required_for_full=True,
            coverage=CoverageInfo(tested=0, total=len(required_hashed), sampling=False),
            findings=("manifest.json is missing required non-empty 'artifacts_sha256' integrity map.",),
        )
    else:
        missing_from_hash_map = [f for f in required_hashed if f not in declared_hashes]
        missing_declared: list[str] = []
        mismatched_declared: list[str] = []
        unsafe_paths: list[str] = []
        for fname, exp_sha in sorted(declared_hashes.items()):
            p, path_err = _is_safe_relative_artifact_path(output_dir, str(fname))
            if path_err or p is None:
                unsafe_paths.append(path_err or str(fname))
                continue
            if not p.exists() or not p.is_file():
                missing_declared.append(str(fname))
                continue
            act_sha = actual_hashes.get(str(fname)) or sha256_file(p)
            actual_hashes[str(fname)] = act_sha
            if str(exp_sha).lower() != act_sha.lower():
                mismatched_declared.append(str(fname))
        h_findings: list[str] = []
        for up in unsafe_paths:
            h_findings.append(up)
        for uh in missing_from_hash_map:
            h_findings.append(f"Required artifact is absent from manifest.artifacts_sha256: {uh}")
        for mf in missing_declared:
            h_findings.append(f"Artifact declared in manifest.artifacts_sha256 is missing: {mf}")
        for mm in mismatched_declared:
            h_findings.append(f"Artifact SHA256 mismatch against manifest.artifacts_sha256: {mm}")
        hash_check = CheckResult(
            check="manifest_artifacts_integrity",
            category=AssessmentCategory.INPUT_COMPLETENESS,
            status=VerificationStatus.PASS if not h_findings else VerificationStatus.FAIL,
            required_for_full=True,
            coverage=CoverageInfo(
                tested=max(0, len(declared_hashes) - len(missing_declared) - len(unsafe_paths)),
                total=max(len(declared_hashes), len(required_hashed)),
                sampling=False,
            ),
            metrics={
                "declared_artifacts": len(declared_hashes),
                "required_hashed_artifacts": len(required_hashed),
                "unsafe_paths": unsafe_paths,
                "missing_from_hash_map": missing_from_hash_map,
                "missing_declared": missing_declared,
                "mismatched_sha256": mismatched_declared,
            },
            findings=tuple(h_findings),
        )

    # Source OSM relation completeness check
    src_int = (manifest or {}).get("source_integrity")
    src_findings: list[str] = []
    inc_in_domain = 0
    inc_total = 0
    src_tested = 0
    if manifest is None or not isinstance(src_int, dict) or "incomplete_relations_in_domain" not in src_int or "incomplete_relations_total" not in src_int:
        src_findings.append(
            "manifest.json is missing required 'source_integrity' section "
            "('incomplete_relations_in_domain' and 'incomplete_relations_total')."
        )
    else:
        raw_inc_dom = src_int.get("incomplete_relations_in_domain")
        raw_inc_tot = src_int.get("incomplete_relations_total")
        if (
            isinstance(raw_inc_dom, bool)
            or not isinstance(raw_inc_dom, int)
            or raw_inc_dom < 0
            or isinstance(raw_inc_tot, bool)
            or not isinstance(raw_inc_tot, int)
            or raw_inc_tot < 0
        ):
            src_findings.append("manifest.source_integrity counts must be non-negative integers.")
        elif raw_inc_dom > raw_inc_tot:
            src_findings.append(
                f"manifest.source_integrity.incomplete_relations_in_domain ({raw_inc_dom}) > "
                f"incomplete_relations_total ({raw_inc_tot})."
            )
        else:
            src_tested = 1
            inc_in_domain = raw_inc_dom
            inc_total = raw_inc_tot
            inc_list = src_int.get("incomplete_relations")
            if inc_list is not None and not isinstance(inc_list, list):
                src_findings.append("manifest.source_integrity.incomplete_relations must be a JSON list.")
            elif isinstance(inc_list, list):
                if inc_total <= 200 and len(inc_list) != inc_total:
                    src_findings.append(
                        f"manifest.source_integrity.incomplete_relations length ({len(inc_list)}) != "
                        f"incomplete_relations_total ({inc_total})."
                    )
                if inc_in_domain > 0:
                    sample_ids = [str(item.get("relation_id", "?")) for item in inc_list[:10] if isinstance(item, dict)]
                    src_findings.append(
                        f"{inc_in_domain} OSM building/multipolygon relation(s) inside the requested AOI have missing or "
                        f"unreconstructable members ({sample_ids}); cannot emit an unconditional completeness PASS."
                    )
            elif inc_in_domain > 0:
                src_findings.append(
                    f"{inc_in_domain} OSM building/multipolygon relation(s) inside the requested AOI have missing members."
                )

    source_rel_check = CheckResult(
        check="source_relation_integrity",
        category=AssessmentCategory.INPUT_COMPLETENESS,
        status=VerificationStatus.PASS if not src_findings else VerificationStatus.FAIL,
        required_for_full=True,
        coverage=CoverageInfo(tested=src_tested, total=1, sampling=False),
        metrics={
            "incomplete_relations_total": inc_total,
            "incomplete_relations_in_domain": inc_in_domain,
        },
        findings=tuple(src_findings),
    )

    if manifest is None:
        contract_check = CheckResult(
            check="geometry_contract_manifest",
            category=AssessmentCategory.MODELING_FIDELITY,
            status=VerificationStatus.FAIL,
            required_for_full=True,
            coverage=CoverageInfo(tested=0, total=1, sampling=False),
            findings=(manifest_err or "Missing manifest.json.",),
        )
    else:
        gc = manifest.get("geometry_contract")
        length_unit = manifest.get("length_unit")
        assembly = manifest.get("assembly")
        findings: list[str] = []
        if gc != GEOMETRY_CONTRACT_EMBEDDED_SOLIDS:
            findings.append(
                f"Unsupported or missing geometry_contract={gc!r} (requires {GEOMETRY_CONTRACT_EMBEDDED_SOLIDS!r})."
            )
        if not isinstance(length_unit, str) or length_unit.strip().lower() != "m":
            findings.append(
                f"Unsupported or invalid manifest length_unit={length_unit!r} (delivered meshes must be in meters 'm')."
            )

        # Enforce bundle_kind vs pipeline_audits_required consistency (H17)
        if is_pipeline_bundle and manifest.get("pipeline_audits_required") is not True:
            findings.append("Pipeline bundles require boolean pipeline_audits_required=true.")
        if bundle_kind_raw is not None:
            bk = str(bundle_kind_raw).strip().lower()
            if bk not in ("pipeline", "canonical"):
                findings.append(f"Manifest bundle_kind must be 'pipeline' or 'canonical', got {bundle_kind_raw!r}.")
            elif bk == "pipeline" and not flag_pipeline:
                findings.append("Manifest bundle_kind='pipeline' contradicts pipeline_audits_required=false.")
            elif bk == "canonical" and (flag_pipeline or any_pipeline_audit_on_disk):
                findings.append(
                    "Manifest bundle_kind='canonical' contradicts presence of pipeline audit files or pipeline_audits_required=true."
                )
        elif any_pipeline_audit_on_disk and not flag_pipeline:
            findings.append(
                "Pipeline audit JSON files are present on disk, but manifest.pipeline_audits_required is not true."
            )

        sections: dict[str, dict[str, Any]] = {}
        for sec_name in _MANIFEST_REQUIRED_SECTIONS:
            sec_val = manifest.get(sec_name)
            if not isinstance(sec_val, dict):
                findings.append(f"manifest.json is missing required object section '{sec_name}'.")
            else:
                sections[sec_name] = sec_val

        for sec_name, fld_name, expected_val, desc in _MANIFEST_EXACT_FIELD_RULES:
            sec_dict = sections.get(sec_name)
            if sec_dict is None:
                continue
            actual_val = sec_dict.get(fld_name)
            if type(actual_val) is not type(expected_val) or actual_val != expected_val:
                findings.append(
                    f"Manifest {sec_name}.{fld_name} must be {desc} under embedded_solids (got {actual_val!r})."
                )

        if "terrain" in sections:
            findings.extend(_validate_manifest_terrain_consistency(sections["terrain"]))

        if "embedding" in sections:
            embedding_m = sections["embedding"]
            for ef in ("requested_depth_m", "min_acceptable_depth_m"):
                if ef not in embedding_m:
                    findings.append(f"manifest.embedding is missing required numeric field '{ef}'.")
                else:
                    _, err = _parse_finite_manifest_number(embedding_m[ef], f"embedding.{ef}", min_val=0.0)
                    if err:
                        findings.append(err)

        if "features" in sections:
            f_sec = sections["features"]
            if not isinstance(f_sec.get("present"), bool):
                findings.append(f"Manifest features.present must be boolean, got {f_sec.get('present')!r}.")
            elif f_sec.get("present") is False and (output_dir / CANONICAL_FILES["features_obj"]).exists():
                findings.append("features.present=false conflicts with an existing feature OBJ.")
            elif f_sec.get("present") is True:
                seg_v = f_sec.get("segments")
                if isinstance(seg_v, bool) or not isinstance(seg_v, int) or seg_v < 0:
                    findings.append(f"Manifest features.segments must be a non-negative integer, got {seg_v!r}.")

        # Regional directory present without enabled=true is a manifest contradiction
        if (output_dir / "regional_experimental").exists() and reg_meta.get("enabled") is not True:
            findings.append("regional_experimental directory exists on disk, but manifest.regional_experimental.enabled is not true.")

        domain_required = is_pipeline_bundle
        dom_raw = manifest.get("domain")
        if domain_required or (dom_raw is not None):
            if not isinstance(dom_raw, dict) or not dom_raw:
                findings.append("manifest.json must contain a non-empty object section 'domain'.")
            else:
                lt_m = dom_raw.get("local_transform")
                if not isinstance(lt_m, dict):
                    findings.append("Manifest domain is missing required object 'local_transform'.")
                else:
                    hcrs = lt_m.get("horizontal_crs")
                    if not isinstance(hcrs, str) or not hcrs.strip():
                        findings.append("Manifest domain.local_transform.horizontal_crs must be a non-empty string.")
                    else:
                        try:
                            crs = CRS.from_user_input(hcrs)
                            if crs.is_geographic or not crs.is_projected:
                                findings.append("domain.local_transform.horizontal_crs must be projected.")
                        except Exception as exc:
                            findings.append(f"Invalid domain.local_transform.horizontal_crs: {exc}")
                    for nf in ("origin_easting_m", "origin_northing_m", "vertical_offset_m"):
                        if nf in lt_m or nf != "vertical_offset_m":
                            _, nerr = _parse_finite_manifest_number(lt_m.get(nf), f"domain.local_transform.{nf}")
                            if nerr:
                                findings.append(nerr)
                    if "horizontal_unit_to_m" in lt_m:
                        hu, herr = _parse_finite_manifest_number(lt_m["horizontal_unit_to_m"], "domain.local_transform.horizontal_unit_to_m")
                        if herr:
                            findings.append(herr)
                        elif hu is not None and hu <= 0.0:
                            findings.append(f"Manifest domain.local_transform.horizontal_unit_to_m must be > 0, got {hu}.")
                req_vals, req_errs = _check_extent_dict(dom_raw.get("requested_aoi_local"), "domain.requested_aoi_local")
                del_vals, del_errs = _check_extent_dict(dom_raw.get("delivered_domain_local"), "domain.delivered_domain_local")
                findings.extend(req_errs)
                findings.extend(del_errs)
                if req_vals is not None and del_vals is not None:
                    if (
                        req_vals["xmin"] < del_vals["xmin"] - 1e-2
                        or req_vals["ymin"] < del_vals["ymin"] - 1e-2
                        or req_vals["xmax"] > del_vals["xmax"] + 1e-2
                        or req_vals["ymax"] > del_vals["ymax"] + 1e-2
                    ):
                        findings.append(
                            "Manifest domain.requested_aoi_local extends outside domain.delivered_domain_local."
                        )

        contract_check = CheckResult(
            check="geometry_contract_manifest",
            category=AssessmentCategory.MODELING_FIDELITY,
            status=VerificationStatus.PASS if not findings else VerificationStatus.FAIL,
            required_for_full=True,
            coverage=CoverageInfo(tested=1, total=1, sampling=False),
            metrics={"geometry_contract": gc, "length_unit": length_unit, "assembly": assembly if isinstance(assembly, dict) else None},
            findings=tuple(findings),
        )

    return comp_check, hash_check, source_rel_check, contract_check, is_pipeline_bundle


def _cross_check_pipeline_audits(
    output_dir: pathlib.Path,
    manifest: dict[str, Any],
    *,
    actual_groups: int | None,
    catalog_group_ids: set[str] | None,
) -> CheckResult:
    """Validate pipeline audit JSONs and cross-check source_integrity, quarantine_audit, fusion_audit, attribution."""
    audit_findings: list[str] = []
    audit_tested = 0
    expected_roots = {
        "underground_audit.json": dict,
        "fusion_and_height_audit.json": dict,
        "quarantine_audit.json": dict,
        "attribution_report.json": list,
    }
    parsed_audits: dict[str, Any] = {}
    for af_name, exp_type in expected_roots.items():
        af_p = output_dir / af_name
        if not af_p.exists():
            audit_findings.append(f"Required pipeline audit file missing: {af_name}")
            continue
        try:
            parsed = _read_json(af_p)
            audit_tested += 1
            if not isinstance(parsed, exp_type):
                audit_findings.append(
                    f"Audit file {af_name} root must be {exp_type.__name__}, got {type(parsed).__name__}."
                )
            else:
                parsed_audits[af_name] = parsed
        except Exception as exc:
            audit_findings.append(f"Audit file {af_name} is not valid JSON: {exc}")

    for name, keys in (
        ("fusion_and_height_audit.json", {"ingest_stats", "dedup_stats", "height_stats"}),
        ("underground_audit.json", {"tombstones_count", "uncertain_count", "suppressed_by_tombstone_count", "suppressed_records"}),
    ):
        missing = keys.difference(parsed_audits.get(name, {}))
        if missing:
            audit_findings.append(f"{name} missing required keys {sorted(missing)}.")

    # Cross-check attribution_report.json against manifest.attribution
    if "attribution_report.json" in parsed_audits and "attribution" in manifest:
        if manifest.get("attribution") != parsed_audits["attribution_report.json"]:
            audit_findings.append("manifest.attribution disagrees with attribution_report.json.")

    # Cross-check quarantine_audit.json internal consistency, built/quarantined disjointness, and source_integrity
    qa = parsed_audits.get("quarantine_audit.json")
    src_int = _safe_dict(manifest, "source_integrity")
    if isinstance(qa, dict):
        q_groups = qa.get("quarantined_groups")
        if not isinstance(q_groups, list):
            audit_findings.append("quarantine_audit.json 'quarantined_groups' must be a list.")
        else:
            if qa.get("groups_quarantined") != len(q_groups):
                audit_findings.append(
                    f"quarantine_audit.groups_quarantined ({qa.get('groups_quarantined')}) != len(quarantined_groups) ({len(q_groups)})."
                )
            if actual_groups is not None and qa.get("groups_built") != actual_groups:
                audit_findings.append(
                    f"quarantine_audit.groups_built ({qa.get('groups_built')}) != actual catalog groups ({actual_groups})."
                )
            # Recompute quarantine summary totals
            q_area_sum = 0.0
            q_vol_sum = 0.0
            q_max_h = 0.0
            q_gids: set[str] = set()
            for qg in q_groups:
                if not isinstance(qg, dict):
                    audit_findings.append("quarantine_audit.quarantined_groups contains non-object entry.")
                    continue
                q_gids.add(str(qg.get("group_id", "")))
                try:
                    qa_i = float(qg.get("area_m2", 0.0))
                    qv_i = float(qg.get("estimated_volume_m3", 0.0))
                    qh_i = float(qg.get("max_height_m", 0.0))
                    if not (math.isfinite(qa_i) and math.isfinite(qv_i) and math.isfinite(qh_i)):
                        audit_findings.append("quarantine_audit.quarantined_groups contains non-finite impact metrics.")
                    else:
                        q_area_sum += qa_i
                        q_vol_sum += qv_i
                        if qh_i > q_max_h:
                            q_max_h = qh_i
                except (TypeError, ValueError):
                    audit_findings.append("quarantine_audit.quarantined_groups contains non-numeric impact metrics.")
            if catalog_group_ids is not None:
                overlap_bq = catalog_group_ids & q_gids
                if overlap_bq:
                    audit_findings.append(
                        f"Group IDs appear in BOTH built catalog and quarantine_audit: {sorted(overlap_bq)[:10]}."
                    )
            for k_sum, exp_v in (
                ("quarantined_total_area_m2", q_area_sum),
                ("quarantined_total_estimated_volume_m3", q_vol_sum),
                ("quarantined_max_height_m", q_max_h),
            ):
                if k_sum in qa:
                    v_decl, verr = _parse_finite_manifest_number(qa[k_sum], f"quarantine_audit.{k_sum}", min_val=0.0)
                    if verr:
                        audit_findings.append(verr)
                    elif v_decl is not None and abs(v_decl - exp_v) > max(0.05, 1e-3 * max(exp_v, 1.0)):
                        audit_findings.append(
                            f"quarantine_audit.{k_sum} ({v_decl}) disagrees with recomputed total ({exp_v:.3f})."
                        )

        # Cross-check incomplete_relations full list against manifest.source_integrity
        qa_inc_list = qa.get("incomplete_relations")
        if isinstance(qa_inc_list, list):
            qa_inc_tot = len(qa_inc_list)
            qa_inc_dom = sum(1 for item in qa_inc_list if isinstance(item, dict) and item.get("in_requested_aoi"))
            if "incomplete_relations_total" in src_int and src_int["incomplete_relations_total"] != qa_inc_tot:
                audit_findings.append(
                    f"manifest.source_integrity.incomplete_relations_total ({src_int['incomplete_relations_total']}) "
                    f"disagrees with quarantine_audit.json incomplete_relations count ({qa_inc_tot})."
                )
            if "incomplete_relations_in_domain" in src_int and src_int["incomplete_relations_in_domain"] != qa_inc_dom:
                audit_findings.append(
                    f"manifest.source_integrity.incomplete_relations_in_domain ({src_int['incomplete_relations_in_domain']}) "
                    f"disagrees with quarantine_audit.json in-domain count ({qa_inc_dom})."
                )
            if "incomplete_relations_in_domain" in qa and qa["incomplete_relations_in_domain"] != qa_inc_dom:
                audit_findings.append(
                    f"quarantine_audit.incomplete_relations_in_domain ({qa['incomplete_relations_in_domain']}) "
                    f"disagrees with list count ({qa_inc_dom})."
                )

    # Cross-check fusion_and_height_audit.json ingest_stats.osm incomplete relation counters
    fa = parsed_audits.get("fusion_and_height_audit.json")
    if isinstance(fa, dict):
        osm_st = _safe_dict(_safe_dict(fa, "ingest_stats"), "osm")
        if osm_st:
            osm_inc_tot = osm_st.get("incomplete_relations_total", osm_st.get("incomplete_relations"))
            if osm_inc_tot is not None and "incomplete_relations_total" in src_int:
                if osm_inc_tot != src_int["incomplete_relations_total"]:
                    audit_findings.append(
                        f"fusion_and_height_audit ingest_stats.osm.incomplete_relations_total ({osm_inc_tot}) "
                        f"disagrees with manifest.source_integrity.incomplete_relations_total ({src_int['incomplete_relations_total']})."
                    )
            osm_inc_dom = osm_st.get("incomplete_relations_in_domain")
            if osm_inc_dom is not None and "incomplete_relations_in_domain" in src_int:
                if osm_inc_dom != src_int["incomplete_relations_in_domain"]:
                    audit_findings.append(
                        f"fusion_and_height_audit ingest_stats.osm.incomplete_relations_in_domain ({osm_inc_dom}) "
                        f"disagrees with manifest.source_integrity.incomplete_relations_in_domain ({src_int['incomplete_relations_in_domain']})."
                    )

    return CheckResult(
        check="pipeline_audit_json_validity",
        category=AssessmentCategory.INPUT_COMPLETENESS,
        status=VerificationStatus.PASS if (not audit_findings and audit_tested == len(expected_roots)) else VerificationStatus.FAIL,
        required_for_full=True,
        coverage=CoverageInfo(tested=audit_tested, total=len(expected_roots), sampling=False),
        findings=tuple(audit_findings),
    )


def _compute_overall_acceptance(
    checks: list[CheckResult],
    level: VerificationLevel,
) -> VerificationStatus:
    """Compute global acceptance strictly from ALL required checks across ALL categories."""
    if any(c.status == VerificationStatus.FAIL for c in checks):
        return VerificationStatus.FAIL

    if level in (VerificationLevel.FULL, VerificationLevel.PROFILE):
        for c in checks:
            if c.required_for_full and (
                c.status in (VerificationStatus.SKIPPED, VerificationStatus.INCONCLUSIVE)
                or c.coverage.sampling
            ):
                return VerificationStatus.INCONCLUSIVE
    return VerificationStatus.PASS


def _aggregate_category(
    checks: list[CheckResult],
    category: AssessmentCategory,
    level: VerificationLevel,
) -> VerificationStatus:
    cat_checks = [c for c in checks if c.category == category]
    if not cat_checks:
        return VerificationStatus.NOT_APPLICABLE

    statuses = [c.status for c in cat_checks]
    if VerificationStatus.FAIL in statuses:
        return VerificationStatus.FAIL

    if level in (VerificationLevel.FULL, VerificationLevel.PROFILE):
        for c in cat_checks:
            if c.required_for_full and c.status in (
                VerificationStatus.SKIPPED,
                VerificationStatus.INCONCLUSIVE,
            ):
                return VerificationStatus.INCONCLUSIVE
            if c.required_for_full and c.coverage.sampling:
                return VerificationStatus.INCONCLUSIVE

    if VerificationStatus.INCONCLUSIVE in statuses:
        return VerificationStatus.INCONCLUSIVE

    if all(s == VerificationStatus.NOT_APPLICABLE for s in statuses):
        return VerificationStatus.NOT_APPLICABLE

    if any(s == VerificationStatus.SKIPPED for s in statuses) and not any(
        s == VerificationStatus.PASS for s in statuses
    ):
        return VerificationStatus.SKIPPED

    return VerificationStatus.PASS


def verify_artifact_directory(
    output_dir: pathlib.Path,
    *,
    level: VerificationLevel = VerificationLevel.FULL,
    profile: str | None = None,
    check_trimesh: bool = False,
    check_self_intersection: bool = True,
    quick_sample_limit: int = 2000,
    max_self_intersection_tris: int = 1_000_000,
) -> VerificationReport:
    """Run independent verification on a Geo2CFD canonical artifact directory."""
    if profile is not None and profile not in SUPPORTED_VERIFICATION_PROFILES:
        raise UnknownVerificationProfileError(
            f"Unknown verification profile {profile!r}. "
            f"Supported profiles: {sorted(SUPPORTED_VERIFICATION_PROFILES)}."
        )

    t0 = time.perf_counter()
    output_dir = pathlib.Path(output_dir)
    checks: list[CheckResult] = []
    hashes: dict[str, str] = {}

    def _initial_checks():
        for _key, fname in CANONICAL_FILES.items():
            p = output_dir / fname
            if p.exists() and p.is_file() and not p.is_symlink():
                hashes[fname] = sha256_file(p)

        manifest, manifest_err = _load_manifest(output_dir)
        comp_check, hash_check, source_rel_check, contract_check, is_pipeline_bundle = _evaluate_contract_and_completeness(
            output_dir, manifest, manifest_err, hashes
        )
        checks.append(comp_check)
        checks.append(hash_check)
        checks.append(source_rel_check)
        checks.append(contract_check)
        terrain_suit_check = _evaluate_terrain_suitability(manifest)
        checks.append(terrain_suit_check)

        embedding = _safe_dict(manifest, "embedding")
        req, _ = _parse_finite_manifest_number(embedding.get("requested_depth_m"), "embedding.requested_depth_m", min_val=0)
        minimum, _ = _parse_finite_manifest_number(embedding.get("min_acceptable_depth_m"), "embedding.min_acceptable_depth_m", min_val=0)
        terrain_meta = _safe_dict(manifest, "terrain")
        dsm = (terrain_meta.get("mode") == TerrainMode.DSM.value
               and terrain_meta.get("experimental_dsm_override") is True)
        return manifest, is_pipeline_bundle, terrain_suit_check, req, minimum, dsm

    initial, error = _run_checked_stage("manifest_initial_checks", AssessmentCategory.INPUT_COMPLETENESS, _initial_checks)
    if initial is None:
        assert error is not None
        checks.append(error)
        return VerificationReport(
            target_dir=str(output_dir), level=level, profile=profile, checks=tuple(checks),
            assessments={cat: _aggregate_category(checks, cat, level) for cat in AssessmentCategory},
            overall_acceptance=VerificationStatus.FAIL, evidence_hashes=hashes, elapsed_s=time.perf_counter() - t0,
        )
    manifest, is_pipeline_bundle, terrain_suit_check, req, minimum, is_dsm_override = initial
    emb_valid = req is not None and minimum is not None
    req_embed_m = req if req is not None else DEFAULT_EMBED_TARGET_M
    min_acc_embed_m = minimum if minimum is not None else DEFAULT_MIN_ACCEPTABLE_EMBED_M

    # 1. Terrain STL (wrapped under structured exception boundary)
    terrain_path = output_dir / CANONICAL_FILES["terrain_stl"]
    t_res, t_err = _run_checked_stage(
        "terrain_stl_integrity",
        AssessmentCategory.GEOMETRY_VALIDITY,
        lambda: verify_terrain_stl(terrain_path),
    )
    if t_err is not None or t_res is None:
        checks.append(t_err or CheckResult(
            check="terrain_stl_integrity",
            category=AssessmentCategory.GEOMETRY_VALIDITY,
            status=VerificationStatus.FAIL,
            coverage=CoverageInfo(tested=0, total=1, sampling=False),
            findings=("Terrain STL verification failed unexpectedly.",),
        ))
        terrain_mesh = None
    else:
        terrain_check, terrain_mesh = t_res
        checks.append(terrain_check)

    # 2. Buildings STL structure & quality (wrapped under structured exception boundary)
    buildings_path = output_dir / CANONICAL_FILES["buildings_stl"]
    b_res, b_err = _run_checked_stage(
        "buildings_stl_structure_and_quality",
        AssessmentCategory.GEOMETRY_VALIDITY,
        lambda: verify_stl_structure_and_quality(
            buildings_path,
            enforce_quality_gate=(profile == "strict-quality"),
        ),
    )
    if b_err is not None or b_res is None:
        checks.append(b_err or CheckResult(
            check="buildings_stl_structure_and_quality",
            category=AssessmentCategory.GEOMETRY_VALIDITY,
            status=VerificationStatus.FAIL,
            coverage=CoverageInfo(tested=0, total=1, sampling=False),
            findings=("Buildings STL verification failed unexpectedly.",),
        ))
        bld_stl = None
    else:
        bld_struct_check, bld_stl = b_res
        checks.append(bld_struct_check)

    # 3. Buildings topology, self-intersection, role sidecar, catalog, grounding, and above-ground features
    is_quick = level == VerificationLevel.QUICK
    roles_arr = None
    actual_groups: int | None = None
    catalog_group_ids: set[str] | None = None
    catalog_path = output_dir / CANONICAL_FILES["buildings_catalog"]
    members_path = output_dir / CANONICAL_FILES["building_members"]
    changes_path = output_dir / CANONICAL_FILES["geometry_changes"]

    try:
        if bld_stl is not None and bld_stl.n_triangles > 0:
            topo_res, topo_err = _run_checked_stage(
                "buildings_closed_shell_topology",
                AssessmentCategory.GEOMETRY_VALIDITY,
                lambda: verify_closed_shell_topology(bld_stl),
            )
            if topo_err is not None or topo_res is None:
                checks.append(topo_err)
                topo = None
            else:
                topo_check, topo = topo_res
                checks.append(topo_check)

            if check_self_intersection and not is_quick and topo is not None:
                si_res, si_err = _run_checked_stage(
                    "buildings_self_intersection",
                    AssessmentCategory.GEOMETRY_VALIDITY,
                    lambda: verify_self_intersections(
                        topo,
                        max_triangles_exhaustive=max_self_intersection_tris,
                    ),
                )
                checks.append(si_err if si_err is not None else si_res)
            else:
                checks.append(
                    CheckResult(
                        check="buildings_self_intersection",
                        category=AssessmentCategory.GEOMETRY_VALIDITY,
                        status=VerificationStatus.SKIPPED if (is_quick or not check_self_intersection) else VerificationStatus.INCONCLUSIVE,
                        required_for_full=True,
                        coverage=CoverageInfo(tested=0, total=bld_stl.n_triangles, sampling=True),
                        findings=(
                            "Self-intersection check skipped in quick mode or disabled by flag."
                            if (is_quick or not check_self_intersection)
                            else "Cannot evaluate self-intersections because topology stage failed.",
                        ),
                    )
                )

            if check_trimesh:
                tm_res, tm_err = _run_checked_stage(
                    "buildings_trimesh_crosscheck",
                    AssessmentCategory.GEOMETRY_VALIDITY,
                    lambda: verify_with_trimesh_optional(buildings_path),
                    required_for_full=False,
                )
                checks.append(tm_err if tm_err is not None else tm_res)

            roles_path = output_dir / CANONICAL_FILES["buildings_roles"]
            role_res, role_err = _run_checked_stage(
                "buildings_role_sidecar",
                AssessmentCategory.GEOMETRY_VALIDITY,
                lambda: verify_roles_sidecar(bld_stl, roles_path),
            )
            if role_err is not None or role_res is None:
                checks.append(role_err)
                roles_arr = None
            else:
                role_check, roles_arr = role_res
                checks.append(role_check)

            cat_res, cat_err = _run_checked_stage(
                "buildings_catalog_byte_spans_and_volumes",
                AssessmentCategory.GEOMETRY_VALIDITY,
                lambda: verify_catalog_and_group_volumes(
                    bld_stl,
                    catalog_path,
                    roles=roles_arr,
                    members_path=members_path,
                    requested_embed_m=req_embed_m,
                    require_planar_evidence=(not is_quick),
                    check_footprints=(not is_quick),
                ),
            )
            if cat_err is not None or cat_res is None:
                checks.append(cat_err)
                actual_groups = None
            else:
                checks.append(cat_res)
                actual_groups = int(cat_res.metrics.get("total_groups", 0))
                try:
                    ct_ids = pq.read_table(catalog_path, columns=["group_id"])
                    catalog_group_ids = {str(x) for x in ct_ids["group_id"].to_pylist()}
                except Exception:
                    catalog_group_ids = None

            mc_res, mc_err = _run_checked_stage(
                "parquet_provenance_and_changes_integrity",
                AssessmentCategory.INPUT_COMPLETENESS,
                lambda: verify_members_and_changes_parquets(
                    members_path,
                    changes_path,
                    catalog_path,
                    manifest=manifest,
                    quarantine_audit_path=output_dir / "quarantine_audit.json",
                ),
            )
            checks.append(mc_err if mc_err is not None else mc_res)

            if terrain_mesh is not None:
                gnd_res, gnd_err = _run_checked_stage(
                    "buildings_grounding_exact_overlay",
                    AssessmentCategory.GEOMETRY_VALIDITY,
                    lambda: verify_building_grounding(
                        bld_stl,
                        terrain_mesh,
                        roles=roles_arr,
                        requested_embed_m=req_embed_m,
                        min_acceptable_embed_m=min_acc_embed_m,
                        allow_dsm_roof_overlap=is_dsm_override,
                        sample_limit=quick_sample_limit if is_quick else None,
                    ),
                )
                checks.append(gnd_err if gnd_err is not None else gnd_res)
                if catalog_path.exists():
                    cfg_res, cfg_err = _run_checked_stage(
                        "catalog_footprint_grounding",
                        AssessmentCategory.GEOMETRY_VALIDITY,
                        lambda: verify_catalog_footprint_grounding(
                            catalog_path,
                            terrain_mesh,
                            min_acceptable_embed_m=min_acc_embed_m,
                            sample_limit=quick_sample_limit if is_quick else None,
                        ),
                    )
                    checks.append(cfg_err if cfg_err is not None else cfg_res)
            else:
                checks.append(
                    CheckResult(
                        check="buildings_grounding_exact_overlay",
                        category=AssessmentCategory.GEOMETRY_VALIDITY,
                        status=VerificationStatus.INCONCLUSIVE,
                        required_for_full=True,
                        coverage=CoverageInfo(tested=0, total=bld_stl.n_triangles, sampling=False),
                        findings=("Cannot evaluate grounding because terrain.stl failed validation.",),
                    )
                )

        # Manifest semantic counts, terrain hashes, and domain-vs-terrain geometry cross-checks
        if manifest is not None:
            def _check_manifest_semantic_counts() -> CheckResult:
                sem_findings: list[str] = []
                b_meta = manifest.get("buildings")
                t_meta = manifest.get("terrain")
                tested_counts = 0

                if not isinstance(b_meta, dict) or "groups" not in b_meta:
                    sem_findings.append("Manifest missing required integer 'buildings.groups'.")
                elif isinstance(b_meta["groups"], bool) or not isinstance(b_meta["groups"], int):
                    sem_findings.append(f"Manifest buildings.groups must be an integer, got {b_meta['groups']!r}.")
                elif actual_groups is not None:
                    tested_counts += 1
                    if b_meta["groups"] != actual_groups:
                        sem_findings.append(
                            f"Manifest buildings.groups ({b_meta['groups']}) disagrees with buildings_catalog.parquet ({actual_groups})."
                        )

                if not isinstance(b_meta, dict) or "triangles" not in b_meta:
                    sem_findings.append("Manifest missing required integer 'buildings.triangles'.")
                elif isinstance(b_meta["triangles"], bool) or not isinstance(b_meta["triangles"], int):
                    sem_findings.append(f"Manifest buildings.triangles must be an integer, got {b_meta['triangles']!r}.")
                elif bld_stl is not None:
                    tested_counts += 1
                    if b_meta["triangles"] != bld_stl.n_triangles:
                        sem_findings.append(
                            f"Manifest buildings.triangles ({b_meta['triangles']}) disagrees with buildings.stl ({bld_stl.n_triangles})."
                        )

                if not isinstance(t_meta, dict) or "triangles" not in t_meta:
                    sem_findings.append("Manifest missing required integer 'terrain.triangles'.")
                elif isinstance(t_meta["triangles"], bool) or not isinstance(t_meta["triangles"], int):
                    sem_findings.append(f"Manifest terrain.triangles must be an integer, got {t_meta['triangles']!r}.")
                elif terrain_mesh is not None:
                    tested_counts += 1
                    if t_meta["triangles"] != len(terrain_mesh.verts):
                        sem_findings.append(
                            f"Manifest terrain.triangles ({t_meta['triangles']}) disagrees with terrain.stl ({len(terrain_mesh.verts)})."
                        )

                # Terrain STL SHA256 and independent content_sha256 cross-checks (P1-05)
                if isinstance(t_meta, dict):
                    act_t_sha = hashes.get(CANONICAL_FILES["terrain_stl"])
                    decl_t_stl_sha = t_meta.get("stl_sha256")
                    if decl_t_stl_sha is not None and act_t_sha is not None:
                        if str(decl_t_stl_sha).lower() != act_t_sha.lower():
                            sem_findings.append(
                                f"Manifest terrain.stl_sha256 ({decl_t_stl_sha}) disagrees with actual terrain.stl SHA256 ({act_t_sha})."
                            )
                    decl_t_content_sha = t_meta.get("content_sha256")
                    if is_pipeline_bundle:
                        for key in ("content_sha256", "stl_sha256", "grid_shape", "resolution_m"):
                            if t_meta.get(key) is None:
                                sem_findings.append(f"Pipeline manifest missing terrain.{key}.")
                    if terrain_mesh is not None:
                        rec_c_sha, c_errs = _recompute_terrain_content_sha256_independent(terrain_mesh, output_dir, t_meta)
                        sem_findings.extend(c_errs)
                        if rec_c_sha is not None and decl_t_content_sha is not None and str(decl_t_content_sha).lower() != rec_c_sha:
                            sem_findings.append(
                                f"Manifest terrain.content_sha256 ({decl_t_content_sha}) disagrees with independently "
                                f"reconstructed terrain grid hash ({rec_c_sha})."
                            )

                # Domain delivered_domain_local vs actual terrain.stl XY bounding box cross-check
                dom_m = manifest.get("domain")
                if isinstance(dom_m, dict) and terrain_mesh is not None:
                    dl_vals, _ = _check_extent_dict(dom_m.get("delivered_domain_local"), "domain.delivered_domain_local")
                    if dl_vals is not None:
                        tx_min = float(terrain_mesh.verts[:, :, 0].min())
                        tx_max = float(terrain_mesh.verts[:, :, 0].max())
                        ty_min = float(terrain_mesh.verts[:, :, 1].min())
                        ty_max = float(terrain_mesh.verts[:, :, 1].max())
                        if (
                            abs(dl_vals["xmin"] - tx_min) > 1e-2
                            or abs(dl_vals["xmax"] - tx_max) > 1e-2
                            or abs(dl_vals["ymin"] - ty_min) > 1e-2
                            or abs(dl_vals["ymax"] - ty_max) > 1e-2
                        ):
                            sem_findings.append(
                                f"Manifest domain.delivered_domain_local ({dl_vals}) disagrees with terrain.stl XY bounds "
                                f"([{tx_min:.3f}, {ty_min:.3f}, {tx_max:.3f}, {ty_max:.3f}])."
                            )

                return CheckResult(
                    check="manifest_semantic_counts",
                    category=AssessmentCategory.MODELING_FIDELITY,
                    status=VerificationStatus.PASS if (not sem_findings and tested_counts == 3) else VerificationStatus.FAIL,
                    required_for_full=True,
                    coverage=CoverageInfo(tested=tested_counts, total=3, sampling=False),
                    metrics={
                        "actual_building_groups": actual_groups,
                        "actual_building_triangles": bld_stl.n_triangles if bld_stl is not None else None,
                        "actual_terrain_triangles": len(terrain_mesh.verts) if terrain_mesh is not None else None,
                    },
                    findings=tuple(sem_findings),
                )

            ms_res, ms_err = _run_checked_stage(
                "manifest_semantic_counts",
                AssessmentCategory.MODELING_FIDELITY,
                _check_manifest_semantic_counts,
            )
            checks.append(ms_err if ms_err is not None else ms_res)

            # Pipeline audit JSON validation & cross-checks
            if is_pipeline_bundle:
                pa_res, pa_err = _run_checked_stage(
                    "pipeline_audit_json_validity",
                    AssessmentCategory.INPUT_COMPLETENESS,
                    lambda: _cross_check_pipeline_audits(
                        output_dir,
                        manifest,
                        actual_groups=actual_groups,
                        catalog_group_ids=catalog_group_ids,
                    ),
                )
                checks.append(pa_err if pa_err is not None else pa_res)

        # 4. Above-ground features OBJ (verified against BOTH terrain AND delivered buildings.stl!)
        features_path = output_dir / CANONICAL_FILES["features_obj"]
        feat_meta = _safe_dict(manifest, "features")
        features_declared = feat_meta.get("present") is True
        raw_exp_segs = feat_meta.get("segments") if features_declared and "segments" in feat_meta else None
        expected_feat_segs = (
            raw_exp_segs
            if (isinstance(raw_exp_segs, int) and not isinstance(raw_exp_segs, bool) and raw_exp_segs >= 0)
            else None
        )
        if features_path.exists():
            if terrain_mesh is not None:
                f_res, f_err = _run_checked_stage(
                    "above_ground_features_exact",
                    AssessmentCategory.GEOMETRY_VALIDITY,
                    lambda: verify_above_ground_features(
                        features_path,
                        terrain_mesh,
                        buildings_stl=bld_stl,
                        expected_segments=int(expected_feat_segs) if expected_feat_segs is not None else None,
                    ),
                )
                checks.append(f_err if f_err is not None else f_res)
            else:
                checks.append(
                    CheckResult(
                        check="above_ground_features_exact",
                        category=AssessmentCategory.GEOMETRY_VALIDITY,
                        status=VerificationStatus.INCONCLUSIVE,
                        required_for_full=True,
                        coverage=CoverageInfo(tested=0, total=0, sampling=False),
                        findings=("Cannot evaluate feature clearance because terrain.stl failed validation.",),
                    )
                )
        elif features_declared:
            checks.append(
                CheckResult(
                    check="above_ground_features_exact",
                    category=AssessmentCategory.GEOMETRY_VALIDITY,
                    status=VerificationStatus.FAIL,
                    required_for_full=True,
                    coverage=CoverageInfo(tested=0, total=int(expected_feat_segs or 0), sampling=False),
                    findings=("Manifest declares features.present=true, but buildings_above.obj is missing.",),
                )
            )
        else:
            checks.append(
                CheckResult(
                    check="above_ground_features_exact",
                    category=AssessmentCategory.GEOMETRY_VALIDITY,
                    status=VerificationStatus.NOT_APPLICABLE,
                    required_for_full=False,
                    coverage=CoverageInfo(tested=0, total=0, sampling=False),
                    findings=("Optional buildings_above.obj not present and not declared in manifest.",),
                )
            )
    finally:
        if bld_stl is not None:
            bld_stl.close()

    # 4a. Integrated regional_experimental verification whenever enabled or present on disk
    reg_dir = output_dir / "regional_experimental"
    reg_meta = _safe_dict(manifest, "regional_experimental")
    if (reg_meta.get("enabled") is True) or reg_dir.exists():
        reg_manifest_path = reg_dir / "regional_manifest.json"
        reg_zero_retained = (
            isinstance(reg_meta, dict)
            and reg_meta.get("retained_groups") == 0
            and reg_meta.get("retained_triangles") == 0
        )

        def _check_regional_manifest() -> tuple[CheckResult, dict[str, Any]]:
            parsed_dict: dict[str, Any] = {}
            findings: list[str] = []
            if not reg_manifest_path.exists():
                findings.append("regional_experimental/regional_manifest.json is missing.")
            elif not reg_manifest_path.is_file() or reg_manifest_path.is_symlink():
                findings.append("regional_experimental/regional_manifest.json is not a regular file.")
            else:
                parsed_raw = _read_json(reg_manifest_path)
                if not isinstance(parsed_raw, dict):
                    findings.append(
                        f"regional_manifest.json root must be a JSON object, got {type(parsed_raw).__name__}."
                    )
                else:
                    parsed_dict = parsed_raw
                    reg_hashes = parsed_dict.get("artifacts_sha256")
                    if not isinstance(reg_hashes, dict) or not reg_hashes:
                        findings.append("regional_manifest.json is missing non-empty artifacts_sha256.")
                    else:
                        for rf_name, exp_sha in sorted(reg_hashes.items()):
                            rp_file, rpath_err = _is_safe_relative_artifact_path(reg_dir, str(rf_name))
                            if rpath_err or rp_file is None:
                                findings.append(rpath_err or f"Unsafe regional path: {rf_name}")
                                continue
                            empty_ok = reg_zero_retained and str(rf_name) == "buildings_retained.roles.uint8"
                            if not rp_file.exists() or (not empty_ok and rp_file.stat().st_size == 0):
                                findings.append(f"Regional artifact missing or empty: {rf_name}")
                                continue
                            act_sha = sha256_file(rp_file)
                            if act_sha.lower() != str(exp_sha).lower():
                                findings.append(f"Regional artifact SHA256 mismatch: {rf_name}")
            chk = CheckResult(
                check="regional_manifest_integrity",
                category=AssessmentCategory.INPUT_COMPLETENESS,
                status=VerificationStatus.PASS if not findings else VerificationStatus.FAIL,
                required_for_full=True,
                coverage=CoverageInfo(tested=1, total=1, sampling=False),
                findings=tuple(findings),
            )
            return chk, parsed_dict

        rm_res, rm_err = _run_checked_stage(
            "regional_manifest_integrity",
            AssessmentCategory.INPUT_COMPLETENESS,
            _check_regional_manifest,
        )
        if rm_err is not None or rm_res is None:
            checks.append(rm_err)
            reg_man_data: dict[str, Any] = {}
        else:
            rm_chk, reg_man_data = rm_res
            checks.append(rm_chk)

        ret_stl_path = reg_dir / "buildings_retained.stl"
        ret_roles_path = reg_dir / "buildings_retained.roles.uint8"
        ret_cat_path = reg_dir / "buildings_retained_catalog.parquet"
        rem_cat_path = reg_dir / "buildings_removed_catalog.parquet"
        tiles_path = reg_dir / "z0_residual_tiles.parquet"

        rs_res, rs_err = _run_checked_stage(
            "regional_retained_stl_structure_and_quality",
            AssessmentCategory.GEOMETRY_VALIDITY,
            lambda: verify_stl_structure_and_quality(
                ret_stl_path,
                check_name="regional_retained_stl_structure_and_quality",
                enforce_quality_gate=(profile == "strict-quality"),
                allow_empty=reg_zero_retained,
            ),
        )
        if rs_err is not None or rs_res is None:
            checks.append(rs_err)
            ret_stl_obj = None
        else:
            ret_struct_check, ret_stl_obj = rs_res
            checks.append(ret_struct_check)

        try:
            if ret_stl_obj is not None and ret_stl_obj.n_triangles > 0:
                rt_res, rt_err = _run_checked_stage(
                    "regional_retained_closed_shell_topology",
                    AssessmentCategory.GEOMETRY_VALIDITY,
                    lambda: verify_closed_shell_topology(
                        ret_stl_obj, check_name="regional_retained_closed_shell_topology"
                    ),
                )
                checks.append(rt_err if rt_err is not None else rt_res[0])

                rr_res, rr_err = _run_checked_stage(
                    "regional_retained_role_sidecar",
                    AssessmentCategory.GEOMETRY_VALIDITY,
                    lambda: verify_roles_sidecar(
                        ret_stl_obj, ret_roles_path, check_name="regional_retained_role_sidecar"
                    ),
                )
                checks.append(rr_err if rr_err is not None else rr_res[0])
        finally:
            if ret_stl_obj is not None:
                ret_stl_obj.close()

        def _run_regional_inventory() -> CheckResult:
            parse_errs: list[str] = []
            safe_reg_man = reg_man_data if isinstance(reg_man_data, dict) else {}
            dom_bnds = safe_reg_man.get("domain_bounds_xy")
            bnds_tuple: tuple[float, float, float, float] | None = None
            if dom_bnds is not None:
                if not isinstance(dom_bnds, (list, tuple)) or len(dom_bnds) != 4:
                    parse_errs.append(
                        f"regional_manifest.domain_bounds_xy must be a 4-element finite list, got {dom_bnds!r}."
                    )
                else:
                    coords_f: list[float] = []
                    for ci, cv in enumerate(dom_bnds):
                        fv, ferr = _parse_finite_manifest_number(cv, f"regional_manifest.domain_bounds_xy[{ci}]")
                        if ferr or fv is None:
                            parse_errs.append(ferr or f"Invalid regional_manifest.domain_bounds_xy[{ci}].")
                        else:
                            coords_f.append(fv)
                    if len(coords_f) == 4:
                        bnds_tuple = (coords_f[0], coords_f[1], coords_f[2], coords_f[3])
            else:
                dom_section = _safe_dict(manifest, "domain")
                dl = _safe_dict(dom_section, "delivered_domain_local")
                if dl and all(k in dl for k in ("xmin", "ymin", "xmax", "ymax")):
                    dl_vals, _ = _check_extent_dict(dl, "domain.delivered_domain_local")
                    if dl_vals is not None:
                        bnds_tuple = (dl_vals["xmin"], dl_vals["ymin"], dl_vals["xmax"], dl_vals["ymax"])

            raw_clr = safe_reg_man.get("perimeter_clearance_m", reg_meta.get("perimeter_clearance_m", 0.0))
            if raw_clr is None:
                perim_clr = 0.0
            else:
                clr_v, clr_err = _parse_finite_manifest_number(raw_clr, "regional_manifest.perimeter_clearance_m", min_val=0.0)
                if clr_err or clr_v is None:
                    parse_errs.append(clr_err or "Invalid regional_manifest.perimeter_clearance_m.")
                    perim_clr = 0.0
                else:
                    perim_clr = clr_v

            if parse_errs:
                return CheckResult(
                    check="regional_disjoint_inventory",
                    category=AssessmentCategory.MODELING_FIDELITY,
                    status=VerificationStatus.FAIL,
                    required_for_full=True,
                    coverage=CoverageInfo(tested=0, total=1, sampling=False),
                    findings=tuple(parse_errs),
                )
            return verify_regional_disjoint_inventory(
                buildings_path,
                output_dir / CANONICAL_FILES["buildings_catalog"],
                ret_stl_path,
                ret_cat_path,
                rem_cat_path,
                full_roles_path=output_dir / CANONICAL_FILES["buildings_roles"],
                retained_roles_path=ret_roles_path,
                residual_tiles_path=tiles_path,
                regional_manifest=safe_reg_man if safe_reg_man else None,
                perimeter_clearance_m=perim_clr,
                domain_bounds_xy=bnds_tuple,
            )

        ri_res, ri_err = _run_checked_stage(
            "regional_disjoint_inventory",
            AssessmentCategory.MODELING_FIDELITY,
            _run_regional_inventory,
        )
        checks.append(ri_err if ri_err is not None else ri_res)

    # 4b. Profile-specific acceptance checks
    if profile == "shenzhen-v31":
        p_findings: list[str] = []
        if terrain_suit_check.status != VerificationStatus.PASS:
            p_findings.append(
                f"shenzhen-v31 profile requires validated bare-earth or flat terrain suitability "
                f"(got {terrain_suit_check.status.value})."
            )
        if not emb_valid:
            p_findings.append("shenzhen-v31 profile requires finite numeric embedding thresholds in manifest.embedding.")
        elif req_embed_m < 4.0 - 1e-6:
            p_findings.append(f"shenzhen-v31 profile requires requested_depth_m >= 4.0 m (got {req_embed_m}).")
        gnd_chk = next((c for c in checks if c.check == "buildings_grounding_exact_overlay"), None)
        if gnd_chk is None:
            p_findings.append("shenzhen-v31 profile requires buildings_grounding_exact_overlay check result.")
        else:
            n_gnd_tris = int(gnd_chk.metrics.get("grounded_bottom_triangles", 0) or 0)
            meas_emb = gnd_chk.metrics.get("measured_min_embed_m")
            if n_gnd_tris == 0 or meas_emb is None:
                p_findings.append(
                    "shenzhen-v31 profile requires grounded buildings with measurable foundation embedding >= 2.5 m "
                    "(got 0 grounded bottom triangles / measured_min_embed_m=null)."
                )
            elif float(meas_emb) < 2.5 - 1e-6:
                p_findings.append(
                    f"shenzhen-v31 profile requires measured_min_embed_m >= 2.5 m (got {meas_emb})."
                )
        checks.append(
            CheckResult(
                check="profile_shenzhen_v31_acceptance",
                category=AssessmentCategory.MODELING_FIDELITY,
                status=VerificationStatus.PASS if not p_findings else VerificationStatus.FAIL,
                required_for_full=True,
                coverage=CoverageInfo(tested=1, total=1, sampling=False),
                metrics={"profile": "shenzhen-v31", "requested_embed_m": req_embed_m},
                findings=tuple(p_findings),
            )
        )

    # 5. Solver acceptance is explicitly NOT_APPLICABLE unless solver-specific acceptance evidence exists
    checks.append(
        CheckResult(
            check="solver_acceptance_evidence",
            category=AssessmentCategory.SOLVER_ACCEPTANCE,
            status=VerificationStatus.NOT_APPLICABLE,
            required_for_full=False,
            coverage=CoverageInfo(tested=0, total=0, sampling=False),
            findings=("No downstream solver mesh-generation acceptance evidence attached.",),
        )
    )

    assessments = {
        cat: _aggregate_category(checks, cat, level)
        for cat in AssessmentCategory
    }
    overall_acc = _compute_overall_acceptance(checks, level)

    return VerificationReport(
        target_dir=str(output_dir),
        level=level,
        profile=profile,
        checks=tuple(checks),
        assessments=assessments,
        overall_acceptance=overall_acc,
        evidence_hashes=hashes,
        elapsed_s=time.perf_counter() - t0,
    )
