"""Top-level independent verification runner with --quick / --full / --profile levels.

Computes five orthogonal assessments:
  1. geometry_validity
  2. terrain_suitability
  3. input_completeness
  4. modeling_fidelity
  5. solver_acceptance

In FULL and PROFILE modes, any missing required artifact, incomplete SHA256 coverage,
manifest semantic mismatch, unverified regional output, or FAIL / SKIPPED / INCONCLUSIVE
required check prevents ``overall_acceptance == PASS``.

Zero runtime imports from geo2cfd production geometry/terrain/fusion/regional modules.
"""
from __future__ import annotations

import json
import math
import pathlib
import time
from typing import Any

from geo2cfd.constants import (
    CANONICAL_FILES,
    DEFAULT_EMBED_TARGET_M,
    DEFAULT_MIN_ACCEPTABLE_EMBED_M,
    GEOMETRY_CONTRACT_EMBEDDED_SOLIDS,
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


def _safe_dict(mapping: dict[str, Any] | None, key: str) -> dict[str, Any]:
    """Return mapping[key] if it is a dict, else an empty dict (never raises AttributeError on bad types)."""
    if not isinstance(mapping, dict):
        return {}
    val = mapping.get(key)
    return val if isinstance(val, dict) else {}


def _parse_finite_manifest_number(raw: Any, field_name: str, *, min_val: float | None = None) -> tuple[float | None, str | None]:
    """Strictly parse a JSON number from manifest (rejects bool, strings like 'NaN', None, NaN, Inf)."""
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None, f"Manifest field '{field_name}' must be a finite JSON number, got {type(raw).__name__}: {raw!r}."
    val = float(raw)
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


def _check_extent_dict(ext: Any, field_name: str) -> list[str]:
    if not isinstance(ext, dict):
        return [f"Manifest field '{field_name}' must be an extent object with xmin/ymin/xmax/ymax."]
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
    return errs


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
    if exp_raw is True and mode_str == TerrainMode.FLAT.value:
        errs.append("Manifest terrain.experimental_dsm_override=true is incompatible with mode='flat'.")
    return errs


def _load_manifest(output_dir: pathlib.Path) -> tuple[dict[str, Any] | None, str | None]:
    mpath = output_dir / CANONICAL_FILES["manifest"]
    if not mpath.exists():
        return None, f"Missing manifest file: {mpath.name}"
    try:
        data = json.loads(mpath.read_text(encoding="utf-8"))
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
) -> tuple[CheckResult, CheckResult, CheckResult, CheckResult]:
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

    if bool((manifest or {}).get("pipeline_audits_required", False)):
        required_files.extend(PIPELINE_AUDIT_JSON_FILES)

    reg_meta = _safe_dict(manifest, "regional_experimental")
    reg_enabled = reg_meta.get("enabled") is True
    reg_zero_retained = (
        reg_enabled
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
            return True  # 0-byte role sidecar is valid when 0 triangles are retained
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

    # Full manifest artifacts_sha256 integrity check: ALL required non-manifest files MUST be covered!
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
        for fname, exp_sha in sorted(declared_hashes.items()):
            p = output_dir / str(fname)
            if not p.exists() or not p.is_file():
                missing_declared.append(str(fname))
                continue
            act_sha = actual_hashes.get(str(fname)) or sha256_file(p)
            actual_hashes[str(fname)] = act_sha
            if str(exp_sha).lower() != act_sha.lower():
                mismatched_declared.append(str(fname))
        h_findings: list[str] = []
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
                tested=len(declared_hashes) - len(missing_declared),
                total=max(len(declared_hashes), len(required_hashed)),
                sampling=False,
            ),
            metrics={
                "declared_artifacts": len(declared_hashes),
                "required_hashed_artifacts": len(required_hashed),
                "missing_from_hash_map": missing_from_hash_map,
                "missing_declared": missing_declared,
                "mismatched_sha256": mismatched_declared,
            },
            findings=tuple(h_findings),
        )

    # Source OSM relation completeness check (missing relation members in delivered domain)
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
        else:
            src_tested = 1
            inc_in_domain = raw_inc_dom
            inc_total = raw_inc_tot
            inc_list = src_int.get("incomplete_relations") or []
            if inc_in_domain > 0:
                sample_ids = [str(item.get("relation_id", "?")) for item in inc_list[:10] if isinstance(item, dict)]
                src_findings.append(
                    f"{inc_in_domain} OSM building/multipolygon relation(s) inside the requested AOI have missing or "
                    f"unreconstructable members ({sample_ids}); cannot emit an unconditional completeness PASS."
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

        sections: dict[str, dict[str, Any]] = {}
        for sec_name in _MANIFEST_REQUIRED_SECTIONS:
            sec_val = manifest.get(sec_name)
            if not isinstance(sec_val, dict):
                findings.append(f"manifest.json is missing required object section '{sec_name}'.")
            else:
                sections[sec_name] = sec_val

        # Declarative exact contract field checks (strict type-aware equality)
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
            elif f_sec.get("present") is True and "segments" in f_sec:
                seg_v = f_sec.get("segments")
                if isinstance(seg_v, bool) or not isinstance(seg_v, int) or seg_v < 0:
                    findings.append(f"Manifest features.segments must be a non-negative integer, got {seg_v!r}.")

        # Domain section is mandatory for pipeline outputs AND validated whenever explicitly non-null
        domain_required = bool(manifest.get("pipeline_audits_required", False))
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
                findings.extend(_check_extent_dict(dom_raw.get("requested_aoi_local"), "domain.requested_aoi_local"))
                findings.extend(_check_extent_dict(dom_raw.get("delivered_domain_local"), "domain.delivered_domain_local"))

        contract_check = CheckResult(
            check="geometry_contract_manifest",
            category=AssessmentCategory.MODELING_FIDELITY,
            status=VerificationStatus.PASS if not findings else VerificationStatus.FAIL,
            required_for_full=True,
            coverage=CoverageInfo(tested=1, total=1, sampling=False),
            metrics={"geometry_contract": gc, "length_unit": length_unit, "assembly": assembly if isinstance(assembly, dict) else None},
            findings=tuple(findings),
        )

    return comp_check, hash_check, source_rel_check, contract_check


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

    for key, fname in CANONICAL_FILES.items():
        p = output_dir / fname
        if p.exists() and p.is_file():
            hashes[fname] = sha256_file(p)

    manifest, manifest_err = _load_manifest(output_dir)
    comp_check, hash_check, source_rel_check, contract_check = _evaluate_contract_and_completeness(
        output_dir, manifest, manifest_err, hashes
    )
    checks.append(comp_check)
    checks.append(hash_check)
    checks.append(source_rel_check)
    checks.append(contract_check)
    terrain_suit_check = _evaluate_terrain_suitability(manifest)
    checks.append(terrain_suit_check)

    # Validate pipeline audit JSON files are actually parseable JSON with expected root types
    if manifest is not None and bool(manifest.get("pipeline_audits_required", False)):
        audit_json_findings: list[str] = []
        audit_tested = 0
        expected_roots = {
            "underground_audit.json": dict,
            "fusion_and_height_audit.json": dict,
            "quarantine_audit.json": dict,
            "attribution_report.json": list,
        }
        for af_name, exp_type in expected_roots.items():
            af_p = output_dir / af_name
            if not af_p.exists():
                continue
            try:
                parsed = json.loads(af_p.read_text(encoding="utf-8"))
                audit_tested += 1
                if not isinstance(parsed, exp_type):
                    audit_json_findings.append(
                        f"Audit file {af_name} root must be {exp_type.__name__}, got {type(parsed).__name__}."
                    )
            except Exception as exc:
                audit_json_findings.append(f"Audit file {af_name} is not valid JSON: {exc}")
        checks.append(
            CheckResult(
                check="pipeline_audit_json_validity",
                category=AssessmentCategory.INPUT_COMPLETENESS,
                status=VerificationStatus.PASS if (not audit_json_findings and audit_tested == len(expected_roots)) else VerificationStatus.FAIL,
                required_for_full=True,
                coverage=CoverageInfo(tested=audit_tested, total=len(expected_roots), sampling=False),
                findings=tuple(audit_json_findings),
            )
        )

    # Extract embedding & terrain mode from manifest with strict finite numeric validation
    emb_meta = (manifest or {}).get("embedding")
    req_embed_val = DEFAULT_EMBED_TARGET_M
    min_acc_embed_val = DEFAULT_MIN_ACCEPTABLE_EMBED_M
    emb_valid = True
    if isinstance(emb_meta, dict):
        rv, rerr = _parse_finite_manifest_number(emb_meta.get("requested_depth_m"), "embedding.requested_depth_m", min_val=0.0)
        mv, merr = _parse_finite_manifest_number(emb_meta.get("min_acceptable_depth_m"), "embedding.min_acceptable_depth_m", min_val=0.0)
        if rv is not None:
            req_embed_val = rv
        else:
            emb_valid = False
        if mv is not None:
            min_acc_embed_val = mv
        else:
            emb_valid = False
    else:
        emb_valid = False
    req_embed_m = req_embed_val
    min_acc_embed_m = min_acc_embed_val
    terrain_meta = (manifest or {}).get("terrain")
    terrain_mode_str = str(terrain_meta.get("mode", "")).lower() if isinstance(terrain_meta, dict) else ""
    raw_dsm_override = terrain_meta.get("experimental_dsm_override", False) if isinstance(terrain_meta, dict) else False
    # Require BOTH mode == "dsm" AND explicit boolean True override before tolerating roof overlap
    is_dsm_override = (terrain_mode_str == TerrainMode.DSM.value) and (raw_dsm_override is True)

    # 1. Terrain STL
    terrain_path = output_dir / CANONICAL_FILES["terrain_stl"]
    terrain_check, terrain_mesh = verify_terrain_stl(terrain_path)
    checks.append(terrain_check)

    # 2. Buildings STL structure & quality (strict-quality profile enforces AR/angle gate!)
    buildings_path = output_dir / CANONICAL_FILES["buildings_stl"]
    bld_struct_check, bld_stl = verify_stl_structure_and_quality(
        buildings_path,
        enforce_quality_gate=(profile == "strict-quality"),
    )
    checks.append(bld_struct_check)

    # 3. Buildings topology, self-intersection, role sidecar, catalog, grounding, and above-ground features
    is_quick = level == VerificationLevel.QUICK
    roles_arr = None
    try:
        if bld_stl is not None and bld_stl.n_triangles > 0:
            topo_check, topo = verify_closed_shell_topology(bld_stl)
            checks.append(topo_check)

            if check_self_intersection and not is_quick:
                checks.append(
                    verify_self_intersections(
                        topo,
                        max_triangles_exhaustive=max_self_intersection_tris,
                    )
                )
            else:
                checks.append(
                    CheckResult(
                        check="buildings_self_intersection",
                        category=AssessmentCategory.GEOMETRY_VALIDITY,
                        status=VerificationStatus.SKIPPED,
                        required_for_full=True,
                        coverage=CoverageInfo(tested=0, total=bld_stl.n_triangles, sampling=True),
                        findings=("Self-intersection check skipped in quick mode or disabled by flag.",),
                    )
                )

            if check_trimesh:
                checks.append(verify_with_trimesh_optional(buildings_path))

            roles_path = output_dir / CANONICAL_FILES["buildings_roles"]
            role_check, roles_arr = verify_roles_sidecar(bld_stl, roles_path)
            checks.append(role_check)

            catalog_path = output_dir / CANONICAL_FILES["buildings_catalog"]
            cat_check = verify_catalog_and_group_volumes(
                bld_stl,
                catalog_path,
                roles=roles_arr,
                require_planar_evidence=(not is_quick),
            )
            checks.append(cat_check)

            checks.append(
                verify_members_and_changes_parquets(
                    output_dir / CANONICAL_FILES["building_members"],
                    output_dir / CANONICAL_FILES["geometry_changes"],
                    catalog_path,
                    manifest=manifest,
                    quarantine_audit_path=output_dir / "quarantine_audit.json",
                )
            )

            # Manifest semantic count cross-checks against verified binary/Parquet artifacts
            if manifest is not None:
                sem_findings: list[str] = []
                b_meta = manifest.get("buildings")
                t_meta = manifest.get("terrain")
                actual_groups = int(cat_check.metrics.get("total_groups", 0))
                tested_counts = 0

                if not isinstance(b_meta, dict) or "groups" not in b_meta:
                    sem_findings.append("Manifest missing required integer 'buildings.groups'.")
                elif isinstance(b_meta["groups"], bool) or not isinstance(b_meta["groups"], int):
                    sem_findings.append(f"Manifest buildings.groups must be an integer, got {b_meta['groups']!r}.")
                else:
                    tested_counts += 1
                    if b_meta["groups"] != actual_groups:
                        sem_findings.append(
                            f"Manifest buildings.groups ({b_meta['groups']}) disagrees with buildings_catalog.parquet ({actual_groups})."
                        )

                if not isinstance(b_meta, dict) or "triangles" not in b_meta:
                    sem_findings.append("Manifest missing required integer 'buildings.triangles'.")
                elif isinstance(b_meta["triangles"], bool) or not isinstance(b_meta["triangles"], int):
                    sem_findings.append(f"Manifest buildings.triangles must be an integer, got {b_meta['triangles']!r}.")
                else:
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

                checks.append(
                    CheckResult(
                        check="manifest_semantic_counts",
                        category=AssessmentCategory.MODELING_FIDELITY,
                        status=VerificationStatus.PASS if (not sem_findings and tested_counts == 3) else VerificationStatus.FAIL,
                        required_for_full=True,
                        coverage=CoverageInfo(tested=tested_counts, total=3, sampling=False),
                        metrics={
                            "actual_building_groups": actual_groups,
                            "actual_building_triangles": bld_stl.n_triangles,
                            "actual_terrain_triangles": len(terrain_mesh.verts) if terrain_mesh is not None else None,
                        },
                        findings=tuple(sem_findings),
                    )
                )

            if terrain_mesh is not None:
                checks.append(
                    verify_building_grounding(
                        bld_stl,
                        terrain_mesh,
                        roles=roles_arr,
                        requested_embed_m=req_embed_m,
                        min_acceptable_embed_m=min_acc_embed_m,
                        allow_dsm_roof_overlap=is_dsm_override,
                        sample_limit=quick_sample_limit if is_quick else None,
                    )
                )
                if catalog_path.exists():
                    checks.append(
                        verify_catalog_footprint_grounding(
                            catalog_path,
                            terrain_mesh,
                            min_acceptable_embed_m=min_acc_embed_m,
                            sample_limit=quick_sample_limit if is_quick else None,
                        )
                    )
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
                checks.append(
                    verify_above_ground_features(
                        features_path,
                        terrain_mesh,
                        buildings_stl=bld_stl,
                        expected_segments=int(expected_feat_segs) if expected_feat_segs is not None else None,
                    )
                )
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
        reg_man_data: dict[str, Any] = {}
        reg_hash_findings: list[str] = []
        reg_zero_retained = (
            isinstance(reg_meta, dict)
            and reg_meta.get("retained_groups") == 0
            and reg_meta.get("retained_triangles") == 0
        )
        if not reg_manifest_path.exists():
            reg_hash_findings.append("regional_experimental/regional_manifest.json is missing.")
        else:
            try:
                reg_man_data = json.loads(reg_manifest_path.read_text(encoding="utf-8"))
                reg_hashes = reg_man_data.get("artifacts_sha256") or {}
                if not isinstance(reg_hashes, dict) or not reg_hashes:
                    reg_hash_findings.append("regional_manifest.json is missing non-empty artifacts_sha256.")
                else:
                    for rf_name, exp_sha in sorted(reg_hashes.items()):
                        rp_file = reg_dir / str(rf_name)
                        empty_ok = reg_zero_retained and str(rf_name) == "buildings_retained.roles.uint8"
                        if not rp_file.exists() or (not empty_ok and rp_file.stat().st_size == 0):
                            reg_hash_findings.append(f"Regional artifact missing or empty: {rf_name}")
                            continue
                        act_sha = sha256_file(rp_file)
                        if act_sha.lower() != str(exp_sha).lower():
                            reg_hash_findings.append(f"Regional artifact SHA256 mismatch: {rf_name}")
            except Exception as exc:
                reg_hash_findings.append(f"Failed parsing regional_manifest.json: {exc}")

        checks.append(
            CheckResult(
                check="regional_manifest_integrity",
                category=AssessmentCategory.INPUT_COMPLETENESS,
                status=VerificationStatus.PASS if not reg_hash_findings else VerificationStatus.FAIL,
                required_for_full=True,
                coverage=CoverageInfo(tested=1, total=1, sampling=False),
                findings=tuple(reg_hash_findings),
            )
        )

        ret_stl_path = reg_dir / "buildings_retained.stl"
        ret_roles_path = reg_dir / "buildings_retained.roles.uint8"
        ret_cat_path = reg_dir / "buildings_retained_catalog.parquet"
        rem_cat_path = reg_dir / "buildings_removed_catalog.parquet"
        tiles_path = reg_dir / "z0_residual_tiles.parquet"

        ret_struct_check, ret_stl_obj = verify_stl_structure_and_quality(
            ret_stl_path,
            check_name="regional_retained_stl_structure_and_quality",
            enforce_quality_gate=(profile == "strict-quality"),
            allow_empty=reg_zero_retained,
        )
        checks.append(ret_struct_check)
        try:
            if ret_stl_obj is not None and ret_stl_obj.n_triangles > 0:
                ret_topo_check, _ = verify_closed_shell_topology(
                    ret_stl_obj, check_name="regional_retained_closed_shell_topology"
                )
                checks.append(ret_topo_check)
                ret_role_check, _ = verify_roles_sidecar(
                    ret_stl_obj, ret_roles_path, check_name="regional_retained_role_sidecar"
                )
                checks.append(ret_role_check)
        finally:
            if ret_stl_obj is not None:
                ret_stl_obj.close()

        dom_bnds = reg_man_data.get("domain_bounds_xy")
        if dom_bnds is None and isinstance((manifest or {}).get("domain"), dict):
            dl = (manifest["domain"].get("delivered_domain_local") or {})
            if all(k in dl for k in ("xmin", "ymin", "xmax", "ymax")):
                dom_bnds = [dl["xmin"], dl["ymin"], dl["xmax"], dl["ymax"]]
        bnds_tuple = (
            (float(dom_bnds[0]), float(dom_bnds[1]), float(dom_bnds[2]), float(dom_bnds[3]))
            if isinstance(dom_bnds, (list, tuple)) and len(dom_bnds) == 4
            else None
        )
        perim_clr = float(reg_man_data.get("perimeter_clearance_m", reg_meta.get("perimeter_clearance_m", 0.0)) or 0.0)
        checks.append(
            verify_regional_disjoint_inventory(
                buildings_path,
                output_dir / CANONICAL_FILES["buildings_catalog"],
                ret_stl_path,
                ret_cat_path,
                rem_cat_path,
                residual_tiles_path=tiles_path,
                perimeter_clearance_m=perim_clr,
                domain_bounds_xy=bnds_tuple,
            )
        )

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
