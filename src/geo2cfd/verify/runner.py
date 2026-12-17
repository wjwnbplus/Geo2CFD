"""Top-level independent verification runner with --quick / --full / --profile levels.

Computes five orthogonal assessments (Astra audit §6.3):
  1. geometry_validity
  2. terrain_suitability
  3. input_completeness
  4. modeling_fidelity
  5. solver_acceptance

Enforces the strict full-pass rule: in FULL mode, any missing required artifact or any
FAIL / SKIPPED / INCONCLUSIVE required check prevents ``geometry_validity == PASS``.

Zero runtime imports from geo2cfd production geometry/terrain/fusion/regional modules.
"""
from __future__ import annotations

import json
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
from geo2cfd.verify.catalog import verify_catalog_and_group_volumes, verify_roles_sidecar
from geo2cfd.verify.features import verify_above_ground_features
from geo2cfd.verify.grounding import verify_building_grounding, verify_catalog_footprint_grounding
from geo2cfd.verify.intersection import verify_self_intersections
from geo2cfd.verify.stl import sha256_file, verify_stl_structure_and_quality
from geo2cfd.verify.terrain import verify_terrain_stl
from geo2cfd.verify.topology import verify_closed_shell_topology, verify_with_trimesh_optional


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
    """Evaluate terrain suitability independently from geometric correctness (Astra §1.1 & §6.3)."""
    if manifest is None:
        return CheckResult(
            check="terrain_suitability_declaration",
            category=AssessmentCategory.TERRAIN_SUITABILITY,
            status=VerificationStatus.INCONCLUSIVE,
            required_for_full=False,
            coverage=CoverageInfo(tested=0, total=1, sampling=False),
            findings=("Cannot assess terrain suitability because manifest.json is missing or invalid.",),
        )

    terrain_meta = manifest.get("terrain") or {}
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
    ):
        return CheckResult(
            check="terrain_suitability_declaration",
            category=AssessmentCategory.TERRAIN_SUITABILITY,
            status=VerificationStatus.PASS,
            required_for_full=False,
            coverage=CoverageInfo(tested=1, total=1, sampling=False),
            metrics={"terrain_mode": mode_str, "terrain_suitability": suit_str},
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
) -> tuple[CheckResult, CheckResult]:
    """Check manifest geometry contract and required canonical artifact presence."""
    required_files = [
        CANONICAL_FILES["terrain_stl"],
        CANONICAL_FILES["buildings_stl"],
        CANONICAL_FILES["buildings_roles"],
        CANONICAL_FILES["buildings_catalog"],
        CANONICAL_FILES["manifest"],
    ]
    present = [f for f in required_files if (output_dir / f).exists()]
    missing = [f for f in required_files if not (output_dir / f).exists()]

    comp_check = CheckResult(
        check="canonical_artifacts_completeness",
        category=AssessmentCategory.INPUT_COMPLETENESS,
        status=VerificationStatus.PASS if not missing else VerificationStatus.FAIL,
        required_for_full=True,
        coverage=CoverageInfo(tested=len(present), total=len(required_files), sampling=False),
        metrics={"present": present, "missing": missing},
        findings=tuple(f"Missing required canonical artifact: {m}" for m in missing),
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
        assembly = manifest.get("assembly") or {}
        findings: list[str] = []
        if gc != GEOMETRY_CONTRACT_EMBEDDED_SOLIDS:
            findings.append(
                f"Unsupported or missing geometry_contract={gc!r} (v0.1.0 requires {GEOMETRY_CONTRACT_EMBEDDED_SOLIDS!r})."
            )
        if assembly.get("closed_fluid_domain") is True:
            findings.append(
                "Manifest falsely claims closed_fluid_domain=true under embedded_solids contract."
            )
        contract_check = CheckResult(
            check="geometry_contract_manifest",
            category=AssessmentCategory.MODELING_FIDELITY,
            status=VerificationStatus.PASS if not findings else VerificationStatus.FAIL,
            required_for_full=True,
            coverage=CoverageInfo(tested=1, total=1, sampling=False),
            metrics={"geometry_contract": gc, "assembly": assembly},
            findings=tuple(findings),
        )

    return comp_check, contract_check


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
    t0 = time.perf_counter()
    output_dir = pathlib.Path(output_dir)
    checks: list[CheckResult] = []
    hashes: dict[str, str] = {}

    for key, fname in CANONICAL_FILES.items():
        p = output_dir / fname
        if p.exists() and p.is_file():
            hashes[fname] = sha256_file(p)

    manifest, manifest_err = _load_manifest(output_dir)
    comp_check, contract_check = _evaluate_contract_and_completeness(output_dir, manifest, manifest_err)
    checks.append(comp_check)
    checks.append(contract_check)
    checks.append(_evaluate_terrain_suitability(manifest))

    # Extract embedding thresholds from manifest if declared
    emb_meta = (manifest or {}).get("embedding") or {}
    req_embed_m = float(emb_meta.get("requested_depth_m", DEFAULT_EMBED_TARGET_M))
    min_acc_embed_m = float(emb_meta.get("min_acceptable_depth_m", DEFAULT_MIN_ACCEPTABLE_EMBED_M))

    # 1. Terrain STL
    terrain_path = output_dir / CANONICAL_FILES["terrain_stl"]
    terrain_check, terrain_mesh = verify_terrain_stl(terrain_path)
    checks.append(terrain_check)

    # 2. Buildings STL structure & quality
    buildings_path = output_dir / CANONICAL_FILES["buildings_stl"]
    bld_struct_check, bld_stl = verify_stl_structure_and_quality(buildings_path)
    checks.append(bld_struct_check)

    # 3. Buildings topology, self-intersection, role sidecar, catalog, grounding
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
            checks.append(verify_catalog_and_group_volumes(bld_stl, catalog_path, roles=roles_arr))

            if terrain_mesh is not None:
                checks.append(
                    verify_building_grounding(
                        bld_stl,
                        terrain_mesh,
                        roles=roles_arr,
                        requested_embed_m=req_embed_m,
                        min_acceptable_embed_m=min_acc_embed_m,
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
    finally:
        if bld_stl is not None:
            bld_stl.close()

    # 4. Above-ground features OBJ (if present)
    features_path = output_dir / CANONICAL_FILES["features_obj"]
    if features_path.exists():
        if terrain_mesh is not None:
            checks.append(verify_above_ground_features(features_path, terrain_mesh))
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
    else:
        checks.append(
            CheckResult(
                check="above_ground_features_exact",
                category=AssessmentCategory.GEOMETRY_VALIDITY,
                status=VerificationStatus.NOT_APPLICABLE,
                required_for_full=False,
                coverage=CoverageInfo(tested=0, total=0, sampling=False),
                findings=("Optional buildings_above.obj not present in output directory.",),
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

    return VerificationReport(
        target_dir=str(output_dir),
        level=level,
        profile=profile,
        checks=tuple(checks),
        assessments=assessments,
        evidence_hashes=hashes,
        elapsed_s=time.perf_counter() - t0,
    )
