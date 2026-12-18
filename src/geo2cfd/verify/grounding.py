"""Independent building grounding verifier using exact terrain-triangle overlay.

Instead of sampling only triangle vertices and centroid (which can miss interior terrain
peaks, ridges, and pits), every downward-facing building triangle is clipped analytically
against all overlapping triangles of the delivered ``terrain.stl`` to obtain exact
``[T_min, T_max]`` extrema over the full triangle interior.

Zero runtime imports from geo2cfd production geometry/terrain/fusion/regional modules.
"""
from __future__ import annotations

import pathlib

import numpy as np

from geo2cfd.constants import (
    DEFAULT_EMBED_TARGET_M,
    DEFAULT_MIN_ACCEPTABLE_EMBED_M,
    ROLE_FOUNDATION_BOTTOM,
    ROLE_SOFFIT,
)
from geo2cfd.contracts.audit import (
    AssessmentCategory,
    CheckResult,
    CoverageInfo,
    VerificationStatus,
)
from geo2cfd.verify.stl import BinarySTLData
from geo2cfd.verify.terrain import DeliveredTerrainMesh


def verify_building_grounding(
    stl: BinarySTLData,
    terrain_mesh: DeliveredTerrainMesh,
    *,
    roles: np.ndarray | None = None,
    requested_embed_m: float = DEFAULT_EMBED_TARGET_M,
    min_acceptable_embed_m: float = DEFAULT_MIN_ACCEPTABLE_EMBED_M,
    check_name: str = "buildings_grounding_exact_overlay",
    uncovered_area_tol_m2: float = 1e-4,
    roof_pierce_tol_m: float = 0.05,
    allow_dsm_roof_overlap: bool = False,
    sample_limit: int | None = None,
) -> CheckResult:
    """Verify exact grounding, soffit clearance, and roof clearance against delivered terrain triangles."""
    n_tris = stl.n_triangles
    if (
        isinstance(requested_embed_m, bool)
        or isinstance(min_acceptable_embed_m, bool)
        or not (np.isfinite(float(requested_embed_m)) and np.isfinite(float(min_acceptable_embed_m)))
        or float(requested_embed_m) < 0.0
        or float(min_acceptable_embed_m) < 0.0
    ):
        return CheckResult(
            check=check_name,
            category=AssessmentCategory.GEOMETRY_VALIDITY,
            status=VerificationStatus.FAIL,
            coverage=CoverageInfo(tested=0, total=n_tris, sampling=False),
            findings=(
                f"Invalid embedding threshold(s): requested_embed_m={requested_embed_m!r}, "
                f"min_acceptable_embed_m={min_acceptable_embed_m!r} (must be finite non-negative numbers).",
            ),
        )
    if n_tris == 0:
        return CheckResult(
            check=check_name,
            category=AssessmentCategory.GEOMETRY_VALIDITY,
            status=VerificationStatus.FAIL,
            coverage=CoverageInfo(tested=0, total=0, sampling=False),
            findings=("Cannot check grounding on an empty building STL.",),
        )

    verts = np.asarray(stl.records["vertices"], dtype=np.float64)
    e1 = verts[:, 1, :] - verts[:, 0, :]
    e2 = verts[:, 2, :] - verts[:, 0, :]
    cross = np.cross(e1, e2)
    area2 = np.linalg.norm(cross, axis=1)
    unit_z = np.where(area2 > 0.0, cross[:, 2] / np.where(area2 > 0.0, area2, 1.0), 0.0)

    down_indices = np.nonzero(unit_z < -0.95)[0]
    total_down = int(len(down_indices))

    if total_down == 0:
        return CheckResult(
            check=check_name,
            category=AssessmentCategory.GEOMETRY_VALIDITY,
            status=VerificationStatus.FAIL,
            coverage=CoverageInfo(tested=0, total=0, sampling=False),
            findings=("No downward-facing bottom or soffit triangles found in building STL.",),
        )

    sampling = False
    if sample_limit is not None and total_down > sample_limit:
        rng = np.random.default_rng(42)
        test_indices = np.sort(rng.choice(down_indices, size=sample_limit, replace=False))
        sampling = True
    else:
        test_indices = down_indices

    n_grounded = 0
    n_floating = 0
    n_soffit = 0
    n_piercing = 0
    n_oob = 0
    n_role_mismatch = 0

    min_embed_m = float("inf")
    min_soffit_clear_m = float("inf")
    worst_pierce_m = 0.0

    has_roles = roles is not None and len(roles) == n_tris

    for idx_i in test_indices:
        idx = int(idx_i)
        tri = verts[idx]
        t_min, t_max, uncovered = terrain_mesh.triangle_z_extrema(tri[:, :2])
        if uncovered > uncovered_area_tol_m2 or not np.isfinite(t_min) or not np.isfinite(t_max):
            n_oob += 1
            continue

        z_min_b = float(tri[:, 2].min())
        z_max_b = float(tri[:, 2].max())

        embed_margin = t_min - z_max_b      # > 0 means strictly below terrain everywhere
        soffit_margin = z_min_b - t_max     # > 0 means strictly above terrain everywhere

        if embed_margin > 0.0:
            n_grounded += 1
            if embed_margin < min_embed_m:
                min_embed_m = embed_margin
            if embed_margin < min_acceptable_embed_m:
                n_floating += 1
            if has_roles and int(roles[idx]) != int(ROLE_FOUNDATION_BOTTOM):
                n_role_mismatch += 1
        elif soffit_margin > 0.0:
            n_soffit += 1
            if soffit_margin < min_soffit_clear_m:
                min_soffit_clear_m = soffit_margin
            if has_roles and int(roles[idx]) != int(ROLE_SOFFIT):
                n_role_mismatch += 1
        else:
            # Bottom triangle intersects or touches terrain interior (neither fully embedded nor fully above)
            n_piercing += 1
            pierce_amt = max(t_max - z_min_b, z_max_b - t_min, 0.0)
            if pierce_amt > worst_pierce_m:
                worst_pierce_m = pierce_amt

    # Also verify upward roof triangles for terrain peak penetration
    up_indices = np.nonzero(unit_z > 0.95)[0]
    total_roof = int(len(up_indices))
    if sample_limit is not None and total_roof > sample_limit:
        rng_r = np.random.default_rng(43)
        roof_test_indices = np.sort(rng_r.choice(up_indices, size=sample_limit, replace=False))
        sampling = True
    else:
        roof_test_indices = up_indices

    numerical_eps = 1e-4
    physical_count = 0
    worst_physical = 0.0
    n_roof_piercing = 0
    n_roof_oob = 0
    roof_pierced_area_m2 = 0.0
    worst_roof_pierce_m = 0.0
    min_roof_clear_m = float("inf")

    for idx_i in roof_test_indices:
        idx = int(idx_i)
        tri = verts[idx]
        t_min_r, t_max_r, uncovered_r = terrain_mesh.triangle_z_extrema(tri[:, :2])
        if uncovered_r > uncovered_area_tol_m2 or not np.isfinite(t_min_r) or not np.isfinite(t_max_r):
            n_roof_oob += 1
            continue
        z_min_r = float(tri[:, 2].min())
        clr_r = z_min_r - t_max_r
        if clr_r < min_roof_clear_m:
            min_roof_clear_m = clr_r
        pierce_r = t_max_r - z_min_r
        if pierce_r > numerical_eps:
            physical_count += 1
            worst_physical = max(worst_physical, pierce_r)
        if pierce_r > roof_pierce_tol_m:
            n_roof_piercing += 1
            roof_pierced_area_m2 += 0.5 * float(area2[idx])
            if pierce_r > worst_roof_pierce_m:
                worst_roof_pierce_m = pierce_r

    findings: list[str] = []
    if n_oob > 0:
        findings.append(f"{n_oob} downward building triangles extend outside the delivered terrain extent.")
    if n_roof_oob > 0:
        findings.append(f"{n_roof_oob} upward roof triangles extend outside the delivered terrain extent.")
    if n_floating > 0:
        findings.append(
            f"{n_floating} grounded bottom triangles have measured embedding < {min_acceptable_embed_m} m "
            f"(min measured: {min_embed_m:.4f} m)."
        )
    if n_piercing > 0:
        findings.append(
            f"{n_piercing} bottom/soffit triangles pierce the delivered terrain surface "
            f"(caught via exact interior terrain-triangle overlay)."
        )
    if n_role_mismatch > 0:
        findings.append(
            f"{n_role_mismatch} downward triangles have role sidecar inconsistent with "
            f"grounded vs elevated soffit position relative to terrain."
        )
    if n_roof_piercing > 0:
        findings.append(
            f"{n_roof_piercing} roof triangle(s) (total affected roof triangle area: {roof_pierced_area_m2:.2f} m^2, "
            f"upper bound on clipped intersection area) are pierced by terrain "
            f"(worst terrain-above-roof pierce: {worst_roof_pierce_m:.3f} m"
            f"{'; tolerated only under explicit DSM override' if allow_dsm_roof_overlap else ''})."
        )

    roof_ok = (n_roof_oob == 0) and (allow_dsm_roof_overlap or n_roof_piercing == 0)
    passed = (n_oob == 0) and (n_floating == 0) and (n_piercing == 0) and (n_role_mismatch == 0) and roof_ok
    return CheckResult(
        check=check_name,
        category=AssessmentCategory.GEOMETRY_VALIDITY,
        status=VerificationStatus.PASS if passed else VerificationStatus.FAIL,
        coverage=CoverageInfo(
            tested=int(len(test_indices) + len(roof_test_indices)),
            total=total_down + total_roof,
            sampling=sampling,
        ),
        metrics={
            "downward_triangles_total": total_down,
            "grounded_bottom_triangles": n_grounded,
            "floating_bottom_triangles": n_floating,
            "soffit_bottom_triangles": n_soffit,
            "terrain_piercing_bottom_triangles": n_piercing,
            "out_of_terrain_bottom_triangles": n_oob,
            "role_position_mismatches": n_role_mismatch,
            "roof_triangles_total": total_roof,
            "terrain_piercing_roof_triangles": n_roof_piercing,
            "out_of_terrain_roof_triangles": n_roof_oob,
            "affected_roof_triangle_area_m2": round(roof_pierced_area_m2, 3),
            "roof_pierced_area_m2": round(roof_pierced_area_m2, 3),
            "worst_roof_pierce_m": round(worst_roof_pierce_m, 5) if n_roof_piercing > 0 else 0.0,
            "physical_piercing_roof_triangles": physical_count,
            "worst_physical_roof_pierce_m": round(worst_physical, 6),
            "min_roof_clearance_above_terrain_m": None if min_roof_clear_m == float("inf") else round(min_roof_clear_m, 5),
            "requested_embedding_depth_m": float(requested_embed_m),
            "min_acceptable_embedding_depth_m": float(min_acceptable_embed_m),
            "measured_min_embed_m": None if min_embed_m == float("inf") else round(min_embed_m, 5),
            "measured_min_soffit_clearance_m": None if min_soffit_clear_m == float("inf") else round(min_soffit_clear_m, 5),
            "worst_pierce_depth_m": round(worst_pierce_m, 5) if n_piercing > 0 else 0.0,
        },
        tolerances={
            "min_acceptable_embed_m": min_acceptable_embed_m,
            "uncovered_area_tol_m2": uncovered_area_tol_m2,
            "roof_numerical_eps_m": numerical_eps,
            "roof_pierce_tol_m": roof_pierce_tol_m,
            "allow_dsm_roof_overlap": allow_dsm_roof_overlap,
        },
        findings=tuple(findings),
    )


def verify_catalog_footprint_grounding(
    catalog_path: pathlib.Path,
    terrain_mesh: DeliveredTerrainMesh,
    *,
    min_acceptable_embed_m: float = DEFAULT_MIN_ACCEPTABLE_EMBED_M,
    check_name: str = "catalog_footprint_grounding_exact",
    sample_limit: int | None = None,
) -> CheckResult:
    """Independently overlay catalog footprint polygons onto delivered terrain triangles."""
    import pyarrow.parquet as pq
    from shapely import from_wkb

    if isinstance(min_acceptable_embed_m, bool) or not np.isfinite(float(min_acceptable_embed_m)) or float(min_acceptable_embed_m) < 0.0:
        return CheckResult(
            check=check_name,
            category=AssessmentCategory.GEOMETRY_VALIDITY,
            status=VerificationStatus.FAIL,
            required_for_full=False,
            coverage=CoverageInfo(tested=0, total=0, sampling=False),
            findings=(f"Invalid min_acceptable_embed_m={min_acceptable_embed_m!r} (must be finite non-negative).",),
        )

    if not catalog_path.exists():
        return CheckResult(
            check=check_name,
            category=AssessmentCategory.GEOMETRY_VALIDITY,
            status=VerificationStatus.FAIL,
            coverage=CoverageInfo(tested=0, total=0, sampling=False),
            findings=(f"Missing catalog file: {catalog_path}",),
        )

    table = pq.read_table(catalog_path)
    cols = set(table.column_names)
    if "footprint_wkb" not in cols or "z_bot_m" not in cols:
        return CheckResult(
            check=check_name,
            category=AssessmentCategory.GEOMETRY_VALIDITY,
            status=VerificationStatus.NOT_APPLICABLE,
            required_for_full=False,
            coverage=CoverageInfo(tested=0, total=len(table), sampling=False),
            findings=("Catalog does not contain `footprint_wkb` and `z_bot_m` columns for polygon overlay.",),
        )

    n_rows = len(table)
    wkbs = table["footprint_wkb"].to_pylist()
    zbots = table["z_bot_m"].to_pylist()
    has_soffit = table["has_elevated_soffit"].to_pylist() if "has_elevated_soffit" in cols else [False] * n_rows

    sampling = False
    if sample_limit is not None and n_rows > sample_limit:
        rng = np.random.default_rng(42)
        indices = np.sort(rng.choice(n_rows, size=sample_limit, replace=False))
        sampling = True
    else:
        indices = np.arange(n_rows)

    n_tested = 0
    n_skipped_soffit = 0
    n_skipped_missing_wkb = 0
    n_skipped_missing_zbot = 0
    n_floating = 0
    n_oob = 0
    min_embed = float("inf")

    for i_idx in indices:
        i = int(i_idx)
        wkb = wkbs[i]
        zbot = zbots[i]
        if has_soffit[i]:
            n_skipped_soffit += 1
            continue
        if not wkb:
            n_skipped_missing_wkb += 1
            continue
        if zbot is None:
            n_skipped_missing_zbot += 1
            continue
        n_tested += 1
        geom = from_wkb(wkb)
        t_min, _, uncovered = terrain_mesh.polygon_z_extrema(geom)
        if uncovered > 1e-3 or not np.isfinite(t_min):
            n_oob += 1
            continue
        emb = t_min - float(zbot)
        if emb < min_embed:
            min_embed = emb
        if emb < min_acceptable_embed_m:
            n_floating += 1

    n_skipped_total = n_skipped_soffit + n_skipped_missing_wkb + n_skipped_missing_zbot
    skip_reasons: dict[str, int] = {}
    if n_skipped_soffit > 0:
        skip_reasons["has_elevated_soffit"] = n_skipped_soffit
    if n_skipped_missing_wkb > 0:
        skip_reasons["missing_footprint_wkb"] = n_skipped_missing_wkb
    if n_skipped_missing_zbot > 0:
        skip_reasons["missing_z_bot_m"] = n_skipped_missing_zbot

    findings: list[str] = []
    if n_oob > 0:
        findings.append(f"{n_oob} catalog footprints extend outside delivered terrain.")
    if n_floating > 0:
        findings.append(
            f"{n_floating} grounded catalog groups have exact polygon embedding < {min_acceptable_embed_m} m."
        )
    if n_skipped_soffit > 0:
        findings.append(
            f"Skipped {n_skipped_soffit} group(s) with elevated soffits (covered instead by triangle-level grounding)."
        )
    if n_skipped_missing_wkb > 0 or n_skipped_missing_zbot > 0:
        findings.append(
            f"Skipped {n_skipped_missing_wkb} group(s) missing footprint_wkb and {n_skipped_missing_zbot} missing z_bot_m."
        )

    if n_floating > 0 or n_oob > 0:
        status = VerificationStatus.FAIL
    elif n_tested == 0 and n_rows > 0:
        status = (
            VerificationStatus.NOT_APPLICABLE
            if (n_skipped_soffit > 0 and n_skipped_missing_wkb == 0 and n_skipped_missing_zbot == 0)
            else VerificationStatus.INCONCLUSIVE
        )
    elif n_rows == 0:
        status = VerificationStatus.NOT_APPLICABLE
    else:
        status = VerificationStatus.PASS

    return CheckResult(
        check=check_name,
        category=AssessmentCategory.GEOMETRY_VALIDITY,
        status=status,
        required_for_full=False,
        coverage=CoverageInfo(tested=n_tested, total=n_rows, sampling=sampling),
        metrics={
            "total_groups": n_rows,
            "tested_groups": n_tested,
            "skipped_groups": n_skipped_total,
            "skip_reasons": skip_reasons,
            "floating_groups": n_floating,
            "out_of_terrain_groups": n_oob,
            "measured_min_group_embed_m": None if min_embed == float("inf") else round(min_embed, 5),
        },
        tolerances={"min_acceptable_embed_m": min_acceptable_embed_m},
        findings=tuple(findings),
    )
