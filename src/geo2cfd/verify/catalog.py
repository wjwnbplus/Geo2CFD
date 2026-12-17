"""Independent triangle-role sidecar, catalog byte-span volume, and regional inventory verifiers.

Key independent checks (Astra audit §5.3, §6.2, §7.3):
- ``buildings.roles.uint8`` exact length, valid enum values, and normal-vector consistency;
- Per-group SHA256 verification against raw 50-byte STL records at ``[triangle_start : start+count]``;
- Per-group signed volume integrated DIRECTLY from serialized STL triangle bytes (NOT comparing two
  catalog columns against each other!);
- Optional independent planar-evidence reference volume ``sum(area * merged_interval_height)``;
- Regional disjoint inventory check ``B_full == B_explicit ⊔ B_removed`` and byte-exact retained STL check.

Zero runtime imports from geo2cfd production geometry/terrain/fusion/regional modules.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib

import numpy as np
import pyarrow.parquet as pq

from geo2cfd.constants import (
    ROLE_FACADE,
    ROLE_FOUNDATION_BOTTOM,
    ROLE_ROOF,
    ROLE_SOFFIT,
    VALID_ROLE_VALUES,
)
from geo2cfd.contracts.audit import (
    AssessmentCategory,
    CheckResult,
    CoverageInfo,
    VerificationStatus,
)
from geo2cfd.contracts.mesh import REQUIRED_CATALOG_COLUMNS
from geo2cfd.verify.stl import BinarySTLData, read_binary_stl


def _integrate_stl_signed_volume_f64(records: np.ndarray) -> float:
    """Exact shifted signed volume integrated directly from raw STL triangle vertices."""
    if len(records) == 0:
        return 0.0
    verts = np.asarray(records["vertices"], dtype=np.float64)
    ref = verts[0, 0, :]
    rel = verts - ref
    v6 = np.einsum("ij,ij->i", rel[:, 0, :], np.cross(rel[:, 1, :], rel[:, 2, :]))
    return float(np.sum(v6) / 6.0)


def _independent_planar_reference_volume(planar_json: str) -> float | None:
    """Independently compute volume from serialized planar face evidence ``[(area, [[b,t], ...]), ...]``."""
    if not planar_json:
        return None
    data = json.loads(planar_json)
    if not isinstance(data, list) or len(data) == 0:
        raise ValueError("planar_evidence_json must be a non-empty JSON list.")
    total = 0.0
    for item in data:
        if not isinstance(item, dict) or "area_m2" not in item or "intervals" not in item:
            raise ValueError("planar_evidence_json entry missing 'area_m2' or 'intervals'.")
        area = float(item["area_m2"])
        if not math.isfinite(area) or area < 0.0:
            raise ValueError(f"Invalid planar area_m2={area!r}")
        raw_ivs = []
        for pair in item["intervals"]:
            b, t = float(pair[0]), float(pair[1])
            if not (math.isfinite(b) and math.isfinite(t)):
                raise ValueError(f"Non-finite planar interval ({b}, {t})")
            if t > b:
                raw_ivs.append((b, t))
        raw_ivs.sort()
        if not raw_ivs:
            continue
        merged: list[list[float]] = [[raw_ivs[0][0], raw_ivs[0][1]]]
        for b, t in raw_ivs[1:]:
            if b <= merged[-1][1] + 1e-6:
                if t > merged[-1][1]:
                    merged[-1][1] = t
            else:
                merged.append([b, t])
        h_sum = sum(t - b for b, t in merged)
        total += area * h_sum
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError(f"Non-positive or non-finite planar reference volume: {total}")
    return float(total)


def verify_roles_sidecar(
    stl: BinarySTLData,
    roles_path: pathlib.Path,
    *,
    check_name: str = "buildings_role_sidecar",
) -> tuple[CheckResult, np.ndarray | None]:
    """Independently verify ``buildings.roles.uint8`` length, enum values, and normal consistency."""
    if not roles_path.exists():
        return (
            CheckResult(
                check=check_name,
                category=AssessmentCategory.GEOMETRY_VALIDITY,
                status=VerificationStatus.FAIL,
                coverage=CoverageInfo(tested=0, total=stl.n_triangles, sampling=False),
                findings=(f"Mandatory role sidecar missing: {roles_path.name}",),
            ),
            None,
        )

    raw_bytes = roles_path.read_bytes()
    roles = np.frombuffer(raw_bytes, dtype=np.uint8)
    n_tris = stl.n_triangles

    if len(roles) != n_tris:
        return (
            CheckResult(
                check=check_name,
                category=AssessmentCategory.GEOMETRY_VALIDITY,
                status=VerificationStatus.FAIL,
                coverage=CoverageInfo(tested=len(roles), total=n_tris, sampling=False),
                metrics={"role_bytes": len(roles), "stl_triangles": n_tris},
                findings=(
                    f"Role sidecar length ({len(roles)}) does not match STL triangle count ({n_tris}).",
                ),
            ),
            None,
        )

    uniq_vals = {int(x) for x in np.unique(roles)}
    invalid_vals = sorted(uniq_vals - VALID_ROLE_VALUES)
    n_invalid_codes = int(np.sum(~np.isin(roles, list(VALID_ROLE_VALUES))))

    # Geometric normal consistency check against independently recomputed triangle normals
    verts = np.asarray(stl.records["vertices"], dtype=np.float64)
    cross = np.cross(verts[:, 1, :] - verts[:, 0, :], verts[:, 2, :] - verts[:, 0, :])
    area2 = np.linalg.norm(cross, axis=1)
    nz = np.where(area2 > 0.0, cross[:, 2] / np.where(area2 > 0.0, area2, 1.0), 0.0)

    bad_roof = int(np.sum((roles == ROLE_ROOF) & (nz < 0.95)))
    bad_bottom = int(np.sum((roles == ROLE_FOUNDATION_BOTTOM) & (nz > -0.95)))
    bad_soffit = int(np.sum((roles == ROLE_SOFFIT) & (nz > -0.95)))
    bad_facade = int(np.sum((roles == ROLE_FACADE) & (np.abs(nz) > 0.05)))
    n_geom_mismatch = bad_roof + bad_bottom + bad_soffit + bad_facade

    findings: list[str] = []
    if n_invalid_codes > 0:
        findings.append(f"Role sidecar contains {n_invalid_codes} invalid role values: {invalid_vals}.")
    if n_geom_mismatch > 0:
        findings.append(
            f"Role sidecar has {n_geom_mismatch} triangles whose role contradicts recomputed normal "
            f"(bad_roof={bad_roof}, bad_bottom={bad_bottom}, bad_soffit={bad_soffit}, bad_facade={bad_facade})."
        )

    passed = (n_invalid_codes == 0) and (n_geom_mismatch == 0)
    role_counts = {
        "foundation_bottom": int(np.sum(roles == ROLE_FOUNDATION_BOTTOM)),
        "facade": int(np.sum(roles == ROLE_FACADE)),
        "roof": int(np.sum(roles == ROLE_ROOF)),
        "soffit": int(np.sum(roles == ROLE_SOFFIT)),
    }

    return (
        CheckResult(
            check=check_name,
            category=AssessmentCategory.GEOMETRY_VALIDITY,
            status=VerificationStatus.PASS if passed else VerificationStatus.FAIL,
            coverage=CoverageInfo(tested=n_tris, total=n_tris, sampling=False),
            metrics={
                "triangles": n_tris,
                "invalid_role_codes": n_invalid_codes,
                "normal_role_mismatches": n_geom_mismatch,
                "role_counts": role_counts,
            },
            findings=tuple(findings),
        ),
        roles,
    )


def verify_catalog_and_group_volumes(
    stl: BinarySTLData,
    catalog_path: pathlib.Path,
    *,
    roles: np.ndarray | None = None,
    require_planar_evidence: bool = True,
    check_name: str = "buildings_catalog_byte_spans_and_volumes",
    abs_vol_tol_m3: float = 0.05,
    rel_vol_tol: float = 1e-4,
) -> CheckResult:
    """Independently verify catalog schema, group STL byte spans, SHA256 hashes, and byte-integrated volumes."""
    if not catalog_path.exists():
        return CheckResult(
            check=check_name,
            category=AssessmentCategory.GEOMETRY_VALIDITY,
            status=VerificationStatus.FAIL,
            coverage=CoverageInfo(tested=0, total=0, sampling=False),
            findings=(f"Mandatory building catalog missing: {catalog_path.name}",),
        )

    table = pq.read_table(catalog_path)
    cols = set(table.column_names)
    missing_cols = [c for c in REQUIRED_CATALOG_COLUMNS if c not in cols]
    if missing_cols:
        return CheckResult(
            check=check_name,
            category=AssessmentCategory.GEOMETRY_VALIDITY,
            status=VerificationStatus.FAIL,
            coverage=CoverageInfo(tested=0, total=len(table), sampling=False),
            metrics={"missing_columns": missing_cols},
            findings=(f"Catalog missing required columns: {missing_cols}",),
        )

    n_rows = len(table)
    n_tris = stl.n_triangles
    group_ids = table["group_id"].to_pylist()
    tri_starts = table["triangle_start"].to_pylist()
    tri_counts = table["triangle_count"].to_pylist()
    tri_hashes = table["triangle_sha256"].to_pylist()
    role_starts = table["role_start"].to_pylist()
    role_counts = table["role_count"].to_pylist()
    expected_vols = table["expected_volume_m3"].to_pylist()
    planar_col = table["planar_evidence_json"].to_pylist() if "planar_evidence_json" in cols else [None] * n_rows

    n_dup_group_ids = n_rows - len(set(group_ids))
    n_oob_spans = 0
    n_overlap_tris = 0
    n_role_span_mismatch = 0
    n_sha_mismatch = 0
    n_vol_mismatch = 0
    n_nonfinite_vol = 0
    n_planar_mismatch = 0
    n_planar_parse_err = 0
    n_planar_missing = 0
    max_rel_err = 0.0
    sum_group_vol = 0.0

    # Track exact per-triangle coverage to detect overlaps or gaps regardless of catalog row ordering
    covered = np.zeros(n_tris, dtype=np.int32)

    for i in range(n_rows):
        st = int(tri_starts[i])
        cnt = int(tri_counts[i])
        ed = st + cnt
        r_st = int(role_starts[i])
        r_cnt = int(role_counts[i])

        if r_st != st or r_cnt != cnt:
            n_role_span_mismatch += 1
        if roles is not None and (r_st < 0 or r_st + r_cnt > len(roles)):
            n_role_span_mismatch += 1

        if st < 0 or cnt <= 0 or ed > n_tris:
            n_oob_spans += 1
            continue

        covered[st:ed] += 1
        rec_slice = stl.records[st:ed]

        actual_sha = hashlib.sha256(np.ascontiguousarray(rec_slice).tobytes()).hexdigest()
        if str(tri_hashes[i]).lower() != actual_sha:
            n_sha_mismatch += 1

        byte_vol = _integrate_stl_signed_volume_f64(rec_slice)
        sum_group_vol += byte_vol

        raw_exp = expected_vols[i]
        try:
            exp_vol = float(raw_exp) if raw_exp is not None else float("nan")
        except (TypeError, ValueError):
            exp_vol = float("nan")

        if (not math.isfinite(byte_vol)) or (not math.isfinite(exp_vol)) or exp_vol <= 0.0:
            n_nonfinite_vol += 1
            n_vol_mismatch += 1
        else:
            vol_diff = abs(byte_vol - exp_vol)
            tol = max(abs_vol_tol_m3, rel_vol_tol * max(abs(exp_vol), 1.0))
            rel_err = vol_diff / max(abs(exp_vol), 1.0)
            if rel_err > max_rel_err:
                max_rel_err = rel_err
            if byte_vol <= 0.0 or vol_diff > tol:
                n_vol_mismatch += 1

        ev_raw = planar_col[i]
        if ev_raw:
            try:
                planar_ref = _independent_planar_reference_volume(str(ev_raw))
            except (ValueError, TypeError, KeyError, json.JSONDecodeError):
                n_planar_parse_err += 1
                n_planar_mismatch += 1
                planar_ref = None
            if planar_ref is not None:
                p_tol = max(abs_vol_tol_m3, rel_vol_tol * max(abs(planar_ref), 1.0))
                if (not math.isfinite(byte_vol)) or abs(byte_vol - planar_ref) > p_tol:
                    n_planar_mismatch += 1
        elif require_planar_evidence:
            n_planar_missing += 1

    n_overlap_tris = int(np.sum(covered > 1))
    n_uncovered_tris = int(np.sum(covered == 0))

    global_stl_vol = _integrate_stl_signed_volume_f64(stl.records)
    global_vol_diff = abs(global_stl_vol - sum_group_vol)
    global_vol_ok = math.isfinite(global_stl_vol) and math.isfinite(sum_group_vol) and (
        global_vol_diff <= max(1.0, 1e-5 * max(abs(global_stl_vol), 1.0))
    )

    findings: list[str] = []
    if n_dup_group_ids > 0:
        findings.append(f"Catalog contains {n_dup_group_ids} duplicate group_id entries.")
    if n_oob_spans > 0:
        findings.append(f"Catalog has {n_oob_spans} out-of-bounds or empty triangle spans.")
    if n_overlap_tris > 0:
        findings.append(f"Catalog triangle spans overlap on {n_overlap_tris} STL triangles.")
    if n_uncovered_tris > 0:
        findings.append(f"{n_uncovered_tris} STL triangles are not covered by any catalog group span.")
    if n_role_span_mismatch > 0:
        findings.append(f"{n_role_span_mismatch} catalog rows have role_start/role_count mismatched with triangle span.")
    if n_sha_mismatch > 0:
        findings.append(
            f"{n_sha_mismatch} catalog groups failed raw STL byte-span SHA256 verification "
            f"(possible reordered catalog or mutated STL)."
        )
    if n_nonfinite_vol > 0:
        findings.append(f"{n_nonfinite_vol} catalog rows have NaN, Inf, null, or non-positive expected_volume_m3.")
    if n_vol_mismatch > 0:
        findings.append(
            f"{n_vol_mismatch} groups failed independent STL-byte signed volume vs expected_volume_m3 check."
        )
    if n_planar_parse_err > 0:
        findings.append(f"{n_planar_parse_err} catalog rows have malformed or non-finite planar_evidence_json.")
    if n_planar_missing > 0:
        findings.append(f"{n_planar_missing} catalog rows are missing required planar_evidence_json.")
    if n_planar_mismatch > 0:
        findings.append(
            f"{n_planar_mismatch} groups failed independent planar-evidence reference volume check."
        )
    if not global_vol_ok:
        findings.append(
            f"Global STL signed volume ({global_stl_vol:.3f} m^3) disagrees with sum of group volumes "
            f"({sum_group_vol:.3f} m^3)."
        )

    passed = (
        n_rows > 0
        and n_dup_group_ids == 0
        and n_oob_spans == 0
        and n_overlap_tris == 0
        and n_uncovered_tris == 0
        and n_role_span_mismatch == 0
        and n_sha_mismatch == 0
        and n_nonfinite_vol == 0
        and n_vol_mismatch == 0
        and n_planar_parse_err == 0
        and n_planar_missing == 0
        and n_planar_mismatch == 0
        and global_vol_ok
    )

    return CheckResult(
        check=check_name,
        category=AssessmentCategory.GEOMETRY_VALIDITY,
        status=VerificationStatus.PASS if passed else VerificationStatus.FAIL,
        coverage=CoverageInfo(tested=n_rows, total=n_rows, sampling=False),
        metrics={
            "total_groups": n_rows,
            "duplicate_group_ids": n_dup_group_ids,
            "oob_spans": n_oob_spans,
            "overlapping_triangles": n_overlap_tris,
            "uncovered_triangles": n_uncovered_tris,
            "role_span_mismatches": n_role_span_mismatch,
            "sha256_mismatches": n_sha_mismatch,
            "nonfinite_expected_volumes": n_nonfinite_vol,
            "per_group_volume_mismatches": n_vol_mismatch,
            "planar_evidence_parse_errors": n_planar_parse_err,
            "planar_evidence_missing": n_planar_missing,
            "planar_reference_volume_mismatches": n_planar_mismatch,
            "max_per_group_rel_vol_err": round(max_rel_err, 8),
            "global_stl_volume_m3": round(global_stl_vol, 4),
            "sum_group_volume_m3": round(sum_group_vol, 4),
            "global_volume_diff_m3": round(global_vol_diff, 6),
        },
        tolerances={"abs_vol_tol_m3": abs_vol_tol_m3, "rel_vol_tol": rel_vol_tol},
        findings=tuple(findings),
    )


def verify_regional_disjoint_inventory(
    full_stl_path: pathlib.Path,
    full_catalog_path: pathlib.Path,
    retained_stl_path: pathlib.Path,
    retained_catalog_path: pathlib.Path,
    removed_catalog_path: pathlib.Path,
    *,
    residual_tiles_path: pathlib.Path | None = None,
    perimeter_clearance_m: float = 0.0,
    domain_bounds_xy: tuple[float, float, float, float] | None = None,
    check_name: str = "regional_disjoint_inventory",
) -> CheckResult:
    """Independently verify B_full == B_explicit ⊔ B_removed, byte-exact retained STL, and zero-double-counting."""
    full_stl = read_binary_stl(full_stl_path)
    ret_stl = read_binary_stl(retained_stl_path)
    try:
        t_full = pq.read_table(full_catalog_path)
        t_ret = pq.read_table(retained_catalog_path)
        t_rem = pq.read_table(removed_catalog_path)

        full_ids = set(t_full["group_id"].to_pylist())
        ret_ids = set(t_ret["group_id"].to_pylist())
        rem_ids = set(t_rem["group_id"].to_pylist())

        overlap_ids = ret_ids & rem_ids
        missing_ids = full_ids - (ret_ids | rem_ids)
        extra_ids = (ret_ids | rem_ids) - full_ids

        # Map full group_id -> exact SHA256 of raw STL bytes in full_stl + verify full & retained STL coverage (§7.2!)
        full_hash_by_id: dict[str, str] = {}
        full_covered = np.zeros(full_stl.n_triangles, dtype=np.int32)
        n_full_oob = 0
        for gid, st, cnt in zip(
            t_full["group_id"].to_pylist(),
            t_full["triangle_start"].to_pylist(),
            t_full["triangle_count"].to_pylist(),
        ):
            s_i, c_i = int(st), int(cnt)
            if s_i < 0 or c_i <= 0 or s_i + c_i > full_stl.n_triangles:
                n_full_oob += 1
                continue
            full_covered[s_i : s_i + c_i] += 1
            rec = full_stl.records[s_i : s_i + c_i]
            full_hash_by_id[str(gid)] = hashlib.sha256(np.ascontiguousarray(rec).tobytes()).hexdigest()

        n_byte_mismatch = 0
        n_ret_oob = 0
        ret_covered = np.zeros(ret_stl.n_triangles, dtype=np.int32)
        for gid, st, cnt in zip(
            t_ret["group_id"].to_pylist(),
            t_ret["triangle_start"].to_pylist(),
            t_ret["triangle_count"].to_pylist(),
        ):
            s_i, c_i = int(st), int(cnt)
            if s_i < 0 or c_i <= 0 or s_i + c_i > ret_stl.n_triangles:
                n_ret_oob += 1
                continue
            ret_covered[s_i : s_i + c_i] += 1
            rec = ret_stl.records[s_i : s_i + c_i]
            ret_sha = hashlib.sha256(np.ascontiguousarray(rec).tobytes()).hexdigest()
            if full_hash_by_id.get(str(gid)) != ret_sha:
                n_byte_mismatch += 1

        n_ret_overlap_tris = int(np.sum(ret_covered > 1))
        n_ret_uncovered_tris = int(np.sum(ret_covered == 0))
        n_full_uncovered_tris = int(np.sum(full_covered == 0))

        n_perim_viol = 0
        if perimeter_clearance_m > 0.0 and domain_bounds_xy is not None and ret_stl.n_triangles > 0:
            x0, y0, x1, y1 = domain_bounds_xy
            v = np.asarray(ret_stl.records["vertices"], dtype=np.float64).reshape(-1, 3)
            n_perim_viol = int(
                np.sum(
                    (v[:, 0] < x0 + perimeter_clearance_m - 1e-3)
                    | (v[:, 0] > x1 - perimeter_clearance_m + 1e-3)
                    | (v[:, 1] < y0 + perimeter_clearance_m - 1e-3)
                    | (v[:, 1] > y1 - perimeter_clearance_m + 1e-3)
                )
            )
    finally:
        full_stl.close()
        ret_stl.close()

    n_zero_removed_viol = 0
    if residual_tiles_path is not None and residual_tiles_path.exists():
        tiles = pq.read_table(residual_tiles_path)
        tcols = set(tiles.column_names)
        if {"n_removed_groups", "z0_building_raw_m"}.issubset(tcols):
            n_rem_col = tiles["n_removed_groups"].to_pylist()
            z0_b_col = tiles["z0_building_raw_m"].to_pylist()
            for nr, zb in zip(n_rem_col, z0_b_col):
                if int(nr) == 0 and float(zb) > 1e-9:
                    n_zero_removed_viol += 1

    findings: list[str] = []
    if overlap_ids:
        findings.append(f"Double-counting violation: {len(overlap_ids)} group_ids appear in BOTH explicit and removed.")
    if missing_ids:
        findings.append(f"Inventory leak: {len(missing_ids)} group_ids from full catalog are missing.")
    if extra_ids:
        findings.append(f"Unexpected {len(extra_ids)} group_ids not present in full catalog.")
    if n_full_oob > 0 or n_full_uncovered_tris > 0:
        findings.append(
            f"Full STL catalog coverage defect: oob_spans={n_full_oob}, uncovered_triangles={n_full_uncovered_tris}."
        )
    if n_ret_oob > 0 or n_ret_overlap_tris > 0 or n_ret_uncovered_tris > 0:
        findings.append(
            f"Retained STL catalog coverage defect (unreferenced or duplicate triangles): "
            f"oob_spans={n_ret_oob}, overlapping_triangles={n_ret_overlap_tris}, uncovered_triangles={n_ret_uncovered_tris}."
        )
    if n_byte_mismatch > 0:
        findings.append(f"{n_byte_mismatch} retained groups are NOT byte-identical to full buildings STL.")
    if n_perim_viol > 0:
        findings.append(f"{n_perim_viol} retained STL vertices violate {perimeter_clearance_m} m perimeter clearance.")
    if n_zero_removed_viol > 0:
        findings.append(f"{n_zero_removed_viol} tiles with 0 removed buildings report non-zero building roughness.")

    passed = (
        len(overlap_ids) == 0
        and len(missing_ids) == 0
        and len(extra_ids) == 0
        and n_full_oob == 0
        and n_full_uncovered_tris == 0
        and n_ret_oob == 0
        and n_ret_overlap_tris == 0
        and n_ret_uncovered_tris == 0
        and n_byte_mismatch == 0
        and n_perim_viol == 0
        and n_zero_removed_viol == 0
    )

    return CheckResult(
        check=check_name,
        category=AssessmentCategory.MODELING_FIDELITY,
        status=VerificationStatus.PASS if passed else VerificationStatus.FAIL,
        coverage=CoverageInfo(tested=len(full_ids), total=len(full_ids), sampling=False),
        metrics={
            "full_groups": len(full_ids),
            "retained_groups": len(ret_ids),
            "removed_groups": len(rem_ids),
            "overlap_groups": len(overlap_ids),
            "missing_groups": len(missing_ids),
            "extra_groups": len(extra_ids),
            "retained_oob_spans": n_ret_oob,
            "retained_overlapping_triangles": n_ret_overlap_tris,
            "retained_uncovered_triangles": n_ret_uncovered_tris,
            "retained_byte_mismatches": n_byte_mismatch,
            "perimeter_clearance_violations": n_perim_viol,
            "zero_removed_roughness_violations": n_zero_removed_viol,
        },
        findings=tuple(findings),
    )
