"""Independent triangle-role sidecar, catalog byte-span volume, Parquet provenance, and regional inventory verifiers.

Independent checks:
- ``buildings.roles.uint8`` exact length, valid enum values, and normal-vector consistency;
- Per-group SHA256 verification against raw 50-byte STL records at ``[triangle_start : start+count]``;
- Per-group signed volume integrated directly from serialized STL triangle bytes;
- Independent planar-evidence reference volume ``sum(area * merged_interval_height)``;
- Semantic validation of ``building_members.parquet`` and ``geometry_changes.parquet``;
- Regional disjoint inventory check ``B_full == B_explicit ⊔ B_removed`` and byte-exact retained STL check.

Zero runtime imports from geo2cfd production geometry/terrain/fusion/regional modules.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import pathlib
from typing import Any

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
        intervals = item["intervals"]
        if not isinstance(intervals, list):
            raise ValueError("planar_evidence_json 'intervals' must be a JSON list.")
        raw_ivs = []
        for pair in intervals:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(f"Malformed planar interval entry: {pair!r} (expected 2-element [z0, z1]).")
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
            except (ValueError, TypeError, KeyError, IndexError, json.JSONDecodeError):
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


def verify_members_and_changes_parquets(
    members_path: pathlib.Path,
    changes_path: pathlib.Path,
    catalog_path: pathlib.Path,
    *,
    manifest: dict[str, Any] | None = None,
    quarantine_audit_path: pathlib.Path | None = None,
    check_name: str = "parquet_provenance_and_changes_integrity",
) -> CheckResult:
    """Independently parse and validate ``building_members.parquet`` and ``geometry_changes.parquet``.

    Verifies readability, required schema columns, finite numeric values, group_id linkage and
    exact member counts against ``buildings_catalog.parquet``, and consistency with manifest counts.
    """
    required_member_cols = (
        "group_id",
        "src_id",
        "source",
        "height_m",
        "min_height_m",
        "is_part",
        "height_source_tier",
        "source_lineage_json",
    )
    required_change_cols = (
        "group_id",
        "operation",
        "reason",
        "area_before_m2",
        "area_after_m2",
        "volume_before_m3",
        "volume_after_m3",
        "changes_physical_connectivity",
    )

    findings: list[str] = []
    metrics: dict[str, Any] = {}

    if not members_path.exists() or members_path.stat().st_size == 0:
        findings.append(f"building_members.parquet is missing or empty ({members_path.name}).")
        return CheckResult(
            check=check_name,
            category=AssessmentCategory.INPUT_COMPLETENESS,
            status=VerificationStatus.FAIL,
            required_for_full=True,
            coverage=CoverageInfo(tested=0, total=2, sampling=False),
            findings=tuple(findings),
        )
    if not changes_path.exists() or changes_path.stat().st_size == 0:
        findings.append(f"geometry_changes.parquet is missing or empty ({changes_path.name}).")
        return CheckResult(
            check=check_name,
            category=AssessmentCategory.INPUT_COMPLETENESS,
            status=VerificationStatus.FAIL,
            required_for_full=True,
            coverage=CoverageInfo(tested=0, total=2, sampling=False),
            findings=tuple(findings),
        )

    try:
        m_tbl = pq.read_table(members_path)
    except Exception as exc:
        findings.append(f"Failed to parse building_members.parquet: {exc}")
        return CheckResult(
            check=check_name,
            category=AssessmentCategory.INPUT_COMPLETENESS,
            status=VerificationStatus.FAIL,
            required_for_full=True,
            coverage=CoverageInfo(tested=0, total=2, sampling=False),
            findings=tuple(findings),
        )

    try:
        c_tbl = pq.read_table(changes_path)
    except Exception as exc:
        findings.append(f"Failed to parse geometry_changes.parquet: {exc}")
        return CheckResult(
            check=check_name,
            category=AssessmentCategory.INPUT_COMPLETENESS,
            status=VerificationStatus.FAIL,
            required_for_full=True,
            coverage=CoverageInfo(tested=1, total=2, sampling=False),
            findings=tuple(findings),
        )

    m_cols = set(m_tbl.column_names)
    c_cols = set(c_tbl.column_names)
    miss_m = [c for c in required_member_cols if c not in m_cols]
    miss_c = [c for c in required_change_cols if c not in c_cols]
    if miss_m:
        findings.append(f"building_members.parquet missing required columns: {miss_m}")
    if miss_c:
        findings.append(f"geometry_changes.parquet missing required columns: {miss_c}")

    n_members = len(m_tbl)
    n_changes = len(c_tbl)
    metrics["member_rows"] = n_members
    metrics["change_rows"] = n_changes

    n_bad_member_vals = 0
    if not miss_m:
        hs = m_tbl["height_m"].to_pylist()
        mhs = m_tbl["min_height_m"].to_pylist()
        srcs = m_tbl["src_id"].to_pylist()
        for h, mh, sid in zip(hs, mhs, srcs):
            try:
                hf = float(h)
                mhf = float(mh)
            except (TypeError, ValueError):
                n_bad_member_vals += 1
                continue
            if (not math.isfinite(hf)) or hf <= 0.0 or (not math.isfinite(mhf)) or mhf < 0.0 or not sid:
                n_bad_member_vals += 1
        if n_bad_member_vals > 0:
            findings.append(
                f"building_members.parquet has {n_bad_member_vals} rows with non-finite/non-positive heights or empty src_id."
            )

    n_bad_change_vals = 0
    if not miss_c:
        for col in ("area_before_m2", "area_after_m2", "volume_before_m3", "volume_after_m3"):
            for v in c_tbl[col].to_pylist():
                try:
                    vf = float(v)
                    if not math.isfinite(vf) or vf < 0.0:
                        n_bad_change_vals += 1
                except (TypeError, ValueError):
                    n_bad_change_vals += 1
        if n_bad_change_vals > 0:
            findings.append(
                f"geometry_changes.parquet has {n_bad_change_vals} non-finite or negative area/volume entries."
            )

    # Cross-check group_id foreign keys and member_count against buildings_catalog.parquet (and quarantine audit)
    n_orphan_members = 0
    n_orphan_changes = 0
    n_count_mismatches = 0
    valid_change_gids: set[str] = set()
    if quarantine_audit_path is not None and quarantine_audit_path.exists():
        try:
            qa_data = json.loads(quarantine_audit_path.read_text(encoding="utf-8"))
            if isinstance(qa_data, dict):
                for qg in qa_data.get("quarantined_groups") or []:
                    if isinstance(qg, dict) and qg.get("group_id"):
                        valid_change_gids.add(str(qg["group_id"]))
        except Exception:
            pass
    if catalog_path.exists() and not miss_m:
        try:
            cat_tbl = pq.read_table(catalog_path, columns=["group_id", "member_count"])
            cat_counts = {
                str(g): int(mc)
                for g, mc in zip(cat_tbl["group_id"].to_pylist(), cat_tbl["member_count"].to_pylist())
            }
            valid_change_gids |= set(cat_counts.keys())
            mem_counts = Counter(str(g) for g in m_tbl["group_id"].to_pylist())
            for gid in mem_counts:
                if gid not in cat_counts:
                    n_orphan_members += 1
            for gid, exp_mc in cat_counts.items():
                if mem_counts.get(gid, 0) != exp_mc:
                    n_count_mismatches += 1
            if not miss_c:
                for cgid in c_tbl["group_id"].to_pylist():
                    if str(cgid) not in valid_change_gids:
                        n_orphan_changes += 1
            if len(cat_counts) > 0 and n_members == 0:
                findings.append("building_members.parquet has 0 rows while buildings_catalog.parquet is non-empty.")
            if n_orphan_members > 0:
                findings.append(
                    f"building_members.parquet references {n_orphan_members} group_id(s) absent from buildings_catalog.parquet."
                )
            if n_orphan_changes > 0:
                findings.append(
                    f"geometry_changes.parquet references {n_orphan_changes} group_id(s) absent from catalog and quarantine audit."
                )
            if n_count_mismatches > 0:
                findings.append(
                    f"{n_count_mismatches} catalog group(s) have member_count disagreeing with building_members.parquet."
                )
        except Exception as exc:
            findings.append(f"Failed cross-checking Parquet tables against catalog: {exc}")

    # Cross-check against manifest counts when declared
    b_meta = (manifest or {}).get("buildings") or {}
    if isinstance(b_meta, dict):
        if "geometry_changes_count" in b_meta and (
            isinstance(b_meta["geometry_changes_count"], bool)
            or not isinstance(b_meta["geometry_changes_count"], int)
            or b_meta["geometry_changes_count"] != n_changes
        ):
            findings.append(
                f"geometry_changes.parquet row count ({n_changes}) disagrees with manifest geometry_changes_count "
                f"({b_meta['geometry_changes_count']})."
            )
        if "members" in b_meta and (
            isinstance(b_meta["members"], bool)
            or not isinstance(b_meta["members"], int)
            or b_meta["members"] != n_members
        ):
            findings.append(
                f"building_members.parquet row count ({n_members}) disagrees with manifest buildings.members ({b_meta['members']})."
            )

    metrics["bad_member_values"] = n_bad_member_vals
    metrics["bad_change_values"] = n_bad_change_vals
    metrics["orphan_member_groups"] = n_orphan_members
    metrics["orphan_change_groups"] = n_orphan_changes
    metrics["member_count_mismatches"] = n_count_mismatches

    return CheckResult(
        check=check_name,
        category=AssessmentCategory.INPUT_COMPLETENESS,
        status=VerificationStatus.PASS if not findings else VerificationStatus.FAIL,
        required_for_full=True,
        coverage=CoverageInfo(tested=2, total=2, sampling=False),
        metrics=metrics,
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
    for label, p in (
        ("full buildings STL", full_stl_path),
        ("full catalog", full_catalog_path),
        ("retained buildings STL", retained_stl_path),
        ("retained catalog", retained_catalog_path),
        ("removed catalog", removed_catalog_path),
    ):
        if not p.exists() or p.stat().st_size == 0:
            return CheckResult(
                check=check_name,
                category=AssessmentCategory.MODELING_FIDELITY,
                status=VerificationStatus.FAIL,
                required_for_full=True,
                coverage=CoverageInfo(tested=0, total=1, sampling=False),
                findings=(f"Regional inventory artifact missing or empty ({label}): {p.name}",),
            )
    try:
        full_stl = read_binary_stl(full_stl_path)
    except Exception as exc:
        return CheckResult(
            check=check_name,
            category=AssessmentCategory.MODELING_FIDELITY,
            status=VerificationStatus.FAIL,
            required_for_full=True,
            coverage=CoverageInfo(tested=0, total=1, sampling=False),
            findings=(f"Failed reading full buildings STL: {exc}",),
        )
    try:
        ret_stl = read_binary_stl(retained_stl_path)
    except Exception as exc:
        full_stl.close()
        return CheckResult(
            check=check_name,
            category=AssessmentCategory.MODELING_FIDELITY,
            status=VerificationStatus.FAIL,
            required_for_full=True,
            coverage=CoverageInfo(tested=0, total=1, sampling=False),
            findings=(f"Failed reading retained buildings STL: {exc}",),
        )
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
    tile_schema_findings: list[str] = []
    # Single declarative schema driving required-column presence AND per-column type/range validation.
    # (col_name, kind: "id"|"int"|"float", min_val, max_val, strictly_gt_min)
    residual_tile_specs: tuple[tuple[str, str, float | None, float | None, bool], ...] = (
        ("tile_id", "id", None, None, False),
        ("tx_idx", "int", 0.0, None, False),
        ("ty_idx", "int", 0.0, None, False),
        ("tile_area_m2", "float", 0.0, None, True),
        ("water_frac", "float", -1e-6, 1.0 + 1e-6, False),
        ("n_kept_groups", "int", 0.0, None, False),
        ("n_removed_groups", "int", 0.0, None, False),
        ("area_removed_m2", "float", 0.0, None, False),
        ("volume_removed_m3", "float", 0.0, None, False),
        ("z0_building_raw_m", "float", 0.0, None, False),
        ("z0_macdonald_raw_m", "float", 0.0, None, False),
        ("z0_policy_capped_m", "float", 0.0, None, False),
        ("d_residual_diag_m", "float", 0.0, None, False),
    )

    if residual_tiles_path is not None:
        if not residual_tiles_path.exists() or residual_tiles_path.stat().st_size == 0:
            tile_schema_findings.append(f"Residual roughness tiles Parquet is missing or empty: {residual_tiles_path.name}")
        else:
            req_tile_cols = tuple(spec[0] for spec in residual_tile_specs)
            try:
                tiles = pq.read_table(residual_tiles_path)
                tcols = set(tiles.column_names)
                miss_tc = [c for c in req_tile_cols if c not in tcols]
                if miss_tc:
                    tile_schema_findings.append(f"z0_residual_tiles.parquet missing required columns: {miss_tc}")
                elif len(tiles) == 0:
                    tile_schema_findings.append("z0_residual_tiles.parquet contains 0 tile rows.")
                else:
                    col_data: dict[str, list[Any]] = {c: tiles[c].to_pylist() for c in req_tile_cols}
                    n_rows_t = len(tiles)
                    n_bad_tile_vals = 0
                    bad_col_counts: dict[str, int] = {}
                    seen_tile_ids: set[Any] = set()
                    n_dup_tile_ids = 0
                    n_cap_exceeds_raw = 0
                    n_removed_zero_geom = 0
                    sum_tile_area_rem = 0.0
                    sum_tile_vol_rem = 0.0

                    for r_idx in range(n_rows_t):
                        row_ok = True
                        parsed_row: dict[str, Any] = {}
                        for cname, kind, vmin, vmax, strict_gt in residual_tile_specs:
                            raw_v = col_data[cname][r_idx]
                            col_ok = True
                            if kind == "id":
                                if isinstance(raw_v, bool):
                                    col_ok = False
                                elif isinstance(raw_v, (int, np.integer)):
                                    val_p: Any = int(raw_v)
                                elif isinstance(raw_v, str) and raw_v.strip() != "":
                                    val_p = raw_v
                                else:
                                    col_ok = False
                                if col_ok:
                                    if val_p in seen_tile_ids:
                                        n_dup_tile_ids += 1
                                    seen_tile_ids.add(val_p)
                                    parsed_row[cname] = val_p
                            elif kind == "int":
                                if isinstance(raw_v, bool) or not isinstance(raw_v, (int, np.integer)):
                                    col_ok = False
                                else:
                                    iv = int(raw_v)
                                    if vmin is not None and (iv <= vmin if strict_gt else iv < vmin):
                                        col_ok = False
                                    if vmax is not None and iv > vmax:
                                        col_ok = False
                                    parsed_row[cname] = iv
                            else:  # float
                                if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float, np.number)):
                                    col_ok = False
                                else:
                                    fv = float(raw_v)
                                    if not math.isfinite(fv):
                                        col_ok = False
                                    elif vmin is not None and (fv <= vmin if strict_gt else fv < vmin):
                                        col_ok = False
                                    elif vmax is not None and fv > vmax:
                                        col_ok = False
                                    parsed_row[cname] = fv
                            if not col_ok:
                                row_ok = False
                                bad_col_counts[cname] = bad_col_counts.get(cname, 0) + 1
                        if not row_ok:
                            n_bad_tile_vals += 1
                            continue

                        nri = parsed_row["n_removed_groups"]
                        zbf = parsed_row["z0_building_raw_m"]
                        zmf = parsed_row["z0_macdonald_raw_m"]
                        zcf = parsed_row["z0_policy_capped_m"]
                        drf = parsed_row["d_residual_diag_m"]
                        arf = parsed_row["area_removed_m2"]
                        vrf = parsed_row["volume_removed_m3"]

                        if nri == 0:
                            if zbf > 1e-9:
                                n_zero_removed_viol += 1
                            if arf > 1e-6 or vrf > 1e-6 or drf > 1e-9:
                                n_bad_tile_vals += 1
                                bad_col_counts["zero_removed_consistency"] = (
                                    bad_col_counts.get("zero_removed_consistency", 0) + 1
                                )
                        else:
                            if arf <= 0.0 or vrf <= 0.0:
                                n_removed_zero_geom += 1
                        if zcf > zmf + 1e-5:
                            n_cap_exceeds_raw += 1

                        sum_tile_area_rem += arf
                        sum_tile_vol_rem += vrf

                    if n_bad_tile_vals > 0:
                        tile_schema_findings.append(
                            f"z0_residual_tiles.parquet contains {n_bad_tile_vals} row(s) with invalid/non-finite/"
                            f"out-of-range values (by column: {bad_col_counts})."
                        )
                    if n_dup_tile_ids > 0:
                        tile_schema_findings.append(
                            f"z0_residual_tiles.parquet contains {n_dup_tile_ids} duplicate tile_id value(s)."
                        )
                    if n_cap_exceeds_raw > 0:
                        tile_schema_findings.append(
                            f"z0_residual_tiles.parquet has {n_cap_exceeds_raw} row(s) where z0_policy_capped_m > z0_macdonald_raw_m."
                        )
                    if n_removed_zero_geom > 0:
                        tile_schema_findings.append(
                            f"z0_residual_tiles.parquet has {n_removed_zero_geom} row(s) with n_removed_groups > 0 "
                            f"but non-positive area_removed_m2 or volume_removed_m3."
                        )

                    rem_cols = set(t_rem.column_names)
                    if "footprint_wkb" in rem_cols and len(t_rem) > 0:
                        from shapely import from_wkb

                        rem_wkbs = t_rem["footprint_wkb"].to_pylist()
                        rem_areas = [float(from_wkb(w).area) if w else 0.0 for w in rem_wkbs]
                        exp_rem_area = float(sum(rem_areas))
                        area_tol = max(2.0, 2e-3 * max(exp_rem_area, 1.0), 0.01 * n_rows_t)
                        if abs(sum_tile_area_rem - exp_rem_area) > area_tol:
                            tile_schema_findings.append(
                                f"Residual tile removed area sum ({sum_tile_area_rem:.2f} m^2) disagrees with "
                                f"buildings_removed_catalog.parquet ({exp_rem_area:.2f} m^2)."
                            )

                        # Independent effective above-ground removed volume conservation check
                        vol_col_name = (
                            "signed_volume_m3"
                            if "signed_volume_m3" in rem_cols
                            else ("expected_volume_m3" if "expected_volume_m3" in rem_cols else None)
                        )
                        if (
                            vol_col_name is not None
                            and "ground_reference_m" in rem_cols
                            and "z_bot_m" in rem_cols
                            and "z_top_m" in rem_cols
                        ):
                            vols_r = t_rem[vol_col_name].to_pylist()
                            grefs_r = t_rem["ground_reference_m"].to_pylist()
                            zbots_r = t_rem["z_bot_m"].to_pylist()
                            ztops_r = t_rem["z_top_m"].to_pylist()
                            exp_rem_vol = 0.0
                            for am_i, v_i, gref_i, zb_i, zt_i in zip(rem_areas, vols_r, grefs_r, zbots_r, ztops_r):
                                if am_i <= 0.0:
                                    continue
                                hm_i = max(float(zt_i) - float(gref_i), 1.0)
                                buried_i = max(0.0, float(gref_i) - float(zb_i))
                                h_eff_i = float(np.clip((float(v_i) / max(am_i, 1.0)) - buried_i, 1.0, hm_i))
                                exp_rem_vol += am_i * h_eff_i
                            vol_tol = max(5.0, 2e-3 * max(exp_rem_vol, 1.0), 0.1 * n_rows_t)
                            if abs(sum_tile_vol_rem - exp_rem_vol) > vol_tol:
                                tile_schema_findings.append(
                                    f"Residual tile removed volume sum ({sum_tile_vol_rem:.2f} m^3) disagrees with "
                                    f"buildings_removed_catalog.parquet ({exp_rem_vol:.2f} m^3)."
                                )
            except Exception as exc:
                tile_schema_findings.append(f"Failed parsing z0_residual_tiles.parquet: {exc}")

    findings: list[str] = list(tile_schema_findings)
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
        len(tile_schema_findings) == 0
        and len(overlap_ids) == 0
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
