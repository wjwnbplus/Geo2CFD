"""Independent triangle-role sidecar, catalog byte-span volume, footprint, Parquet provenance, and regional inventory verifiers.

Independent checks:
- ``buildings.roles.uint8`` exact length, valid enum values, and normal-vector consistency;
- Per-group SHA256 verification against raw 50-byte STL records at ``[triangle_start : start+count]``;
- Per-group signed volume integrated directly from serialized STL triangle bytes;
- Independent planar-evidence reference volume ``sum(area * merged_interval_height)`` + strict interval validation;
- Full per-group catalog metadata cross-checks (signed_volume_m3, z_bot_m, z_top_m, has_elevated_soffit,
  tall_height_supported, n_bad_quality_tris, max_ar, min_angle_deg, geometry_policy, embedding_target_m);
- Fast quantized directed-edge cancellation + exact Shapely fallback ``footprint_wkb`` verification;
- Semantic validation of ``building_members.parquet`` and ``geometry_changes.parquet`` (including WKB areas);
- Regional disjoint inventory ``B_full == B_explicit ⊔ B_removed``, byte-exact retained STL & roles,
  hard triangle budget, and independent Macdonald (1998) roughness recomputation across all tile columns.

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
import shapely
from shapely import from_wkb
from shapely.geometry import MultiPolygon, Polygon

from geo2cfd.constants import (
    DEFAULT_AR_LIMIT,
    DEFAULT_MIN_ANGLE_DEG,
    ROLE_FACADE,
    ROLE_FOUNDATION_BOTTOM,
    ROLE_ROOF,
    ROLE_SOFFIT,
    VALID_ROLE_VALUES,
    XY_SCALE_DEFAULT,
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


def _compute_group_quality_metrics(
    records: np.ndarray,
    *,
    ar_limit: float = DEFAULT_AR_LIMIT,
    min_angle_deg: float = DEFAULT_MIN_ANGLE_DEG,
) -> tuple[int, float, float]:
    """Independently compute (n_bad_quality_tris, max_ar, min_angle_deg) from raw STL triangles."""
    if len(records) == 0:
        return 0, 0.0, 60.0
    verts = np.asarray(records["vertices"], dtype=np.float64)
    v0, v1, v2 = verts[:, 0, :], verts[:, 1, :], verts[:, 2, :]
    e0 = v1 - v0
    e1 = v2 - v1
    e2 = v0 - v2
    l0 = np.linalg.norm(e0, axis=1)
    l1 = np.linalg.norm(e1, axis=1)
    l2 = np.linalg.norm(e2, axis=1)
    lmax = np.maximum(np.maximum(l0, l1), l2)
    area2 = np.linalg.norm(np.cross(e0, v2 - v0), axis=1)
    alt = area2 / np.maximum(lmax, 1e-30)
    ar = np.where(area2 > 1e-30, lmax / np.maximum(alt, 1e-30), np.inf)

    def _ang(u: np.ndarray, w: np.ndarray, lu: np.ndarray, lw: np.ndarray) -> np.ndarray:
        denom = np.maximum(lu * lw, 1e-30)
        cos_a = np.clip(np.einsum("ij,ij->i", u, w) / denom, -1.0, 1.0)
        return np.degrees(np.arccos(cos_a))

    a0 = _ang(e0, v2 - v0, l0, l2)
    a1 = _ang(e1, -e0, l1, l0)
    a2 = _ang(e2, -e1, l2, l1)
    min_ang = np.minimum(np.minimum(a0, a1), a2)

    bad = (~np.isfinite(ar)) | (ar > ar_limit) | (min_ang < min_angle_deg)
    max_ar_v = float(np.max(ar)) if np.all(np.isfinite(ar)) else float("inf")
    min_ang_v = float(np.min(min_ang))
    return int(np.sum(bad)), max_ar_v, min_ang_v


def _planar_integrals(planar_json: str) -> tuple[float, float, float, float, float]:
    """Compute volume, area, extreme Z coordinates and first vertical moment.

    Strictly rejects empty interval lists, inverted/zero-span intervals (t <= b), and
    overlapping/duplicate intervals within any atomic face.
    """
    data = json.loads(planar_json)
    if not isinstance(data, list) or len(data) == 0:
        raise ValueError("planar_evidence_json must be a non-empty JSON list.")
    total_vol = 0.0
    total_area = 0.0
    zmin, zmax, moment = math.inf, -math.inf, 0.0
    for item in data:
        if not isinstance(item, dict) or "area_m2" not in item or "intervals" not in item:
            raise ValueError("planar_evidence_json entry missing 'area_m2' or 'intervals'.")
        area = float(item["area_m2"])
        if not math.isfinite(area) or area <= 0.0:
            raise ValueError(f"Invalid planar area_m2={area!r}")
        intervals = item["intervals"]
        if not isinstance(intervals, list) or len(intervals) == 0:
            raise ValueError("planar_evidence_json 'intervals' must be a non-empty JSON list.")
        raw_ivs: list[tuple[float, float]] = []
        for pair in intervals:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(f"Malformed planar interval entry: {pair!r} (expected 2-element [z0, z1]).")
            b, t = float(pair[0]), float(pair[1])
            if not (math.isfinite(b) and math.isfinite(t)):
                raise ValueError(f"Non-finite planar interval ({b}, {t})")
            if t <= b + 1e-6:
                raise ValueError(f"Inverted or zero-thickness planar interval ({b}, {t})")
            raw_ivs.append((b, t))
            zmin = min(zmin, b)
            zmax = max(zmax, t)
            moment += 0.5 * area * (t - b) * (t + b)
        raw_ivs.sort()
        for k in range(len(raw_ivs) - 1):
            if raw_ivs[k + 1][0] < raw_ivs[k][1] - 1e-5:
                raise ValueError(
                    f"Overlapping or duplicate planar intervals within single face: {raw_ivs[k]} vs {raw_ivs[k + 1]}"
                )
        h_sum = sum(t - b for b, t in raw_ivs)
        total_area += area
        total_vol += area * h_sum
    if not math.isfinite(total_vol) or total_vol <= 0.0:
        raise ValueError(f"Non-positive or non-finite planar reference volume: {total_vol}")
    if not math.isfinite(moment):
        raise ValueError("Non-finite planar first moment.")
    return total_vol, total_area, zmin, zmax, moment


def _stl_first_moment_z(records: np.ndarray) -> float:
    """Integrate signed tetrahedral moments using a local XY origin for stability."""
    v = records["vertices"].astype(np.float64)
    v[:, :, :2] -= v[0, 0, :2].copy()
    det = np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2]))
    return float(np.sum(det * v[:, :, 2].sum(axis=1)) / 24.0)


def _iter_polygon_rings_ccw_cw(geom: Any) -> list[tuple[np.ndarray, bool]]:
    """Extract (ring_coords_closed_2d, is_exterior) from Polygon/MultiPolygon."""
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        out = [(np.asarray(geom.exterior.coords, dtype=np.float64)[:, :2], True)]
        for ir in geom.interiors:
            out.append((np.asarray(ir.coords, dtype=np.float64)[:, :2], False))
        return out
    if geom.geom_type in ("MultiPolygon", "GeometryCollection"):
        out = []
        for sub in geom.geoms:
            out.extend(_iter_polygon_rings_ccw_cw(sub))
        return out
    return []


def _ring_signed_area(coords_open: np.ndarray) -> float:
    x = coords_open[:, 0]
    y = coords_open[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _fast_directed_edge_footprint_match(
    roof_xy: np.ndarray,
    fp_geom: Any,
    fp_area: float,
    *,
    grid_scale: int = XY_SCALE_DEFAULT,
) -> bool | None:
    """Fast O(N_tri) quantized directed-edge cancellation test between roof triangles and footprint_wkb.

    Returns:
      - ``True`` if the roof triangle union is provably identical to ``fp_geom`` on the 1/64 m grid;
      - ``None`` when non-grid coordinates, multi-layer overhang roofs, or collinear vertex splits
        require falling back to exact Shapely symmetric difference.
    """
    if len(roof_xy) == 0:
        return None
    # Area quick-filter: multi-layer roofs (elevated overhangs over podiums) have roof_area > fp_area
    v0 = roof_xy[:, 0, :]
    v1 = roof_xy[:, 1, :]
    v2 = roof_xy[:, 2, :]
    tri_sa = 0.5 * ((v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1]) - (v1[:, 1] - v0[:, 1]) * (v2[:, 0] - v0[:, 0]))
    if np.any(tri_sa <= 0.0):
        return None
    roof_area = float(np.sum(tri_sa))
    if abs(roof_area - fp_area) > max(1e-3, 1e-5 * max(fp_area, 1.0)):
        return None

    scaled = roof_xy * float(grid_scale)
    q_tri = np.rint(scaled).astype(np.int64)
    if float(np.max(np.abs(scaled - q_tri))) > 1e-3:
        return None

    # Directed edges of all CCW roof triangles; internal shared edges cancel via opposite direction
    e01 = np.stack([q_tri[:, 0, :], q_tri[:, 1, :]], axis=1)
    e12 = np.stack([q_tri[:, 1, :], q_tri[:, 2, :]], axis=1)
    e20 = np.stack([q_tri[:, 2, :], q_tri[:, 0, :]], axis=1)
    tri_edges = np.concatenate([e01, e12, e20], axis=0)

    # Directed edges of footprint_wkb (exterior CCW, holes CW)
    fp_edge_chunks: list[np.ndarray] = []
    rings = _iter_polygon_rings_ccw_cw(fp_geom)
    if not rings:
        return None
    for r_coords, is_ext in rings:
        if len(r_coords) < 4:
            continue
        open_c = r_coords[:-1]
        sa = _ring_signed_area(open_c)
        if is_ext and sa < 0.0:
            open_c = open_c[::-1]
        elif (not is_ext) and sa > 0.0:
            open_c = open_c[::-1]
        sc_r = open_c * float(grid_scale)
        qr = np.rint(sc_r).astype(np.int64)
        if float(np.max(np.abs(sc_r - qr))) > 1e-3:
            return None
        # Drop consecutive duplicate quantized vertices
        keep = np.ones(len(qr), dtype=bool)
        if len(qr) > 1:
            keep[1:] = np.any(qr[1:] != qr[:-1], axis=1)
        qr = qr[keep]
        if len(qr) >= 2 and np.array_equal(qr[0], qr[-1]):
            qr = qr[:-1]
        if len(qr) < 3:
            return None
        # Add footprint edges with REVERSED orientation so exact match cancels to empty multiset!
        nxt = np.roll(qr, -1, axis=0)
        fp_edge_chunks.append(np.stack([nxt, qr], axis=1))

    if not fp_edge_chunks:
        return None
    all_edges = np.concatenate([tri_edges] + fp_edge_chunks, axis=0)
    # Canonicalize undirected key + sign (+1 for u<v, -1 for u>v) and verify every undirected edge sums to 0
    u = all_edges[:, 0, :]
    v = all_edges[:, 1, :]
    u_lt_v = (u[:, 0] < v[:, 0]) | ((u[:, 0] == v[:, 0]) & (u[:, 1] < v[:, 1]))
    p_lo = np.where(u_lt_v[:, None], u, v)
    p_hi = np.where(u_lt_v[:, None], v, u)
    sgn = np.where(u_lt_v, 1, -1).astype(np.int32)

    keys = np.ascontiguousarray(np.concatenate([p_lo, p_hi], axis=1))
    key_view = keys.view(np.dtype((np.void, keys.dtype.itemsize * 4))).ravel()
    order = np.argsort(key_view)
    k_sorted = key_view[order]
    s_sorted = sgn[order]
    change = np.empty(len(k_sorted), dtype=bool)
    change[0] = True
    change[1:] = k_sorted[1:] != k_sorted[:-1]
    starts = np.nonzero(change)[0]
    net = np.add.reduceat(s_sorted, starts)
    if np.all(net == 0):
        return True
    return None


def _verify_group_footprint_exact(
    rec_slice: np.ndarray,
    role_slice: np.ndarray | None,
    fp_geom: Any,
    fp_area: float,
) -> tuple[bool, bool, float]:
    """Verify STL roof XY union matches catalog ``footprint_wkb``.

    Returns ``(ok, used_fast_path, sym_diff_area_m2)``.
    """
    verts = np.asarray(rec_slice["vertices"], dtype=np.float64)
    if role_slice is not None:
        roof_mask = role_slice == ROLE_ROOF
    else:
        cross = np.cross(verts[:, 1, :] - verts[:, 0, :], verts[:, 2, :] - verts[:, 0, :])
        area2 = np.linalg.norm(cross, axis=1)
        roof_mask = (area2 > 0.0) & ((cross[:, 2] / np.where(area2 > 0.0, area2, 1.0)) > 0.95)

    roof_xy = verts[roof_mask, :, :2]
    if len(roof_xy) == 0:
        return False, False, fp_area

    fast_res = _fast_directed_edge_footprint_match(roof_xy, fp_geom, fp_area)
    if fast_res is True:
        return True, True, 0.0

    # Exact fallback via vectorized Shapely polygon union + symmetric difference
    ring_xy = np.concatenate([roof_xy, roof_xy[:, 0:1, :]], axis=1)
    tri_polys = shapely.polygons(ring_xy)
    roof_union = shapely.union_all(tri_polys)
    if not roof_union.is_valid:
        roof_union = shapely.make_valid(roof_union)
    fp_valid = fp_geom if fp_geom.is_valid else shapely.make_valid(fp_geom)
    sym_area = float(roof_union.symmetric_difference(fp_valid).area)
    tol = max(0.05, 1e-3 * max(fp_area, 1.0))
    return (sym_area <= tol), False, sym_area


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
    members_path: pathlib.Path | None = None,
    requested_embed_m: float | None = None,
    require_planar_evidence: bool = True,
    check_footprints: bool = True,
    ar_limit: float = DEFAULT_AR_LIMIT,
    min_angle_deg: float = DEFAULT_MIN_ANGLE_DEG,
    check_name: str = "buildings_catalog_byte_spans_and_volumes",
    abs_vol_tol_m3: float = 0.05,
    rel_vol_tol: float = 1e-4,
) -> CheckResult:
    """Independently verify catalog schema, spans, hashes, volumes, metadata consistency, and footprint_wkb."""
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

    # Optional member height_supported index for cross-checking tall_height_supported
    member_support_by_gid: dict[str, list[bool]] = {}
    if members_path is not None and members_path.exists() and members_path.stat().st_size > 0:
        try:
            mt = pq.read_table(members_path)
            mcols = set(mt.column_names)
            if {"group_id", "height_supported", "height_plausibility_flagged"}.issubset(mcols):
                for mgid, msup, mflag in zip(
                    mt["group_id"].to_pylist(),
                    mt["height_supported"].to_pylist(),
                    mt["height_plausibility_flagged"].to_pylist(),
                ):
                    member_support_by_gid.setdefault(str(mgid), []).append(bool(msup) and (not bool(mflag)))
        except Exception:
            pass

    n_rows = len(table)
    n_tris = stl.n_triangles
    group_ids = table["group_id"].to_pylist()
    tri_starts = table["triangle_start"].to_pylist()
    tri_counts = table["triangle_count"].to_pylist()
    tri_hashes = table["triangle_sha256"].to_pylist()
    role_starts = table["role_start"].to_pylist()
    role_counts = table["role_count"].to_pylist()
    expected_vols = table["expected_volume_m3"].to_pylist()
    ground_refs = table["ground_reference_m"].to_pylist()
    embed_targets = table["embedding_target_m"].to_pylist()
    geom_policies = table["geometry_policy"].to_pylist()

    signed_vols = table["signed_volume_m3"].to_pylist() if "signed_volume_m3" in cols else None
    z_bots = table["z_bot_m"].to_pylist() if "z_bot_m" in cols else None
    z_tops = table["z_top_m"].to_pylist() if "z_top_m" in cols else None
    has_soffits = table["has_elevated_soffit"].to_pylist() if "has_elevated_soffit" in cols else None
    tall_sups = table["tall_height_supported"].to_pylist() if "tall_height_supported" in cols else None
    bad_q_col = table["n_bad_quality_tris"].to_pylist() if "n_bad_quality_tris" in cols else None
    max_ar_col = table["max_ar"].to_pylist() if "max_ar" in cols else None
    min_ang_col = table["min_angle_deg"].to_pylist() if "min_angle_deg" in cols else None
    fp_wkbs = table["footprint_wkb"].to_pylist() if "footprint_wkb" in cols else None
    planar_col = table["planar_evidence_json"].to_pylist() if "planar_evidence_json" in cols else [None] * n_rows

    n_dup_group_ids = n_rows - len(set(group_ids))
    n_oob_spans = 0
    n_overlap_tris = 0
    n_role_span_mismatch = 0
    n_sha_mismatch = 0
    n_vol_mismatch = 0
    n_signed_vol_mismatch = 0
    n_nonfinite_vol = 0
    n_z_extrema_mismatch = 0
    n_soffit_flag_mismatch = 0
    n_quality_meta_mismatch = 0
    n_policy_embed_invalid = 0
    n_tall_sup_mismatch = 0
    n_planar_mismatch = 0
    n_planar_z_mismatch = 0
    n_moment_mismatch = 0
    n_planar_area_mismatch = 0
    n_planar_parse_err = 0
    n_planar_missing = 0
    n_footprint_invalid = 0
    n_footprint_mismatch = 0
    fp_fast_groups = 0
    fp_exact_groups = 0
    max_fp_sym_diff = 0.0
    max_rel_err = 0.0
    sum_group_vol = 0.0

    covered = np.zeros(n_tris, dtype=np.int32)

    for i in range(n_rows):
        gid = str(group_ids[i])
        st = int(tri_starts[i])
        cnt = int(tri_counts[i])
        ed = st + cnt
        r_st = int(role_starts[i])
        r_cnt = int(role_counts[i])

        if r_st != st or r_cnt != cnt:
            n_role_span_mismatch += 1
        if roles is not None and (r_st < 0 or r_st + r_cnt > len(roles)):
            n_role_span_mismatch += 1

        # Required metadata sanity
        gp_str = geom_policies[i]
        try:
            gref_v = float(ground_refs[i])
            emb_v = float(embed_targets[i])
            if (
                not isinstance(gp_str, str)
                or not gp_str.strip()
                or (not math.isfinite(gref_v))
                or (not math.isfinite(emb_v))
                or emb_v < 0.0
                or (requested_embed_m is not None and abs(emb_v - requested_embed_m) > 1e-3)
            ):
                n_policy_embed_invalid += 1
        except (TypeError, ValueError):
            n_policy_embed_invalid += 1

        if st < 0 or cnt <= 0 or ed > n_tris:
            n_oob_spans += 1
            continue

        covered[st:ed] += 1
        rec_slice = stl.records[st:ed]
        role_slice = roles[r_st : r_st + r_cnt] if (roles is not None and r_st >= 0 and r_st + r_cnt <= len(roles)) else None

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

        # Cross-check signed_volume_m3 against STL-integrated volume
        if signed_vols is not None:
            try:
                sv = float(signed_vols[i])
                sv_tol = max(abs_vol_tol_m3, rel_vol_tol * max(abs(byte_vol), 1.0))
                if (not math.isfinite(sv)) or sv <= 0.0 or abs(sv - byte_vol) > sv_tol:
                    n_signed_vol_mismatch += 1
            except (TypeError, ValueError):
                n_signed_vol_mismatch += 1

        # Cross-check z_bot_m / z_top_m against actual STL vertex Z extrema
        if z_bots is not None or z_tops is not None:
            z_vals = np.asarray(rec_slice["vertices"][:, :, 2], dtype=np.float64)
            act_zmin = float(z_vals.min())
            act_zmax = float(z_vals.max())
            try:
                zb_decl = float(z_bots[i]) if z_bots is not None else act_zmin
                zt_decl = float(z_tops[i]) if z_tops is not None else act_zmax
                if (
                    (not math.isfinite(zb_decl))
                    or (not math.isfinite(zt_decl))
                    or zt_decl <= zb_decl
                    or abs(zb_decl - act_zmin) > 1e-3
                    or abs(zt_decl - act_zmax) > 1e-3
                ):
                    n_z_extrema_mismatch += 1
            except (TypeError, ValueError):
                n_z_extrema_mismatch += 1

        # Cross-check has_elevated_soffit against ROLE_SOFFIT presence
        if has_soffits is not None:
            hs_val = has_soffits[i]
            if not isinstance(hs_val, bool):
                n_soffit_flag_mismatch += 1
            elif role_slice is not None:
                act_has_sof = bool(np.any(role_slice == ROLE_SOFFIT))
                if hs_val != act_has_sof:
                    n_soffit_flag_mismatch += 1

        # Cross-check tall_height_supported against member support when available
        if tall_sups is not None:
            ts_val = tall_sups[i]
            if not isinstance(ts_val, bool):
                n_tall_sup_mismatch += 1
            elif gid in member_support_by_gid and member_support_by_gid[gid]:
                sups = member_support_by_gid[gid]
                if ts_val and not any(sups):
                    n_tall_sup_mismatch += 1
                elif (not ts_val) and all(sups):
                    n_tall_sup_mismatch += 1

        # Cross-check per-group triangle quality metrics against actual STL triangles
        if bad_q_col is not None or max_ar_col is not None or min_ang_col is not None:
            act_bad, act_max_ar, act_min_ang = _compute_group_quality_metrics(
                rec_slice, ar_limit=ar_limit, min_angle_deg=min_angle_deg
            )
            q_ok = True
            if bad_q_col is not None:
                bv = bad_q_col[i]
                if isinstance(bv, bool) or not isinstance(bv, (int, np.integer)) or int(bv) != act_bad:
                    q_ok = False
            if max_ar_col is not None:
                try:
                    mv = float(max_ar_col[i])
                    if (not math.isfinite(mv)) or (not math.isfinite(act_max_ar)) or abs(mv - act_max_ar) > max(0.05, 1e-3 * max(act_max_ar, 1.0)):
                        q_ok = False
                except (TypeError, ValueError):
                    q_ok = False
            if min_ang_col is not None:
                try:
                    av = float(min_ang_col[i])
                    if (not math.isfinite(av)) or abs(av - act_min_ang) > 0.05:
                        q_ok = False
                except (TypeError, ValueError):
                    q_ok = False
            if not q_ok:
                n_quality_meta_mismatch += 1

        # Parse and verify footprint_wkb against STL roof projection
        fp_area_val: float | None = None
        if fp_wkbs is not None:
            wkb_i = fp_wkbs[i]
            if not wkb_i:
                if check_footprints:
                    n_footprint_invalid += 1
            else:
                try:
                    fp_geom = from_wkb(wkb_i)
                    if fp_geom is None or fp_geom.is_empty or not isinstance(fp_geom, (Polygon, MultiPolygon)):
                        n_footprint_invalid += 1
                    else:
                        fp_area_val = float(fp_geom.area)
                        if (not math.isfinite(fp_area_val)) or fp_area_val <= 0.0:
                            n_footprint_invalid += 1
                        elif check_footprints:
                            fp_ok, used_fast, sym_d = _verify_group_footprint_exact(
                                rec_slice, role_slice, fp_geom, fp_area_val
                            )
                            if used_fast:
                                fp_fast_groups += 1
                            else:
                                fp_exact_groups += 1
                            if sym_d > max_fp_sym_diff:
                                max_fp_sym_diff = sym_d
                            if not fp_ok:
                                n_footprint_mismatch += 1
                except Exception:
                    n_footprint_invalid += 1

        # Planar evidence volume AND area cross-check
        ev_raw = planar_col[i]
        if ev_raw:
            try:
                planar_ref, planar_area, p_min, p_max, p_moment = _planar_integrals(str(ev_raw))
            except (ValueError, TypeError, KeyError, IndexError, json.JSONDecodeError):
                n_planar_parse_err += 1
                n_planar_mismatch += 1
                planar_ref = None
                planar_area = None
            if planar_ref is not None:
                if abs(p_min - act_zmin) > 1e-3 or abs(p_max - act_zmax) > 1e-3:
                    n_planar_z_mismatch += 1
                moment = _stl_first_moment_z(rec_slice)
                if not math.isclose(moment, p_moment, abs_tol=0.05, rel_tol=rel_vol_tol):
                    n_moment_mismatch += 1
                p_tol = max(abs_vol_tol_m3, rel_vol_tol * max(abs(planar_ref), 1.0))
                if (not math.isfinite(byte_vol)) or abs(byte_vol - planar_ref) > p_tol:
                    n_planar_mismatch += 1
            if planar_area is not None and fp_area_val is not None:
                a_tol = max(0.05, 1e-3 * max(fp_area_val, 1.0))
                if abs(planar_area - fp_area_val) > a_tol:
                    n_planar_area_mismatch += 1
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
    if n_signed_vol_mismatch > 0:
        findings.append(
            f"{n_signed_vol_mismatch} groups have signed_volume_m3 disagreeing with STL-integrated signed volume."
        )
    if n_z_extrema_mismatch > 0:
        findings.append(
            f"{n_z_extrema_mismatch} groups have z_bot_m/z_top_m disagreeing with actual STL vertex Z extrema."
        )
    if n_soffit_flag_mismatch > 0:
        findings.append(
            f"{n_soffit_flag_mismatch} groups have has_elevated_soffit contradicting buildings.roles.uint8 ROLE_SOFFIT."
        )
    if n_tall_sup_mismatch > 0:
        findings.append(
            f"{n_tall_sup_mismatch} groups have tall_height_supported contradicting building_members.parquet support."
        )
    if n_quality_meta_mismatch > 0:
        findings.append(
            f"{n_quality_meta_mismatch} groups have n_bad_quality_tris/max_ar/min_angle_deg disagreeing with STL geometry."
        )
    if n_policy_embed_invalid > 0:
        findings.append(
            f"{n_policy_embed_invalid} groups have invalid geometry_policy, ground_reference_m, or embedding_target_m."
        )
    if n_footprint_invalid > 0:
        findings.append(f"{n_footprint_invalid} groups have missing, empty, or malformed footprint_wkb.")
    if n_footprint_mismatch > 0:
        findings.append(
            f"{n_footprint_mismatch} groups have footprint_wkb disagreeing with actual STL roof XY projection "
            f"(max symmetric difference = {max_fp_sym_diff:.4f} m^2)."
        )
    if n_planar_parse_err > 0:
        findings.append(f"{n_planar_parse_err} catalog rows have malformed, inverted, overlapping, or non-finite planar_evidence_json.")
    if n_planar_missing > 0:
        findings.append(f"{n_planar_missing} catalog rows are missing required planar_evidence_json.")
    if n_planar_mismatch > 0:
        findings.append(
            f"{n_planar_mismatch} groups failed independent planar-evidence reference volume check."
        )
    if n_planar_z_mismatch:
        findings.append(f"{n_planar_z_mismatch} groups have planar Z extrema inconsistent with STL.")
    if n_moment_mismatch:
        findings.append(f"{n_moment_mismatch} groups have a planar first vertical moment inconsistent with STL.")
    if n_planar_area_mismatch > 0:
        findings.append(
            f"{n_planar_area_mismatch} groups have planar_evidence_json total area disagreeing with footprint_wkb area."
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
        and n_signed_vol_mismatch == 0
        and n_z_extrema_mismatch == 0
        and n_soffit_flag_mismatch == 0
        and n_tall_sup_mismatch == 0
        and n_quality_meta_mismatch == 0
        and n_policy_embed_invalid == 0
        and n_footprint_invalid == 0
        and n_footprint_mismatch == 0
        and n_planar_parse_err == 0
        and n_planar_missing == 0
        and n_planar_mismatch == 0
        and n_planar_z_mismatch == 0
        and n_moment_mismatch == 0
        and n_planar_area_mismatch == 0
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
            "signed_volume_mismatches": n_signed_vol_mismatch,
            "z_extrema_mismatches": n_z_extrema_mismatch,
            "planar_z_mismatches": n_planar_z_mismatch,
            "planar_moment_mismatches": n_moment_mismatch,
            "soffit_flag_mismatches": n_soffit_flag_mismatch,
            "tall_support_mismatches": n_tall_sup_mismatch,
            "quality_metadata_mismatches": n_quality_meta_mismatch,
            "policy_or_embed_invalid": n_policy_embed_invalid,
            "footprint_wkb_invalid": n_footprint_invalid,
            "footprint_wkb_mismatches": n_footprint_mismatch,
            "footprint_fast_path_groups": fp_fast_groups,
            "footprint_exact_fallback_groups": fp_exact_groups,
            "max_footprint_sym_diff_m2": round(max_fp_sym_diff, 6),
            "planar_evidence_parse_errors": n_planar_parse_err,
            "planar_evidence_missing": n_planar_missing,
            "planar_reference_volume_mismatches": n_planar_mismatch,
            "planar_area_mismatches": n_planar_area_mismatch,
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
    """Independently parse and validate ``building_members.parquet`` and ``geometry_changes.parquet``."""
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
    n_dup_member_keys = 0
    if not miss_m:
        gids = m_tbl["group_id"].to_pylist()
        hs = m_tbl["height_m"].to_pylist()
        mhs = m_tbl["min_height_m"].to_pylist()
        srcs = m_tbl["src_id"].to_pylist()
        is_parts = m_tbl["is_part"].to_pylist()
        lineages = m_tbl["source_lineage_json"].to_pylist()
        q10s = m_tbl["donor_q10_m"].to_pylist() if "donor_q10_m" in m_cols else [None] * n_members
        q90s = m_tbl["donor_q90_m"].to_pylist() if "donor_q90_m" in m_cols else [None] * n_members
        seen_keys: set[tuple[str, str]] = set()

        for gid, h, mh, sid, ip, lin, q10, q90 in zip(gids, hs, mhs, srcs, is_parts, lineages, q10s, q90s):
            row_bad = False
            try:
                hf = float(h)
                mhf = float(mh)
            except (TypeError, ValueError):
                row_bad = True
                hf = mhf = float("nan")
            if (
                (not math.isfinite(hf))
                or hf <= 0.0
                or (not math.isfinite(mhf))
                or mhf < 0.0
                or mhf >= hf
                or not sid
                or not isinstance(ip, bool)
            ):
                row_bad = True
            if q10 is not None or q90 is not None:
                try:
                    q10f = float(q10) if q10 is not None else None
                    q90f = float(q90) if q90 is not None else None
                    if q10f is not None and ((not math.isfinite(q10f)) or q10f < 0.0):
                        row_bad = True
                    if q90f is not None and ((not math.isfinite(q90f)) or q90f < 0.0):
                        row_bad = True
                    if q10f is not None and q90f is not None and q10f > q90f + 1e-6:
                        row_bad = True
                except (TypeError, ValueError):
                    row_bad = True
            if lin is not None and str(lin).strip() != "":
                try:
                    parsed_lin = json.loads(str(lin))
                    if not isinstance(parsed_lin, (list, dict)):
                        row_bad = True
                except Exception:
                    row_bad = True
            key_pair = (str(gid), str(sid))
            if key_pair in seen_keys:
                n_dup_member_keys += 1
            seen_keys.add(key_pair)
            if row_bad:
                n_bad_member_vals += 1

        if n_bad_member_vals > 0:
            findings.append(
                f"building_members.parquet has {n_bad_member_vals} rows with invalid heights/min_height/is_part/quantiles/lineage or empty src_id."
            )
        if n_dup_member_keys > 0:
            findings.append(
                f"building_members.parquet contains {n_dup_member_keys} duplicate (group_id, src_id) key pair(s)."
            )

    n_bad_change_vals = 0
    n_bad_change_wkb = 0
    n_conn_changes = 0
    if not miss_c:
        ab_list = c_tbl["area_before_m2"].to_pylist()
        aa_list = c_tbl["area_after_m2"].to_pylist()
        vb_list = c_tbl["volume_before_m3"].to_pylist()
        va_list = c_tbl["volume_after_m3"].to_pylist()
        cc_list = c_tbl["changes_physical_connectivity"].to_pylist()
        hb_list = c_tbl["holes_before"].to_pylist() if "holes_before" in c_cols else [0] * n_changes
        ha_list = c_tbl["holes_after"].to_pylist() if "holes_after" in c_cols else [0] * n_changes
        ed_list = c_tbl["elevation_delta_m"].to_pylist() if "elevation_delta_m" in c_cols else [0.0] * n_changes
        owkb_list = c_tbl["original_wkb"].to_pylist() if "original_wkb" in c_cols else [None] * n_changes
        rwkb_list = c_tbl["resulting_wkb"].to_pylist() if "resulting_wkb" in c_cols else [None] * n_changes

        for ab, aa, vb, va, cc, hb, ha, ed, owkb, rwkb in zip(
            ab_list, aa_list, vb_list, va_list, cc_list, hb_list, ha_list, ed_list, owkb_list, rwkb_list
        ):
            try:
                abf, aaf, vbf, vaf, edf = float(ab), float(aa), float(vb), float(va), float(ed)
                if (
                    any(not math.isfinite(x) for x in (abf, aaf, vbf, vaf, edf))
                    or abf < 0.0
                    or aaf < 0.0
                    or vbf < 0.0
                    or vaf < 0.0
                    or (not isinstance(cc, bool))
                    or isinstance(hb, bool)
                    or isinstance(ha, bool)
                    or int(hb) < 0
                    or int(ha) < 0
                ):
                    n_bad_change_vals += 1
                    continue
                if cc:
                    n_conn_changes += 1
            except (TypeError, ValueError):
                n_bad_change_vals += 1
                continue

            if owkb:
                try:
                    og = from_wkb(owkb)
                    oa = float(og.area)
                    if abs(oa - abf) > max(0.05, 5e-3 * max(abf, 1.0)):
                        n_bad_change_wkb += 1
                except Exception:
                    n_bad_change_wkb += 1
            if rwkb:
                try:
                    rg = from_wkb(rwkb)
                    ra = float(rg.area)
                    if abs(ra - aaf) > max(0.05, 5e-3 * max(aaf, 1.0)):
                        n_bad_change_wkb += 1
                except Exception:
                    n_bad_change_wkb += 1

        if n_bad_change_vals > 0:
            findings.append(
                f"geometry_changes.parquet has {n_bad_change_vals} row(s) with invalid area/volume/holes/elevation_delta/bool values."
            )
        if n_bad_change_wkb > 0:
            findings.append(
                f"geometry_changes.parquet has {n_bad_change_wkb} row(s) with corrupt WKB or WKB area contradicting declared area_before/after_m2."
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
        if "connectivity_changing_repairs" in b_meta and (
            isinstance(b_meta["connectivity_changing_repairs"], bool)
            or not isinstance(b_meta["connectivity_changing_repairs"], int)
            or b_meta["connectivity_changing_repairs"] != n_conn_changes
        ):
            findings.append(
                f"geometry_changes.parquet connectivity-changing count ({n_conn_changes}) disagrees with "
                f"manifest buildings.connectivity_changing_repairs ({b_meta['connectivity_changing_repairs']})."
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
    metrics["duplicate_member_keys"] = n_dup_member_keys
    metrics["bad_change_values"] = n_bad_change_vals
    metrics["bad_change_wkb"] = n_bad_change_wkb
    metrics["connectivity_changing_repairs"] = n_conn_changes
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


def _independent_macdonald_tile(
    lp_val: float,
    lf_val: float,
    hm_val: float,
    water_frac: float,
    n_rem: int,
    *,
    a_full: float | None,
    params: dict[str, Any],
) -> tuple[float, float, float, float]:
    """Independent Macdonald (1998) + Grimmond & Oke (1999) recomputation inside verify/ (zero production imports)."""
    alpha = float(params.get("alpha", 4.43))
    beta = float(params.get("beta", 1.0))
    cd = float(params.get("cd", 1.2))
    kappa = float(params.get("kappa", 0.41))
    lp_clip = float(params.get("lambda_p_clip", 0.90))
    lf_clip = float(params.get("lambda_f_clip", 0.35))
    d_clip = float(params.get("d_ratio_clip", 0.92))
    z0_land = float(params.get("z0_land_background_m", 0.03))
    z0_water = float(params.get("z0_water_background_m", 0.0005))
    cap_raw = params.get("z0_policy_cap_m")
    z0_cap = float(cap_raw) if cap_raw is not None else None

    is_water_tile = (water_frac >= 0.95) and (a_full is not None and a_full < 1.0)
    if is_water_tile:
        z_mac = z0_water
        z_cap = min(z_mac, z0_cap) if z0_cap is not None else z_mac
        return 0.0, z_mac, z_cap, 0.0

    if n_rem == 0:
        z_mac = z0_land
        z_cap = min(z_mac, z0_cap) if z0_cap is not None else z_mac
        return 0.0, z_mac, z_cap, 0.0

    lp = min(max(lp_val, 0.0), lp_clip)
    lf = min(max(lf_val, 0.0), lf_clip)
    hm = max(hm_val, 0.0)
    if lp > 1e-4 and lf > 1e-4 and hm > 1.0:
        d_ratio = min(max(1.0 + (alpha ** (-lp)) * (lp - 1.0), 0.0), d_clip)
        one_minus_d = max(1.0 - d_ratio, 1.0 - d_clip)
        term = (0.5 * beta * cd / (kappa * kappa)) * one_minus_d * lf
        expo = -((max(term, 1e-9)) ** -0.5)
        z0_bldg = hm * one_minus_d * math.exp(min(max(expo, -30.0), 0.0))
        z0_mac = max(z0_bldg, z0_land)
        d_res = hm * d_ratio
    else:
        z0_bldg = 0.0
        z0_mac = z0_land
        d_res = 0.0

    z_cap = min(z0_mac, z0_cap) if z0_cap is not None else z0_mac
    return z0_bldg, z0_mac, z_cap, d_res


def verify_regional_disjoint_inventory(
    full_stl_path: pathlib.Path,
    full_catalog_path: pathlib.Path,
    retained_stl_path: pathlib.Path,
    retained_catalog_path: pathlib.Path,
    removed_catalog_path: pathlib.Path,
    *,
    full_roles_path: pathlib.Path | None = None,
    retained_roles_path: pathlib.Path | None = None,
    residual_tiles_path: pathlib.Path | None = None,
    regional_manifest: dict[str, Any] | None = None,
    perimeter_clearance_m: float = 0.0,
    domain_bounds_xy: tuple[float, float, float, float] | None = None,
    check_name: str = "regional_disjoint_inventory",
) -> CheckResult:
    """Independently verify B_full == B_explicit ⊔ B_removed, byte-exact retained STL/roles, budget, and Macdonald tiles."""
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

    findings: list[str] = []
    n_ret_role_mismatch = 0
    n_attr_mismatch = 0
    n_dup_ids_full = 0
    n_dup_ids_ret = 0
    n_dup_ids_rem = 0
    n_full_oob = 0
    n_ret_oob = 0
    n_byte_mismatch = 0
    n_ret_overlap_tris = 0
    n_ret_uncovered_tris = 0
    n_full_uncovered_tris = 0
    n_perim_viol = 0

    try:
        t_full = pq.read_table(full_catalog_path)
        t_ret = pq.read_table(retained_catalog_path)
        t_rem = pq.read_table(removed_catalog_path)

        full_id_list = [str(x) for x in t_full["group_id"].to_pylist()]
        ret_id_list = [str(x) for x in t_ret["group_id"].to_pylist()]
        rem_id_list = [str(x) for x in t_rem["group_id"].to_pylist()]

        full_ids = set(full_id_list)
        ret_ids = set(ret_id_list)
        rem_ids = set(rem_id_list)
        n_dup_ids_full = len(full_id_list) - len(full_ids)
        n_dup_ids_ret = len(ret_id_list) - len(ret_ids)
        n_dup_ids_rem = len(rem_id_list) - len(rem_ids)

        overlap_ids = ret_ids & rem_ids
        missing_ids = full_ids - (ret_ids | rem_ids)
        extra_ids = (ret_ids | rem_ids) - full_ids

        # Load full/retained roles if present for byte-exact role slice verification
        full_roles_arr = (
            np.frombuffer(full_roles_path.read_bytes(), dtype=np.uint8)
            if (full_roles_path is not None and full_roles_path.exists())
            else None
        )
        ret_roles_arr = (
            np.frombuffer(retained_roles_path.read_bytes(), dtype=np.uint8)
            if (retained_roles_path is not None and retained_roles_path.exists())
            else None
        )

        # Build full group attribute & raw STL/role hash index
        full_hash_by_id: dict[str, str] = {}
        full_role_hash_by_id: dict[str, str] = {}
        full_rows_by_id: dict[str, dict[str, Any]] = {}
        full_covered = np.zeros(full_stl.n_triangles, dtype=np.int32)
        for row in t_full.to_pylist():
            gid = str(row["group_id"])
            full_rows_by_id[gid] = row
            s_i, c_i = int(row["triangle_start"]), int(row["triangle_count"])
            if s_i < 0 or c_i <= 0 or s_i + c_i > full_stl.n_triangles:
                n_full_oob += 1
                continue
            full_covered[s_i : s_i + c_i] += 1
            rec = full_stl.records[s_i : s_i + c_i]
            full_hash_by_id[gid] = hashlib.sha256(np.ascontiguousarray(rec).tobytes()).hexdigest()
            if full_roles_arr is not None and s_i + c_i <= len(full_roles_arr):
                full_role_hash_by_id[gid] = hashlib.sha256(
                    np.ascontiguousarray(full_roles_arr[s_i : s_i + c_i]).tobytes()
                ).hexdigest()

        invariant_cols = (
            "member_count",
            "expected_volume_m3",
            "signed_volume_m3",
            "ground_reference_m",
            "z_bot_m",
            "z_top_m",
            "footprint_wkb",
        )

        def _row_attrs_match(gid: str, row_sub: dict[str, Any]) -> bool:
            base = full_rows_by_id.get(gid)
            if base is None:
                return True
            for col in invariant_cols:
                if col in base and col in row_sub:
                    b_v, s_v = base[col], row_sub[col]
                    if isinstance(b_v, float) and isinstance(s_v, float):
                        if not (math.isfinite(b_v) and math.isfinite(s_v) and abs(b_v - s_v) <= 1e-6 * max(abs(b_v), 1.0)):
                            return False
                    elif b_v != s_v:
                        return False
            return True

        ret_covered = np.zeros(ret_stl.n_triangles, dtype=np.int32)
        for row in t_ret.to_pylist():
            gid = str(row["group_id"])
            if not _row_attrs_match(gid, row):
                n_attr_mismatch += 1
            s_i, c_i = int(row["triangle_start"]), int(row["triangle_count"])
            if s_i < 0 or c_i <= 0 or s_i + c_i > ret_stl.n_triangles:
                n_ret_oob += 1
                continue
            ret_covered[s_i : s_i + c_i] += 1
            rec = ret_stl.records[s_i : s_i + c_i]
            ret_sha = hashlib.sha256(np.ascontiguousarray(rec).tobytes()).hexdigest()
            if full_hash_by_id.get(gid) != ret_sha:
                n_byte_mismatch += 1
            if ret_roles_arr is not None and full_role_hash_by_id:
                r_st = int(row.get("role_start", s_i))
                r_cnt = int(row.get("role_count", c_i))
                if r_st < 0 or r_cnt != c_i or r_st + r_cnt > len(ret_roles_arr):
                    n_ret_role_mismatch += 1
                else:
                    r_sha = hashlib.sha256(
                        np.ascontiguousarray(ret_roles_arr[r_st : r_st + r_cnt]).tobytes()
                    ).hexdigest()
                    if full_role_hash_by_id.get(gid) != r_sha:
                        n_ret_role_mismatch += 1

        for row in t_rem.to_pylist():
            gid = str(row["group_id"])
            if not _row_attrs_match(gid, row):
                n_attr_mismatch += 1

        n_ret_overlap_tris = int(np.sum(ret_covered > 1))
        n_ret_uncovered_tris = int(np.sum(ret_covered == 0))
        n_full_uncovered_tris = int(np.sum(full_covered == 0))

        # Hard triangle budget check when configured in regional_manifest
        if isinstance(regional_manifest, dict):
            hb = regional_manifest.get("hard_triangle_budget")
            if hb is not None:
                if isinstance(hb, bool) or not isinstance(hb, (int, np.integer)) or int(hb) < 0:
                    findings.append(f"regional_manifest.hard_triangle_budget must be a non-negative integer, got {hb!r}.")
                elif ret_stl.n_triangles > int(hb):
                    findings.append(
                        f"Retained triangle count ({ret_stl.n_triangles}) exceeds hard_triangle_budget ({int(hb)})."
                    )
            reg_sum = regional_manifest.get("summary")
            if isinstance(reg_sum, dict):
                for s_key, actual_v in (
                    ("full_groups", len(full_id_list)),
                    ("retained_groups", len(ret_id_list)),
                    ("removed_groups", len(rem_id_list)),
                    ("full_triangles", full_stl.n_triangles),
                    ("retained_triangles", ret_stl.n_triangles),
                ):
                    if s_key in reg_sum and reg_sum[s_key] != actual_v:
                        findings.append(
                            f"regional_manifest.summary.{s_key} ({reg_sum[s_key]}) disagrees with actual ({actual_v})."
                        )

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
    residual_tile_specs: tuple[tuple[str, str, float | None, float | None, bool], ...] = (
        ("tile_id", "id", None, None, False),
        ("tx_idx", "int", 0.0, None, False),
        ("ty_idx", "int", 0.0, None, False),
        ("cx_local_m", "float", None, None, False),
        ("cy_local_m", "float", None, None, False),
        ("tile_area_m2", "float", 0.0, None, True),
        ("water_frac", "float", -1e-6, 1.0 + 1e-6, False),
        ("unknown_frac", "float", -1e-6, 1.0 + 1e-6, False),
        ("n_kept_groups", "int", 0.0, None, False),
        ("n_removed_groups", "int", 0.0, None, False),
        ("area_removed_m2", "float", 0.0, None, False),
        ("volume_removed_m3", "float", 0.0, None, False),
        ("lambda_p_removed", "float", 0.0, None, False),
        ("lambda_f_removed_iso", "float", 0.0, None, False),
        ("h_removed_mean_m", "float", 0.0, None, False),
        ("z0_building_raw_m", "float", 0.0, None, False),
        ("z0_macdonald_raw_m", "float", 0.0, None, False),
        ("z0_policy_capped_m", "float", 0.0, None, False),
        ("d_residual_diag_m", "float", 0.0, None, False),
    )

    mac_params: dict[str, Any] = {}
    if isinstance(regional_manifest, dict):
        if isinstance(regional_manifest.get("macdonald_params"), dict):
            mac_params = dict(regional_manifest["macdonald_params"])
        elif isinstance((regional_manifest.get("summary") or {}).get("macdonald_params"), dict):
            mac_params = dict(regional_manifest["summary"]["macdonald_params"])
        if "z0_policy_cap_m" in regional_manifest and "z0_policy_cap_m" not in mac_params:
            mac_params["z0_policy_cap_m"] = regional_manifest["z0_policy_cap_m"]
        if "tile_size_m" in regional_manifest and "tile_size_m" not in mac_params:
            mac_params["tile_size_m"] = regional_manifest["tile_size_m"]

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
                    has_extra_mac_cols = {"area_kept_m2", "area_full_m2", "area_denom_m2", "frontal_area_removed_iso_m2"}.issubset(tcols)
                    if has_extra_mac_cols:
                        for ec in ("area_kept_m2", "area_full_m2", "area_denom_m2", "frontal_area_removed_iso_m2"):
                            col_data[ec] = tiles[ec].to_pylist()

                    n_rows_t = len(tiles)
                    n_bad_tile_vals = 0
                    bad_col_counts: dict[str, int] = {}
                    seen_tile_ids: set[Any] = set()
                    seen_txty: set[tuple[int, int]] = set()
                    n_dup_tile_ids = 0
                    n_dup_txty = 0
                    n_cap_exceeds_raw = 0
                    n_removed_zero_geom = 0
                    n_water_unknown_gt1 = 0
                    n_macdonald_mismatch = 0
                    n_tile_geom_mismatch = 0
                    sum_tile_area_rem = 0.0
                    sum_tile_vol_rem = 0.0
                    sum_tile_area = 0.0

                    tile_size_m = float(mac_params["tile_size_m"]) if mac_params.get("tile_size_m") else None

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
                            else:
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

                        tx_i = parsed_row["tx_idx"]
                        ty_i = parsed_row["ty_idx"]
                        if (tx_i, ty_i) in seen_txty:
                            n_dup_txty += 1
                        seen_txty.add((tx_i, ty_i))

                        wf = parsed_row["water_frac"]
                        uf = parsed_row["unknown_frac"]
                        if wf + uf > 1.0 + 1e-3:
                            n_water_unknown_gt1 += 1

                        nri = parsed_row["n_removed_groups"]
                        zbf = parsed_row["z0_building_raw_m"]
                        zmf = parsed_row["z0_macdonald_raw_m"]
                        zcf = parsed_row["z0_policy_capped_m"]
                        drf = parsed_row["d_residual_diag_m"]
                        arf = parsed_row["area_removed_m2"]
                        vrf = parsed_row["volume_removed_m3"]
                        lpf = parsed_row["lambda_p_removed"]
                        lff = parsed_row["lambda_f_removed_iso"]
                        hmf = parsed_row["h_removed_mean_m"]
                        taf = parsed_row["tile_area_m2"]
                        sum_tile_area += taf

                        # Spatial tile box check when domain_bounds_xy & tile_size_m are known
                        if domain_bounds_xy is not None and tile_size_m is not None and tile_size_m > 0.0:
                            dx0, dy0, dx1, dy1 = domain_bounds_xy
                            ex0 = dx0 + tx_i * tile_size_m
                            ex1 = min(dx1, ex0 + tile_size_m)
                            ey0 = dy0 + ty_i * tile_size_m
                            ey1 = min(dy1, ey0 + tile_size_m)
                            exp_cx = 0.5 * (ex0 + ex1)
                            exp_cy = 0.5 * (ey0 + ey1)
                            exp_ta = max(0.0, ex1 - ex0) * max(0.0, ey1 - ey0)
                            if (
                                abs(parsed_row["cx_local_m"] - exp_cx) > 1e-2
                                or abs(parsed_row["cy_local_m"] - exp_cy) > 1e-2
                                or abs(taf - exp_ta) > max(0.05, 1e-4 * max(exp_ta, 1.0))
                            ):
                                n_tile_geom_mismatch += 1

                        a_full_v: float | None = None
                        if has_extra_mac_cols:
                            try:
                                ak_v = float(col_data["area_kept_m2"][r_idx])
                                a_full_v = float(col_data["area_full_m2"][r_idx])
                                aden_v = float(col_data["area_denom_m2"][r_idx])
                                af_v = float(col_data["frontal_area_removed_iso_m2"][r_idx])
                                if any(not math.isfinite(x) or x < -1e-9 for x in (ak_v, a_full_v, aden_v, af_v)) or aden_v <= 0.0:
                                    n_macdonald_mismatch += 1
                                else:
                                    if abs(a_full_v - (ak_v + arf)) > max(1e-3, 1e-4 * max(a_full_v, 1.0)):
                                        n_macdonald_mismatch += 1
                                    if abs(lpf - (arf / aden_v)) > 1e-4:
                                        n_macdonald_mismatch += 1
                                    if abs(lff - (af_v / aden_v)) > 1e-4:
                                        n_macdonald_mismatch += 1
                            except (TypeError, ValueError):
                                n_macdonald_mismatch += 1

                        if nri == 0:
                            if zbf > 1e-9:
                                n_zero_removed_viol += 1
                            if arf > 1e-6 or vrf > 1e-6 or drf > 1e-9 or lpf > 1e-6 or lff > 1e-6 or hmf > 1e-6:
                                n_bad_tile_vals += 1
                                bad_col_counts["zero_removed_consistency"] = (
                                    bad_col_counts.get("zero_removed_consistency", 0) + 1
                                )
                        else:
                            if arf <= 0.0 or vrf <= 0.0:
                                n_removed_zero_geom += 1
                            else:
                                exp_hm = vrf / arf if arf > 1e-3 else 0.0
                                if abs(hmf - exp_hm) > max(1e-2, 2e-3 * max(exp_hm, 1.0)):
                                    n_macdonald_mismatch += 1

                        if zcf > zmf + 1e-5:
                            n_cap_exceeds_raw += 1

                        # Independent Macdonald formula recomputation (when mac_params available or default non-water)
                        if mac_params or has_extra_mac_cols:
                            zb_e, zm_e, zc_e, dr_e = _independent_macdonald_tile(
                                lpf,
                                lff,
                                hmf,
                                wf,
                                nri,
                                a_full=a_full_v if a_full_v is not None else (0.0 if (nri == 0 and parsed_row["n_kept_groups"] == 0) else 10.0),
                                params=mac_params,
                            )
                            if (
                                abs(zbf - zb_e) > max(1e-4, 2e-3 * max(zb_e, 1e-3))
                                or abs(zmf - zm_e) > max(1e-4, 2e-3 * max(zm_e, 1e-3))
                                or abs(zcf - zc_e) > max(1e-4, 2e-3 * max(zc_e, 1e-3))
                                or abs(drf - dr_e) > max(2e-3, 2e-3 * max(dr_e, 1e-2))
                            ):
                                n_macdonald_mismatch += 1

                        sum_tile_area_rem += arf
                        sum_tile_vol_rem += vrf

                    if domain_bounds_xy is not None:
                        dom_area = max(0.0, domain_bounds_xy[2] - domain_bounds_xy[0]) * max(
                            0.0, domain_bounds_xy[3] - domain_bounds_xy[1]
                        )
                        if abs(sum_tile_area - dom_area) > max(1.0, 1e-3 * max(dom_area, 1.0)):
                            tile_schema_findings.append(
                                f"Sum of tile_area_m2 ({sum_tile_area:.2f}) disagrees with domain area ({dom_area:.2f})."
                            )

                    if n_bad_tile_vals > 0:
                        tile_schema_findings.append(
                            f"z0_residual_tiles.parquet contains {n_bad_tile_vals} row(s) with invalid/non-finite/"
                            f"out-of-range values (by column: {bad_col_counts})."
                        )
                    if n_dup_tile_ids > 0:
                        tile_schema_findings.append(
                            f"z0_residual_tiles.parquet contains {n_dup_tile_ids} duplicate tile_id value(s)."
                        )
                    if n_dup_txty > 0:
                        tile_schema_findings.append(
                            f"z0_residual_tiles.parquet contains {n_dup_txty} duplicate (tx_idx, ty_idx) cell(s)."
                        )
                    if n_water_unknown_gt1 > 0:
                        tile_schema_findings.append(
                            f"z0_residual_tiles.parquet has {n_water_unknown_gt1} row(s) with water_frac + unknown_frac > 1."
                        )
                    if n_tile_geom_mismatch > 0:
                        tile_schema_findings.append(
                            f"z0_residual_tiles.parquet has {n_tile_geom_mismatch} row(s) with cx/cy/tile_area disagreeing with tile grid."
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
                    if n_macdonald_mismatch > 0:
                        tile_schema_findings.append(
                            f"z0_residual_tiles.parquet failed independent Macdonald roughness/ratio recomputation on {n_macdonald_mismatch} row(s)."
                        )

                    rem_cols = set(t_rem.column_names)
                    if "footprint_wkb" in rem_cols and len(t_rem) > 0:
                        rem_wkbs = t_rem["footprint_wkb"].to_pylist()
                        rem_areas = [float(from_wkb(w).area) if w else 0.0 for w in rem_wkbs]
                        exp_rem_area = float(sum(rem_areas))
                        area_tol = max(2.0, 2e-3 * max(exp_rem_area, 1.0), 0.01 * n_rows_t)
                        if abs(sum_tile_area_rem - exp_rem_area) > area_tol:
                            tile_schema_findings.append(
                                f"Residual tile removed area sum ({sum_tile_area_rem:.2f} m^2) disagrees with "
                                f"buildings_removed_catalog.parquet ({exp_rem_area:.2f} m^2)."
                            )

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

    findings.extend(tile_schema_findings)
    if n_dup_ids_full > 0 or n_dup_ids_ret > 0 or n_dup_ids_rem > 0:
        findings.append(
            f"Duplicate group_id values in regional catalogs (full={n_dup_ids_full}, retained={n_dup_ids_ret}, removed={n_dup_ids_rem})."
        )
    if overlap_ids:
        findings.append(f"Double-counting violation: {len(overlap_ids)} group_ids appear in BOTH explicit and removed.")
    if missing_ids:
        findings.append(f"Inventory leak: {len(missing_ids)} group_ids from full catalog are missing.")
    if extra_ids:
        findings.append(f"Unexpected {len(extra_ids)} group_ids not present in full catalog.")
    if n_attr_mismatch > 0:
        findings.append(
            f"{n_attr_mismatch} group(s) in retained/removed catalogs have attributes disagreeing with full catalog."
        )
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
    if n_ret_role_mismatch > 0:
        findings.append(f"{n_ret_role_mismatch} retained groups have role sidecar bytes disagreeing with full roles sidecar.")
    if n_perim_viol > 0:
        findings.append(f"{n_perim_viol} retained STL vertices violate {perimeter_clearance_m} m perimeter clearance.")
    if n_zero_removed_viol > 0:
        findings.append(f"{n_zero_removed_viol} tiles with 0 removed buildings report non-zero building roughness.")

    passed = len(findings) == 0

    return CheckResult(
        check=check_name,
        category=AssessmentCategory.MODELING_FIDELITY,
        status=VerificationStatus.PASS if passed else VerificationStatus.FAIL,
        coverage=CoverageInfo(tested=len(full_ids), total=len(full_ids), sampling=False),
        metrics={
            "full_groups": len(full_ids),
            "retained_groups": len(ret_ids),
            "removed_groups": len(rem_ids),
            "duplicate_ids_full": n_dup_ids_full,
            "duplicate_ids_retained": n_dup_ids_ret,
            "duplicate_ids_removed": n_dup_ids_rem,
            "overlap_groups": len(overlap_ids),
            "missing_groups": len(missing_ids),
            "extra_groups": len(extra_ids),
            "attribute_mismatches": n_attr_mismatch,
            "retained_oob_spans": n_ret_oob,
            "retained_overlapping_triangles": n_ret_overlap_tris,
            "retained_uncovered_triangles": n_ret_uncovered_tris,
            "retained_byte_mismatches": n_byte_mismatch,
            "retained_role_mismatches": n_ret_role_mismatch,
            "perimeter_clearance_violations": n_perim_viol,
            "zero_removed_roughness_violations": n_zero_removed_viol,
        },
        findings=tuple(findings),
    )
