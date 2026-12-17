"""Independent little-endian binary STL parser and triangle quality checker.

Zero runtime imports from geo2cfd production geometry/terrain/fusion/regional modules.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import pathlib
import struct

import numpy as np

from geo2cfd.constants import (
    DEFAULT_AR_LIMIT,
    DEFAULT_DEGENERATE_BUILDING_AREA_M2,
    DEFAULT_MIN_ANGLE_DEG,
    DEFAULT_NORMAL_DOT_MIN,
    DEFAULT_NORMAL_LEN_TOL,
    STL_DTYPE,
    STL_HEADER_BYTES,
    STL_PREFIX_BYTES,
    STL_RECORD_BYTES,
)
from geo2cfd.contracts.audit import (
    AssessmentCategory,
    CheckResult,
    CoverageInfo,
    VerificationStatus,
)


@dataclass(frozen=True)
class BinarySTLData:
    """Memory-mapped little-endian binary STL view with explicit Windows-safe close()."""

    path: pathlib.Path
    header: str
    file_bytes: int
    n_triangles: int
    records: np.ndarray  # structured array of STL_DTYPE

    def close(self) -> None:
        mm = getattr(self.records, "_mmap", None)
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass

    def __enter__(self) -> BinarySTLData:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def sha256_file(path: pathlib.Path, chunk_size: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def read_binary_stl(path: pathlib.Path) -> BinarySTLData:
    """Independently validate binary STL framing (exact 84 + 50*N bytes) and memmap."""
    if not path.exists():
        raise FileNotFoundError(f"Binary STL not found: {path}")
    file_bytes = int(path.stat().st_size)
    if file_bytes < STL_PREFIX_BYTES:
        raise ValueError(
            f"Truncated binary STL {path.name}: {file_bytes} bytes < {STL_PREFIX_BYTES} header bytes"
        )
    with path.open("rb") as f:
        header_raw = f.read(STL_HEADER_BYTES)
        n_tris = int(struct.unpack("<I", f.read(4))[0])

    expected_bytes = STL_PREFIX_BYTES + STL_RECORD_BYTES * n_tris
    if file_bytes != expected_bytes:
        raise ValueError(
            f"Binary STL size mismatch for {path.name}: actual={file_bytes} bytes, "
            f"expected={expected_bytes} bytes for {n_tris} triangles"
        )

    header = header_raw.decode("ascii", errors="replace").rstrip("\x00").strip()
    if n_tris == 0:
        records = np.empty((0,), dtype=STL_DTYPE)
    else:
        records = np.memmap(path, dtype=STL_DTYPE, mode="r", offset=STL_PREFIX_BYTES, shape=(n_tris,))
    return BinarySTLData(
        path=path,
        header=header,
        file_bytes=file_bytes,
        n_triangles=n_tris,
        records=records,
    )


def compute_triangle_quality_independent(verts_f64: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Independently compute area, min edge length, aspect ratio L_max^2/(2A), and min interior angle (deg).

    Parameters
    ----------
    verts_f64:
        Array of shape ``(N, 3, 3)`` in float64.

    Returns
    -------
    areas, min_edge_len, aspect_ratio, min_angle_deg
    """
    n = len(verts_f64)
    if n == 0:
        empty = np.empty((0,), dtype=np.float64)
        return empty, empty, empty, empty

    v0 = verts_f64[:, 0, :]
    v1 = verts_f64[:, 1, :]
    v2 = verts_f64[:, 2, :]

    e01 = v1 - v0
    e12 = v2 - v1
    e20 = v0 - v2

    l01 = np.linalg.norm(e01, axis=1)
    l12 = np.linalg.norm(e12, axis=1)
    l20 = np.linalg.norm(e20, axis=1)

    cross = np.cross(e01, -e20)
    area2 = np.linalg.norm(cross, axis=1)
    areas = 0.5 * area2

    l_max = np.maximum(np.maximum(l01, l12), l20)
    l_min = np.minimum(np.minimum(l01, l12), l20)

    ar = np.where(area2 > 0.0, (l_max * l_max) / np.where(area2 > 0.0, area2, 1.0), np.inf)

    # Interior angles at v0, v1, v2 from dot products of outgoing edge vectors
    def _angle_deg(a: np.ndarray, b: np.ndarray, la: np.ndarray, lb: np.ndarray) -> np.ndarray:
        denom = la * lb
        valid = denom > 0.0
        cos_v = np.where(valid, np.einsum("ij,ij->i", a, b) / np.where(valid, denom, 1.0), 1.0)
        cos_v = np.clip(cos_v, -1.0, 1.0)
        return np.where(valid, np.degrees(np.arccos(cos_v)), 0.0)

    ang0 = _angle_deg(e01, -e20, l01, l20)
    ang1 = _angle_deg(-e01, e12, l01, l12)
    ang2 = _angle_deg(-e12, e20, l12, l20)
    min_angle = np.minimum(np.minimum(ang0, ang1), ang2)
    return areas, l_min, ar, min_angle


def verify_stl_structure_and_quality(
    stl_path: pathlib.Path,
    *,
    check_name: str = "buildings_stl_structure_and_quality",
    degenerate_area_m2: float = DEFAULT_DEGENERATE_BUILDING_AREA_M2,
    ar_limit: float = DEFAULT_AR_LIMIT,
    min_angle_deg: float = DEFAULT_MIN_ANGLE_DEG,
    normal_dot_min: float = DEFAULT_NORMAL_DOT_MIN,
    normal_len_tol: float = DEFAULT_NORMAL_LEN_TOL,
    enforce_quality_gate: bool = False,
    allow_empty: bool = False,
    chunk_size: int = 500_000,
) -> tuple[CheckResult, BinarySTLData | None]:
    """Independently check binary STL framing, finiteness, normals, degeneracy, and triangle quality."""
    try:
        stl = read_binary_stl(stl_path)
    except (FileNotFoundError, ValueError, OSError) as exc:
        return (
            CheckResult(
                check=check_name,
                category=AssessmentCategory.GEOMETRY_VALIDITY,
                status=VerificationStatus.FAIL,
                coverage=CoverageInfo(tested=0, total=0, sampling=False),
                metrics={"error": str(exc)},
                findings=(str(exc),),
            ),
            None,
        )

    n_tris = stl.n_triangles
    if n_tris == 0:
        if allow_empty:
            return (
                CheckResult(
                    check=check_name,
                    category=AssessmentCategory.GEOMETRY_VALIDITY,
                    status=VerificationStatus.PASS,
                    coverage=CoverageInfo(tested=0, total=0, sampling=False),
                    metrics={"triangles": 0, "file_bytes": stl.file_bytes, "empty_allowed": True},
                    findings=("Binary STL contains zero triangles (explicitly permitted for zero-retained pure-roughness output).",),
                ),
                stl,
            )
        return (
            CheckResult(
                check=check_name,
                category=AssessmentCategory.GEOMETRY_VALIDITY,
                status=VerificationStatus.FAIL,
                coverage=CoverageInfo(tested=0, total=0, sampling=False),
                metrics={"triangles": 0, "file_bytes": stl.file_bytes},
                findings=("Binary STL contains zero triangles.",),
            ),
            stl,
        )

    n_nan = 0
    n_degen = 0
    n_bad_normal = 0
    n_ar_gt = 0
    n_ang_lt = 0
    n_bad_q_union = 0
    max_ar = 0.0
    min_ang = 180.0
    min_edge = float("inf")
    min_area = float("inf")
    bbox_min = np.array([np.inf, np.inf, np.inf], dtype=np.float64)
    bbox_max = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float64)

    for st in range(0, n_tris, chunk_size):
        ed = min(n_tris, st + chunk_size)
        verts = np.asarray(stl.records[st:ed]["vertices"], dtype=np.float64)
        nrms = np.asarray(stl.records[st:ed]["normal"], dtype=np.float64)

        finite_v = np.isfinite(verts).all(axis=(1, 2))
        finite_n = np.isfinite(nrms).all(axis=1)
        finite_row = finite_v & finite_n
        n_nan += int(np.sum(~finite_row))

        if np.any(finite_v):
            fv = verts[finite_v].reshape(-1, 3)
            bbox_min = np.minimum(bbox_min, fv.min(axis=0))
            bbox_max = np.maximum(bbox_max, fv.max(axis=0))

        areas, l_min, ar, ang_min = compute_triangle_quality_independent(verts)
        valid_areas = np.where(finite_row, areas, 0.0)
        n_degen += int(np.sum(valid_areas <= degenerate_area_m2))
        if np.any(finite_row):
            min_area = min(min_area, float(areas[finite_row].min()))
            min_edge = min(min_edge, float(l_min[finite_row].min()))
            max_ar = max(max_ar, float(ar[finite_row].max()))
            min_ang = min(min_ang, float(ang_min[finite_row].min()))

        m_ar = finite_row & (ar > ar_limit)
        m_ag = finite_row & (ang_min < min_angle_deg)
        n_ar_gt += int(np.sum(m_ar))
        n_ang_lt += int(np.sum(m_ag))
        n_bad_q_union += int(np.sum(m_ar | m_ag))

        e01 = verts[:, 1, :] - verts[:, 0, :]
        e02 = verts[:, 2, :] - verts[:, 0, :]
        cross = np.cross(e01, e02)
        area2 = np.linalg.norm(cross, axis=1)
        unit_geom = cross / np.where(area2[:, None] > 0.0, area2[:, None], 1.0)
        dot = np.einsum("ij,ij->i", unit_geom, nrms)
        nlen = np.linalg.norm(nrms, axis=1)
        bad_n = (~finite_row) | (area2 <= 0.0) | (dot < normal_dot_min) | (np.abs(nlen - 1.0) > normal_len_tol)
        n_bad_normal += int(np.sum(bad_n))

    findings: list[str] = []
    if n_nan > 0:
        findings.append(f"Found {n_nan} triangles with NaN or Inf coordinates/normals.")
    if n_degen > 0:
        findings.append(f"Found {n_degen} degenerate triangles (area <= {degenerate_area_m2} m^2).")
    if n_bad_normal > 0:
        findings.append(f"Found {n_bad_normal} triangles with mismatched or non-unit stored normals.")
    if enforce_quality_gate and n_bad_q_union > 0:
        findings.append(
            f"Found {n_bad_q_union} triangles violating quality thresholds "
            f"(AR > {ar_limit} or min_angle < {min_angle_deg} deg)."
        )

    passed = (
        n_nan == 0
        and n_degen == 0
        and n_bad_normal == 0
        and (not enforce_quality_gate or n_bad_q_union == 0)
    )
    return (
        CheckResult(
            check=check_name,
            category=AssessmentCategory.GEOMETRY_VALIDITY,
            status=VerificationStatus.PASS if passed else VerificationStatus.FAIL,
            coverage=CoverageInfo(tested=n_tris, total=n_tris, sampling=False),
            metrics={
                "header": stl.header,
                "file_bytes": stl.file_bytes,
                "triangles": n_tris,
                "nan_or_inf_triangles": n_nan,
                "degenerate_triangles": n_degen,
                "bad_stored_normals": n_bad_normal,
                "ar_gt_limit_tris": n_ar_gt,
                "min_angle_lt_limit_tris": n_ang_lt,
                "bad_quality_union_tris": n_bad_q_union,
                "max_ar": None if not np.isfinite(max_ar) else round(max_ar, 4),
                "min_angle_deg": round(min_ang, 4),
                "min_edge_len_m": round(min_edge, 6) if np.isfinite(min_edge) else None,
                "min_area_m2": float(min_area) if np.isfinite(min_area) else None,
                "bbox_min_m": [round(float(x), 4) for x in bbox_min] if np.all(np.isfinite(bbox_min)) else None,
                "bbox_max_m": [round(float(x), 4) for x in bbox_max] if np.all(np.isfinite(bbox_max)) else None,
            },
            tolerances={
                "degenerate_area_m2": degenerate_area_m2,
                "ar_limit": ar_limit,
                "min_angle_deg": min_angle_deg,
                "normal_dot_min": normal_dot_min,
                "normal_len_tol": normal_len_tol,
            },
            findings=tuple(findings),
        ),
        stl,
    )
