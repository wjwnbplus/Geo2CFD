"""Original permissively-licensed synthetic fixtures for Geo2CFD R1+ adversarial tests.

All geometries are analytically generated in pure NumPy/Python for deterministic unit tests.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import struct
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from shapely.geometry import Polygon

from geo2cfd.constants import (
    CANONICAL_FILES,
    GEOMETRY_CONTRACT_EMBEDDED_SOLIDS,
    ROLE_FACADE,
    ROLE_FOUNDATION_BOTTOM,
    ROLE_ROOF,
    ROLE_SOFFIT,
    STL_DTYPE,
)


def make_quad_tris(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    p3: tuple[float, float, float],
) -> np.ndarray:
    """Split a CCW quad (p0, p1, p2, p3) into 2 triangles with outward normal (p1-p0)x(p2-p0)."""
    return np.array(
        [
            [p0, p1, p2],
            [p0, p2, p3],
        ],
        dtype=np.float64,
    )


def make_prism_mesh(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    z0: float,
    z1: float,
    *,
    bottom_role: int = int(ROLE_FOUNDATION_BOTTOM),
) -> tuple[np.ndarray, np.ndarray]:
    """Build an exact closed, outward-oriented 12-triangle rectangular prism + roles."""
    b00 = (x0, y0, z0)
    b10 = (x1, y0, z0)
    b11 = (x1, y1, z0)
    b01 = (x0, y1, z0)
    t00 = (x0, y0, z1)
    t10 = (x1, y0, z1)
    t11 = (x1, y1, z1)
    t01 = (x0, y1, z1)

    tris = np.concatenate(
        [
            make_quad_tris(b00, b01, b11, b10),  # bottom (-z)
            make_quad_tris(t00, t10, t11, t01),  # top (+z)
            make_quad_tris(b00, b10, t10, t00),  # south (-y)
            make_quad_tris(b10, b11, t11, t10),  # east (+x)
            make_quad_tris(b11, b01, t01, t11),  # north (+y)
            make_quad_tris(b01, b00, t00, t01),  # west (-x)
        ],
        axis=0,
    )
    roles = np.array(
        [bottom_role, bottom_role]
        + [int(ROLE_ROOF), int(ROLE_ROOF)]
        + [int(ROLE_FACADE)] * 8,
        dtype=np.uint8,
    )
    return tris, roles


def make_courtyard_prism_mesh(
    ox0: float,
    oy0: float,
    ox1: float,
    oy1: float,
    ix0: float,
    iy0: float,
    ix1: float,
    iy1: float,
    z0: float,
    z1: float,
    *,
    bottom_role: int = int(ROLE_FOUNDATION_BOTTOM),
) -> tuple[np.ndarray, np.ndarray]:
    """Build an exact closed watertight hollow-courtyard prism (4 mitered strip quads per cap)."""
    # Outer ring CCW: o0=(ox0,oy0), o1=(ox1,oy0), o2=(ox1,oy1), o3=(ox0,oy1)
    # Inner ring CCW: i0=(ix0,iy0), i1=(ix1,iy0), i2=(ix1,iy1), i3=(ix0,iy1)
    outer = [(ox0, oy0), (ox1, oy0), (ox1, oy1), (ox0, oy1)]
    inner = [(ix0, iy0), (ix1, iy0), (ix1, iy1), (ix0, iy1)]

    tris_list: list[np.ndarray] = []
    roles_list: list[int] = []

    for k in range(4):
        kn = (k + 1) % 4
        oa, ob = outer[k], outer[kn]
        ia, ib = inner[k], inner[kn]

        # Top annulus trapezoid (+z): oa -> ob -> ib -> ia
        tris_list.append(
            make_quad_tris((oa[0], oa[1], z1), (ob[0], ob[1], z1), (ib[0], ib[1], z1), (ia[0], ia[1], z1))
        )
        roles_list.extend([int(ROLE_ROOF), int(ROLE_ROOF)])

        # Bottom annulus trapezoid (-z): oa -> ia -> ib -> ob
        tris_list.append(
            make_quad_tris((oa[0], oa[1], z0), (ia[0], ia[1], z0), (ib[0], ib[1], z0), (ob[0], ob[1], z0))
        )
        roles_list.extend([bottom_role, bottom_role])

        # Outer wall (outward normal): oa(z0) -> ob(z0) -> ob(z1) -> oa(z1)
        tris_list.append(
            make_quad_tris((oa[0], oa[1], z0), (ob[0], ob[1], z0), (ob[0], ob[1], z1), (oa[0], oa[1], z1))
        )
        roles_list.extend([int(ROLE_FACADE), int(ROLE_FACADE)])

        # Inner courtyard wall (inward into hole = reversed): ib(z0) -> ia(z0) -> ia(z1) -> ib(z1)
        tris_list.append(
            make_quad_tris((ib[0], ib[1], z0), (ia[0], ia[1], z0), (ia[0], ia[1], z1), (ib[0], ib[1], z1))
        )
        roles_list.extend([int(ROLE_FACADE), int(ROLE_FACADE)])

    return np.concatenate(tris_list, axis=0), np.asarray(roles_list, dtype=np.uint8)


def make_stepped_tower_mesh(
    ox0: float,
    oy0: float,
    ox1: float,
    oy1: float,
    ix0: float,
    iy0: float,
    ix1: float,
    iy1: float,
    z0: float,
    z_podium: float,
    z_tower: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a watertight single-shell stepped tower (podium + central tower, ZERO internal faces)."""
    outer = [(ox0, oy0), (ox1, oy0), (ox1, oy1), (ox0, oy1)]
    inner = [(ix0, iy0), (ix1, iy0), (ix1, iy1), (ix0, iy1)]

    tris_list: list[np.ndarray] = []
    roles_list: list[int] = []

    # 1. Podium bottom cap (outer annulus + inner square, sharing inner edges cleanly so 0 T-junctions)
    for k in range(4):
        kn = (k + 1) % 4
        oa, ob = outer[k], outer[kn]
        ia, ib = inner[k], inner[kn]
        # Bottom annulus (-z)
        tris_list.append(
            make_quad_tris((oa[0], oa[1], z0), (ia[0], ia[1], z0), (ib[0], ib[1], z0), (ob[0], ob[1], z0))
        )
        roles_list.extend([int(ROLE_FOUNDATION_BOTTOM), int(ROLE_FOUNDATION_BOTTOM)])

        # Podium outer walls
        tris_list.append(
            make_quad_tris((oa[0], oa[1], z0), (ob[0], ob[1], z0), (ob[0], ob[1], z_podium), (oa[0], oa[1], z_podium))
        )
        roles_list.extend([int(ROLE_FACADE), int(ROLE_FACADE)])

        # Podium roof annulus (+z)
        tris_list.append(
            make_quad_tris(
                (oa[0], oa[1], z_podium),
                (ob[0], ob[1], z_podium),
                (ib[0], ib[1], z_podium),
                (ia[0], ia[1], z_podium),
            )
        )
        roles_list.extend([int(ROLE_ROOF), int(ROLE_ROOF)])

        # Upper tower walls (from z_podium to z_tower along inner ring)
        tris_list.append(
            make_quad_tris(
                (ia[0], ia[1], z_podium),
                (ib[0], ib[1], z_podium),
                (ib[0], ib[1], z_tower),
                (ia[0], ia[1], z_tower),
            )
        )
        roles_list.extend([int(ROLE_FACADE), int(ROLE_FACADE)])

    # Inner bottom square (-z)
    tris_list.append(
        make_quad_tris((ix0, iy0, z0), (ix0, iy1, z0), (ix1, iy1, z0), (ix1, iy0, z0))
    )
    roles_list.extend([int(ROLE_FOUNDATION_BOTTOM), int(ROLE_FOUNDATION_BOTTOM)])

    # Tower top roof (+z)
    tris_list.append(
        make_quad_tris((ix0, iy0, z_tower), (ix1, iy0, z_tower), (ix1, iy1, z_tower), (ix0, iy1, z_tower))
    )
    roles_list.extend([int(ROLE_ROOF), int(ROLE_ROOF)])

    return np.concatenate(tris_list, axis=0), np.asarray(roles_list, dtype=np.uint8)


def write_binary_stl(
    tris_verts: np.ndarray,
    out_path: pathlib.Path,
    *,
    header: str = "geo2cfd synthetic test",
    custom_normals: np.ndarray | None = None,
) -> tuple[np.ndarray, str]:
    """Write little-endian binary STL with computed unit normals; return (records, sha256)."""
    verts = np.asarray(tris_verts, dtype=np.float32)
    n = len(verts)
    recs = np.zeros((n,), dtype=STL_DTYPE)
    if n > 0:
        v64 = verts.astype(np.float64)
        if custom_normals is None:
            cross = np.cross(v64[:, 1, :] - v64[:, 0, :], v64[:, 2, :] - v64[:, 0, :])
            norm = np.linalg.norm(cross, axis=1, keepdims=True)
            unit = np.where(norm > 0.0, cross / np.where(norm > 0.0, norm, 1.0), 0.0)
            recs["normal"] = unit.astype(np.float32)
        else:
            recs["normal"] = np.asarray(custom_normals, dtype=np.float32)
        recs["vertices"] = np.where(verts == 0.0, np.float32(0.0), verts)
        recs["attr"] = 0

    hdr_bytes = header.encode("ascii", errors="replace")[:80].ljust(80, b" ")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(hdr_bytes)
        f.write(struct.pack("<I", n))
        f.write(recs.tobytes())
    sha = hashlib.sha256(recs.tobytes()).hexdigest()
    return recs, sha


def make_terrain_grid_stl(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    z_grid: np.ndarray,
    out_path: pathlib.Path,
    *,
    diagonal: str = "main",
    header: str = "geo2cfd synthetic terrain",
) -> int:
    """Write an upward-oriented regular-grid binary terrain.stl with selectable diagonal."""
    xf = np.asarray(x_arr, dtype=np.float32)
    yf = np.asarray(y_arr, dtype=np.float32)
    zf = np.asarray(z_grid, dtype=np.float32)
    XX, YY = np.meshgrid(xf, yf)

    p00 = np.stack([XX[:-1, :-1], YY[:-1, :-1], zf[:-1, :-1]], axis=-1).reshape(-1, 3)
    p10 = np.stack([XX[:-1, 1:], YY[:-1, 1:], zf[:-1, 1:]], axis=-1).reshape(-1, 3)
    p11 = np.stack([XX[1:, 1:], YY[1:, 1:], zf[1:, 1:]], axis=-1).reshape(-1, 3)
    p01 = np.stack([XX[1:, :-1], YY[1:, :-1], zf[1:, :-1]], axis=-1).reshape(-1, 3)

    if diagonal == "main":
        # Diagonal from p00 to p11
        verts = np.concatenate([np.stack([p00, p10, p11], axis=1), np.stack([p00, p11, p01], axis=1)], axis=0)
    elif diagonal == "alt":
        # Alternate diagonal from p10 to p01
        verts = np.concatenate([np.stack([p00, p10, p01], axis=1), np.stack([p10, p11, p01], axis=1)], axis=0)
    else:
        raise ValueError(f"Unknown diagonal={diagonal!r}")

    write_binary_stl(verts, out_path, header=header)
    return int(len(verts))


def write_obj_segments(
    segments: list[tuple[tuple[float, float, float], tuple[float, float, float]]],
    out_path: pathlib.Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = ["# Geo2CFD synthetic above-ground feature lines"]
    v_idx = 1
    edges: list[tuple[int, int]] = []
    for p0, p1 in segments:
        lines.append(f"v {p0[0]:.6f} {p0[1]:.6f} {p0[2]:.6f}")
        lines.append(f"v {p1[0]:.6f} {p1[1]:.6f} {p1[2]:.6f}")
        edges.append((v_idx, v_idx + 1))
        v_idx += 2
    for a, b in edges:
        lines.append(f"l {a} {b}")
    out_path.write_text("\n".join(lines) + "\n", encoding="ascii")


def write_canonical_artifact_dir(
    out_dir: pathlib.Path,
    *,
    groups: list[dict[str, Any]],
    terrain_x: np.ndarray,
    terrain_y: np.ndarray,
    terrain_z: np.ndarray,
    terrain_diagonal: str = "main",
    features: list[tuple[tuple[float, float, float], tuple[float, float, float]]] | None = None,
    manifest_overrides: dict[str, Any] | None = None,
) -> pathlib.Path:
    """Write a complete valid canonical Geo2CFD artifact directory for end-to-end verify tests.

    Each item in ``groups`` expects:
      ``group_id``, ``tris`` (N,3,3), ``roles`` (N,), ``expected_volume_m3``,
      ``ground_reference_m``, ``embedding_target_m``, ``z_bot_m``, ``footprint_poly`` (Shapely Polygon),
      optional ``has_elevated_soffit``, ``planar_evidence``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    n_terrain_tris = make_terrain_grid_stl(
        terrain_x,
        terrain_y,
        terrain_z,
        out_dir / CANONICAL_FILES["terrain_stl"],
        diagonal=terrain_diagonal,
    )

    all_tris = np.concatenate([g["tris"] for g in groups], axis=0)
    all_roles = np.concatenate([g["roles"] for g in groups], axis=0).astype(np.uint8)
    recs, _ = write_binary_stl(all_tris, out_dir / CANONICAL_FILES["buildings_stl"])
    (out_dir / CANONICAL_FILES["buildings_roles"]).write_bytes(all_roles.tobytes())

    rows: list[dict[str, Any]] = []
    offset = 0
    for g in groups:
        cnt = int(len(g["tris"]))
        slice_recs = recs[offset : offset + cnt]
        sha = hashlib.sha256(np.ascontiguousarray(slice_recs).tobytes()).hexdigest()
        fp: Polygon | None = g.get("footprint_poly")
        planar = g.get("planar_evidence")
        v = slice_recs["vertices"].astype(np.float64)
        edges = np.roll(v, -1, axis=1) - v
        lengths = np.linalg.norm(edges, axis=2)
        twice_area = np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1)
        ar = lengths.max(axis=1)**2 / twice_area
        opposite = np.roll(edges, 1, axis=1)
        angles = np.degrees(np.arctan2(twice_area[:, None], -(edges * opposite).sum(axis=2)))
        rows.append(
            {
                "group_id": str(g["group_id"]),
                "triangle_start": offset,
                "triangle_count": cnt,
                "triangle_sha256": sha,
                "role_start": offset,
                "role_count": cnt,
                "member_count": int(g.get("member_count", 1)),
                "expected_volume_m3": float(g["expected_volume_m3"]),
                "signed_volume_m3": float(g["expected_volume_m3"]),
                "z_top_m": float(v[:, :, 2].max()),
                "tall_height_supported": True,
                "n_bad_quality_tris": int(((ar > 200) | (angles.min(axis=1) < 1)).sum()),
                "max_ar": float(ar.max()),
                "min_angle_deg": float(angles.min()),
                "ground_reference_m": float(g.get("ground_reference_m", 0.0)),
                "embedding_target_m": float(g.get("embedding_target_m", 4.0)),
                "geometry_policy": str(g.get("geometry_policy", "urban_explicit")),
                "z_bot_m": float(g["z_bot_m"]),
                "has_elevated_soffit": bool(g.get("has_elevated_soffit", False)),
                "footprint_wkb": fp.wkb if fp is not None else b"",
                "planar_evidence_json": json.dumps(planar) if planar is not None else "",
            }
        )
        offset += cnt

    pq.write_table(pa.Table.from_pylist(rows), out_dir / CANONICAL_FILES["buildings_catalog"])

    member_rows = [
        {
            "group_id": str(g["group_id"]),
            "src_id": str(g["group_id"]),
            "parent_id": "",
            "source": "synthetic",
            "height_origin_source": "synthetic",
            "source_version": 1,
            "raw_height_str": "",
            "height_parse_status": "valid",
            "height_m": 20.0,
            "min_height_m": 0.0,
            "raw_min_height_m": 0.0,
            "is_part": False,
            "height_source_tier": "Tier2_explicit_height",
            "height_source_detail": "explicit:synthetic",
            "height_plausibility_flagged": False,
            "donor_count_effective": 0.0,
            "donor_q10_m": None,
            "donor_q90_m": None,
            "source_lineage_json": "[]",
        }
        for g in groups
    ]
    pq.write_table(pa.Table.from_pylist(member_rows), out_dir / CANONICAL_FILES["building_members"])
    empty_changes_schema = pa.schema(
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
    pq.write_table(
        pa.Table.from_arrays([pa.array([], type=f.type) for f in empty_changes_schema], schema=empty_changes_schema),
        out_dir / CANONICAL_FILES["geometry_changes"],
    )

    if features is not None:
        write_obj_segments(features, out_dir / CANONICAL_FILES["features_obj"])

    artifact_hashes: dict[str, str] = {}
    for k in (
        "buildings_stl",
        "buildings_roles",
        "buildings_catalog",
        "building_members",
        "geometry_changes",
        "terrain_stl",
        "features_obj",
    ):
        fp_art = out_dir / CANONICAL_FILES[k]
        if fp_art.exists():
            artifact_hashes[fp_art.name] = hashlib.sha256(fp_art.read_bytes()).hexdigest()

    manifest: dict[str, Any] = {
        "schema_version": "0.1.4",
        "geometry_contract": GEOMETRY_CONTRACT_EMBEDDED_SOLIDS,
        "length_unit": "m",
        "buildings": {
            "closed": True,
            "oriented": True,
            "groups": len(groups),
            "members": len(member_rows),
            "triangles": int(len(all_tris)),
            "geometry_changes_count": 0,
        },
        "terrain": {
            "mode": "flat",
            "suitability": "flat_idealized",
            "closed": False,
            "boundary_loops": 1,
            "normal_direction": "up",
            "triangles": int(n_terrain_tris),
        },
        "assembly": {
            "intentional_intersections": True,
            "conformal": False,
            "closed_fluid_domain": False,
        },
        "embedding": {
            "requested_depth_m": 4.0,
            "min_acceptable_depth_m": 2.5,
        },
        "features": {
            "present": features is not None,
            "segments": len(features) if features is not None else 0,
        },
        "source_integrity": {
            "incomplete_relations_total": 0,
            "incomplete_relations_in_domain": 0,
            "incomplete_relations": [],
        },
        "artifacts_sha256": artifact_hashes,
    }
    if manifest_overrides:
        for k, v in manifest_overrides.items():
            if isinstance(v, dict) and isinstance(manifest.get(k), dict):
                manifest[k].update(v)
            else:
                manifest[k] = v

    (out_dir / CANONICAL_FILES["manifest"]).write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return out_dir
