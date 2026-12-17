"""Optional compatibility exporter: Named ASCII STL with 9-digit float32 precision.

Note on patch semantics:
  Splitting a closed building shell into named semantic patches (``roof``, ``facade``,
  ``foundation_bottom``, ``soffit``) creates individually open solid blocks whose union
  remains closed. Moreover, ``facade`` includes buried wall portions beneath terrain and
  must not be used directly as exposed above-ground thermal heat-transfer area.
"""
from __future__ import annotations

import pathlib
import struct

import numpy as np

from geo2cfd.constants import (
    CANONICAL_FILES,
    ROLE_NAMES,
    STL_DTYPE,
    STL_HEADER_BYTES,
    STL_PREFIX_BYTES,
    VALID_ROLE_VALUES,
)


def export_named_ascii_stl(
    canonical_dir: pathlib.Path,
    out_ascii_stl: pathlib.Path,
    *,
    split_by_role: bool = True,
) -> dict[str, int]:
    """Export canonical ``buildings.stl`` + ``buildings.roles.uint8`` to 9-significant-digit named ASCII STL."""
    canonical_dir = pathlib.Path(canonical_dir)
    stl_path = canonical_dir / CANONICAL_FILES["buildings_stl"]
    roles_path = canonical_dir / CANONICAL_FILES["buildings_roles"]
    out_ascii_stl = pathlib.Path(out_ascii_stl)
    if out_ascii_stl.resolve() == stl_path.resolve():
        raise ValueError(
            f"Refusing to overwrite input binary STL in place: {out_ascii_stl.resolve()}."
        )
    out_ascii_stl.parent.mkdir(parents=True, exist_ok=True)

    file_size = stl_path.stat().st_size
    if file_size < STL_PREFIX_BYTES:
        raise ValueError(f"Binary STL {stl_path.name} is truncated ({file_size} < {STL_PREFIX_BYTES} bytes).")

    with stl_path.open("rb") as f:
        _ = f.read(STL_HEADER_BYTES)
        n_tris = int(struct.unpack("<I", f.read(4))[0])

    expected_size = STL_PREFIX_BYTES + n_tris * int(STL_DTYPE.itemsize)
    if file_size != expected_size:
        raise ValueError(
            f"Binary STL {stl_path.name} size mismatch: actual={file_size} bytes, "
            f"expected={expected_size} bytes for {n_tris} triangles."
        )

    roles: np.ndarray | None = None
    if split_by_role:
        if not roles_path.exists():
            raise FileNotFoundError(
                f"Semantic ASCII STL export (split_by_role=True) requires {roles_path.name}, which is missing."
            )
        roles = np.frombuffer(roles_path.read_bytes(), dtype=np.uint8)
        if len(roles) != n_tris:
            raise ValueError(f"Role sidecar length ({len(roles)}) != triangle count ({n_tris}).")
        uniq_roles = {int(x) for x in np.unique(roles)}
        invalid_roles = sorted(uniq_roles - VALID_ROLE_VALUES)
        if invalid_roles:
            raise ValueError(
                f"Role sidecar contains unknown role byte(s) {invalid_roles}; "
                f"valid values are {sorted(VALID_ROLE_VALUES)}. Refusing to drop triangles."
            )

    recs = np.memmap(stl_path, dtype=STL_DTYPE, mode="r", offset=STL_PREFIX_BYTES, shape=(n_tris,))

    counts: dict[str, int] = {}
    try:
        with out_ascii_stl.open("w", encoding="ascii") as out:
            if roles is not None:
                for role_code, role_name in ROLE_NAMES.items():
                    idxs = np.nonzero(roles == np.uint8(role_code))[0]
                    if len(idxs) == 0:
                        continue
                    counts[role_name] = int(len(idxs))
                    out.write(f"solid buildings_{role_name}\n")
                    for idx in idxs:
                        r = recs[int(idx)]
                        nx, ny, nz = r["normal"]
                        v = r["vertices"]
                        out.write(f"  facet normal {nx:.9g} {ny:.9g} {nz:.9g}\n")
                        out.write("    outer loop\n")
                        out.write(f"      vertex {v[0,0]:.9g} {v[0,1]:.9g} {v[0,2]:.9g}\n")
                        out.write(f"      vertex {v[1,0]:.9g} {v[1,1]:.9g} {v[1,2]:.9g}\n")
                        out.write(f"      vertex {v[2,0]:.9g} {v[2,1]:.9g} {v[2,2]:.9g}\n")
                        out.write("    endloop\n")
                        out.write("  endfacet\n")
                    out.write(f"endsolid buildings_{role_name}\n")
            else:
                counts["buildings"] = n_tris
                out.write("solid buildings\n")
                for idx in range(n_tris):
                    r = recs[idx]
                    nx, ny, nz = r["normal"]
                    v = r["vertices"]
                    out.write(f"  facet normal {nx:.9g} {ny:.9g} {nz:.9g}\n")
                    out.write("    outer loop\n")
                    out.write(f"      vertex {v[0,0]:.9g} {v[0,1]:.9g} {v[0,2]:.9g}\n")
                    out.write(f"      vertex {v[1,0]:.9g} {v[1,1]:.9g} {v[1,2]:.9g}\n")
                    out.write(f"      vertex {v[2,0]:.9g} {v[2,1]:.9g} {v[2,2]:.9g}\n")
                    out.write("    endloop\n")
                    out.write("  endfacet\n")
                out.write("endsolid buildings\n")
    finally:
        mm = getattr(recs, "_mmap", None)
        if mm is not None:
            mm.close()

    exported_total = sum(counts.values())
    if exported_total != n_tris:
        raise RuntimeError(
            f"ASCII STL export triangle count conservation violated: exported {exported_total} != input {n_tris}."
        )
    return counts
