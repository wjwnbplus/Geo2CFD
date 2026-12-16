"""Optional compatibility exporter: Named ASCII STL with 9-digit float32 precision (§2.4).

Note on patch semantics (Astra audit §2.4):
  Splitting a closed building shell into named semantic patches (``roof``, ``facade``,
  ``foundation_bottom``, ``soffit``) creates individually OPEN solid blocks whose union
  remains closed. Moreover, ``facade`` includes buried wall portions beneath terrain and
  must NOT be used directly as exposed above-ground thermal heat-transfer area.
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
    out_ascii_stl.parent.mkdir(parents=True, exist_ok=True)

    with stl_path.open("rb") as f:
        _ = f.read(STL_HEADER_BYTES)
        n_tris = int(struct.unpack("<I", f.read(4))[0])

    recs = np.memmap(stl_path, dtype=STL_DTYPE, mode="r", offset=STL_PREFIX_BYTES, shape=(n_tris,))
    roles = np.frombuffer(roles_path.read_bytes(), dtype=np.uint8) if (split_by_role and roles_path.exists()) else None
    if roles is not None and len(roles) != n_tris:
        raise ValueError(f"Role sidecar length ({len(roles)}) != triangle count ({n_tris}).")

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

    return counts
