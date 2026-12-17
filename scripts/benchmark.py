#!/usr/bin/env python3
"""Separate build and independent-verify throughput & peak-RSS benchmark for Geo2CFD v0.1.0.

Measures uninstrumented wall-clock runtime, throughput (groups/s, triangles/s), and exact
OS-level peak RSS in isolated subprocesses separately for `build` and `verify --full`
(Astra audit §5.3 & §10.3 — zero tracemalloc slowdown).
"""
from __future__ import annotations

import ctypes
import json
import os
import pathlib
import platform
import subprocess
import sys
import time

import numpy as np
import pyproj
import shapely

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _get_peak_rss_bytes() -> int:
    if os.name == "nt":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        handle = k32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return int(counters.PeakWorkingSetSize)
        return 0
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KiB, macOS reports bytes
    return int(rss * 1024) if sys.platform.startswith("linux") else int(rss)


def _run_phase_subprocess(phase: str, yaml_rel: str) -> dict:
    cmd = [sys.executable, str(pathlib.Path(__file__).resolve()), "--phase", phase, "--yaml", yaml_rel]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("BENCH_JSON:"):
            return json.loads(line[len("BENCH_JSON:") :])
    raise RuntimeError(f"Missing BENCH_JSON output for {phase} {yaml_rel}:\n{proc.stdout}\n{proc.stderr}")


def _exec_phase(phase: str, yaml_rel: str) -> None:
    from geo2cfd.config import ProjectConfig
    from geo2cfd.contracts.audit import AssessmentCategory, VerificationLevel
    from geo2cfd.pipeline import build_project
    from geo2cfd.verify import verify_artifact_directory

    cfg = ProjectConfig.from_yaml(REPO_ROOT / yaml_rel)
    if phase == "build":
        t0 = time.perf_counter()
        res = build_project(cfg, offline=True)
        dt = time.perf_counter() - t0
        rss_mib = _get_peak_rss_bytes() / 1048576.0
        out = {
            "profile": cfg.profile.value,
            "groups_built": res.groups_built,
            "groups_quarantined": res.groups_quarantined,
            "total_triangles": res.total_triangles,
            "elapsed_s": round(dt, 3),
            "groups_per_s": round(res.groups_built / max(dt, 1e-6), 1),
            "triangles_per_s": round(res.total_triangles / max(dt, 1e-6), 1),
            "peak_rss_MiB": round(rss_mib, 1),
        }
    elif phase == "verify":
        out_dir = cfg.resolve_path(cfg.output_dir) or (cfg.base_dir / "output")
        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        n_tris = int(manifest["buildings"]["triangles"])
        t0 = time.perf_counter()
        rep = verify_artifact_directory(
            out_dir,
            level=VerificationLevel.FULL,
            check_trimesh=(n_tris <= 80_000),
            max_self_intersection_tris=1_000_000,
        )
        dt = time.perf_counter() - t0
        rss_mib = _get_peak_rss_bytes() / 1048576.0
        out = {
            "elapsed_s": round(dt, 3),
            "triangles_per_s": round(n_tris / max(dt, 1e-6), 1),
            "peak_rss_MiB": round(rss_mib, 1),
            "overall_acceptance": rep.overall_acceptance.value,
            "geometry_validity": rep.assessments[AssessmentCategory.GEOMETRY_VALIDITY].value,
            "terrain_suitability": rep.assessments[AssessmentCategory.TERRAIN_SUITABILITY].value,
        }
    else:
        raise ValueError(f"Unknown phase={phase!r}")
    print("BENCH_JSON:" + json.dumps(out), flush=True)


def main() -> None:
    if "--phase" in sys.argv:
        p_idx = sys.argv.index("--phase")
        y_idx = sys.argv.index("--yaml")
        _exec_phase(sys.argv[p_idx + 1], sys.argv[y_idx + 1])
        return

    targets = [
        ("futian_cbd_public", "examples/futian_cbd_public/project.yaml"),
        ("manhattan_midtown", "examples/manhattan_midtown/project.yaml"),
        ("hongkong_central_admiralty", "examples/hongkong_central_admiralty/project.yaml"),
        ("regional_15km_experimental", "examples/regional_15km_experimental/project.yaml"),
    ]
    rows = []
    for name, rel in targets:
        yp = REPO_ROOT / rel
        if not (yp.parent / "inputs.lock.json").exists():
            continue
        b_res = _run_phase_subprocess("build", rel)
        v_res = _run_phase_subprocess("verify", rel)
        row = {
            "name": name,
            "profile": b_res["profile"],
            "groups_built": b_res["groups_built"],
            "groups_quarantined": b_res["groups_quarantined"],
            "total_triangles": b_res["total_triangles"],
            "build": {k: b_res[k] for k in ("elapsed_s", "groups_per_s", "triangles_per_s", "peak_rss_MiB")},
            "verify_full": v_res,
        }
        rows.append(row)
        print(
            f"{name}: build={b_res['elapsed_s']}s ({b_res['peak_rss_MiB']} MiB RSS) | "
            f"verify={v_res['elapsed_s']}s ({v_res['peak_rss_MiB']} MiB RSS) | "
            f"geom={v_res['geometry_validity']} terrain={v_res['terrain_suitability']}",
            flush=True,
        )

    payload = {
        "schema_version": "0.1.1",
        "environment": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "shapely": shapely.__version__,
            "geos": shapely.geos_version_string,
            "pyproj": pyproj.__version__,
            "proj": pyproj.proj_version_str,
        },
        "benchmarks": rows,
    }
    out_p = REPO_ROOT / "docs" / "showcases" / "benchmarks_v0_1_1.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Wrote benchmarks:", out_p)


if __name__ == "__main__":
    main()
