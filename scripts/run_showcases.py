#!/usr/bin/env python3
"""Run Geo2CFD v0.1.0 real-world showcases: fetch -> build --offline -> verify --full -> render PNGs."""
from __future__ import annotations

import json
import pathlib
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import pyarrow.parquet as pq
from shapely import from_wkb

from geo2cfd.config import ProjectConfig
from geo2cfd.constants import CANONICAL_FILES, ROLE_FACADE, ROLE_ROOF, ROLE_SOFFIT
from geo2cfd.contracts.audit import AssessmentCategory, VerificationLevel
from geo2cfd.contracts.domain import Extent2D
from geo2cfd.fetch import fetch_project_inputs
from geo2cfd.pipeline import build_project
from geo2cfd.regional import ProtectionAnchor, RegionalThinningConfig, run_experimental_regional_thinning
from geo2cfd.terrain import build_flat_terrain
from geo2cfd.verify import verify_artifact_directory
from geo2cfd.verify.catalog import verify_regional_disjoint_inventory
from geo2cfd.verify.stl import read_binary_stl

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SHOWCASE_DOCS_DIR = REPO_ROOT / "docs" / "showcases"


def render_urban_showcase(
    out_dir: pathlib.Path,
    png_path: pathlib.Path,
    title: str,
    subtitle: str,
    *,
    max_tris_3d: int = 18_000,
) -> None:
    """Create a publication-grade 2-panel (planform height map + 3D isometric mesh) PNG render."""
    with read_binary_stl(out_dir / CANONICAL_FILES["buildings_stl"]) as bstl:
        b_verts = np.asarray(bstl.records["vertices"], dtype=np.float64)
        b_nrms = np.asarray(bstl.records["normal"], dtype=np.float64)
    with read_binary_stl(out_dir / CANONICAL_FILES["terrain_stl"]) as tstl:
        t_verts = np.asarray(tstl.records["vertices"], dtype=np.float64)

    roles = np.frombuffer((out_dir / CANONICAL_FILES["buildings_roles"]).read_bytes(), dtype=np.uint8)
    cat = pq.read_table(out_dir / CANONICAL_FILES["buildings_catalog"]).to_pylist()

    fig = plt.figure(figsize=(14.5, 6.2), dpi=160, facecolor="#0f172a")
    fig.suptitle(title, color="#f8fafc", fontsize=14, fontweight="bold", y=0.97)
    fig.text(0.5, 0.922, subtitle, color="#94a3b8", fontsize=9.5, ha="center")

    # Left panel: Planform building height map + terrain elevation contour
    ax1 = fig.add_subplot(1, 2, 1, facecolor="#111827")
    t_pts = t_verts.reshape(-1, 3)
    t_zmin, t_zmax = float(t_pts[:, 2].min()), float(t_pts[:, 2].max())
    if t_zmax - t_zmin > 0.5:
        xs = np.unique(np.round(t_pts[:, 0], 3))
        ys = np.unique(np.round(t_pts[:, 1], 3))
        if len(xs) > 1 and len(ys) > 1:
            z_img = np.full((len(ys), len(xs)), np.nan)
            ix = np.searchsorted(xs, np.round(t_pts[:, 0], 3))
            iy = np.searchsorted(ys, np.round(t_pts[:, 1], 3))
            valid = (ix < len(xs)) & (iy < len(ys))
            z_img[iy[valid], ix[valid]] = t_pts[valid, 2]
            ax1.imshow(
                z_img,
                origin="lower",
                extent=[xs[0], xs[-1], ys[0], ys[-1]],
                cmap="terrain",
                alpha=0.45,
                aspect="equal",
            )

    heights_agl = [max(float(r["z_top_m"]) - float(r["ground_reference_m"]), 3.0) for r in cat]
    h_max = max(heights_agl) if heights_agl else 50.0
    norm = colors.Normalize(vmin=0.0, vmax=max(60.0, min(h_max, 350.0)))
    cmap = cm.plasma

    for r, h in zip(cat, heights_agl):
        g = from_wkb(r["footprint_wkb"])
        polys = [g] if g.geom_type == "Polygon" else list(g.geoms)
        col = cmap(norm(h))
        for p in polys:
            xy = np.asarray(p.exterior.coords)
            ax1.fill(xy[:, 0], xy[:, 1], facecolor=col, edgecolor="#e2e8f0", linewidth=0.25, alpha=0.92)

    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax1, fraction=0.042, pad=0.02)
    cb.set_label("Building height AGL (m)", color="#e2e8f0", fontsize=9)
    cb.ax.yaxis.set_tick_params(color="#cbd5e1", labelcolor="#cbd5e1", labelsize=8)
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_title("Planform Footprints & Ground Elevation", color="#e2e8f0", fontsize=10.5, pad=8)
    ax1.set_xlabel("Local X (m)", color="#cbd5e1", fontsize=9)
    ax1.set_ylabel("Local Y (m)", color="#cbd5e1", fontsize=9)
    ax1.tick_params(colors="#94a3b8", labelsize=8)
    for sp in ax1.spines.values():
        sp.set_color("#334155")

    # Right panel: 3D isometric shaded mesh (roof + facade + soffit triangles above terrain)
    ax2 = fig.add_subplot(1, 2, 2, projection="3d", facecolor="#0f172a")
    vis_mask = (roles == ROLE_ROOF) | (roles == ROLE_FACADE) | (roles == ROLE_SOFFIT)
    v_vis = b_verts[vis_mask]
    n_vis = b_nrms[vis_mask]
    if len(v_vis) > max_tris_3d:
        # Prioritize tallest roof & facade triangles cleanly for visual clarity
        z_rank = np.argsort(-v_vis[:, :, 2].max(axis=1))[:max_tris_3d]
        v_vis = v_vis[z_rank]
        n_vis = n_vis[z_rank]

    # Simple directional lambertian shading + height color tint
    light = np.array([0.45, -0.55, 0.70])
    light /= np.linalg.norm(light)
    shade = np.clip(0.35 + 0.65 * np.maximum(0.0, np.einsum("ij,j->i", n_vis, light)), 0.25, 1.0)
    z_mean = v_vis[:, :, 2].mean(axis=1) - t_zmin
    base_rgb = cmap(norm(z_mean))[:, :3]
    face_rgba = np.column_stack([base_rgb * shade[:, None], np.ones(len(v_vis))])

    # Light terrain grid backdrop
    t_sub = t_verts[:: max(1, len(t_verts) // 1200)]
    t_col = Poly3DCollection(t_sub, facecolor=(0.18, 0.27, 0.34, 0.65), edgecolor=(0.25, 0.36, 0.45, 0.25), linewidths=0.2)
    ax2.add_collection3d(t_col)

    b_col = Poly3DCollection(v_vis, facecolors=face_rgba, edgecolor="none", linewidths=0.0)
    ax2.add_collection3d(b_col)

    all_b = v_vis.reshape(-1, 3) if len(v_vis) else t_pts
    xmin, xmax = float(all_b[:, 0].min()), float(all_b[:, 0].max())
    ymin, ymax = float(all_b[:, 1].min()), float(all_b[:, 1].max())
    zmin, zmax = min(t_zmin, float(all_b[:, 2].min())), float(all_b[:, 2].max())
    span_xy = max(xmax - xmin, ymax - ymin, 100.0)
    ax2.set_xlim(xmin, xmax)
    ax2.set_ylim(ymin, ymax)
    ax2.set_zlim(zmin, zmin + max(zmax - zmin, 0.25 * span_xy))
    ax2.set_box_aspect((xmax - xmin, ymax - ymin, max(zmax - zmin, 0.25 * span_xy) * 1.15))
    ax2.view_init(elev=30, azim=-52)
    ax2.set_title("3D Watertight Stepped Shells (Isometric)", color="#e2e8f0", fontsize=10.5, pad=6)
    ax2.set_xlabel("X (m)", color="#94a3b8", fontsize=8)
    ax2.set_ylabel("Y (m)", color="#94a3b8", fontsize=8)
    ax2.set_zlabel("Z (m)", color="#94a3b8", fontsize=8)
    ax2.tick_params(colors="#94a3b8", labelsize=7)
    ax2.xaxis.pane.set_facecolor((0.08, 0.12, 0.20, 1.0))
    ax2.yaxis.pane.set_facecolor((0.08, 0.12, 0.20, 1.0))
    ax2.zaxis.pane.set_facecolor((0.06, 0.09, 0.16, 1.0))

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.90])
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def render_regional_showcase(
    full_dir: pathlib.Path,
    reg_dir: pathlib.Path,
    png_path: pathlib.Path,
    title: str,
    subtitle: str,
) -> None:
    """Render 2-panel regional showcase: Explicit vs Removed inventory + 250 m residual z0 map."""
    ret_cat = pq.read_table(reg_dir / "buildings_retained_catalog.parquet").to_pylist()
    rem_cat = pq.read_table(reg_dir / "buildings_removed_catalog.parquet").to_pylist()
    tiles = pq.read_table(reg_dir / "z0_residual_tiles.parquet").to_pylist()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.2), dpi=160, facecolor="#0f172a")
    fig.suptitle(title, color="#f8fafc", fontsize=14, fontweight="bold", y=0.97)
    fig.text(0.5, 0.922, subtitle, color="#94a3b8", fontsize=9.5, ha="center")

    # Left: Explicit retained (cyan/amber) vs Removed (muted slate)
    ax1.set_facecolor("#111827")
    rem_xy = []
    for r in rem_cat:
        g = from_wkb(r["footprint_wkb"])
        c = g.centroid
        rem_xy.append((c.x, c.y))
    ret_xy = []
    for r in ret_cat:
        g = from_wkb(r["footprint_wkb"])
        c = g.centroid
        ret_xy.append((c.x, c.y))

    if rem_xy:
        a = np.asarray(rem_xy)
        ax1.scatter(a[:, 0], a[:, 1], s=1.2, c="#475569", alpha=0.55, label=f"Removed -> residual z0 ({len(rem_xy):,})")
    if ret_xy:
        b = np.asarray(ret_xy)
        ax1.scatter(b[:, 0], b[:, 1], s=2.2, c="#38bdf8", alpha=0.85, label=f"Retained explicit STL ({len(ret_xy):,})")
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_title("Disjoint Explicit / Removed Building Partition", color="#e2e8f0", fontsize=10.5)
    ax1.set_xlabel("Local X (m)", color="#cbd5e1", fontsize=9)
    ax1.set_ylabel("Local Y (m)", color="#cbd5e1", fontsize=9)
    ax1.tick_params(colors="#94a3b8", labelsize=8)
    leg = ax1.legend(loc="upper right", facecolor="#1e293b", edgecolor="#334155", labelcolor="#f1f5f9", fontsize=8.5)
    for sp in ax1.spines.values():
        sp.set_color("#334155")

    # Right: Residual-only Macdonald z0 grid
    ax2.set_facecolor("#111827")
    txs = [int(t["tx_idx"]) for t in tiles]
    tys = [int(t["ty_idx"]) for t in tiles]
    nx, ny = max(txs) + 1, max(tys) + 1
    z0_grid = np.zeros((ny, nx), dtype=np.float64)
    xs_c = np.zeros(nx)
    ys_c = np.zeros(ny)
    for t in tiles:
        tx, ty = int(t["tx_idx"]), int(t["ty_idx"])
        z0_grid[ty, tx] = float(t["z0_macdonald_raw_m"])
        xs_c[tx] = float(t["cx_local_m"])
        ys_c[ty] = float(t["cy_local_m"])

    im = ax2.imshow(
        z0_grid,
        origin="lower",
        extent=[xs_c.min() - 125, xs_c.max() + 125, ys_c.min() - 125, ys_c.max() + 125],
        cmap="inferno",
        vmin=0.0,
        vmax=max(1.5, float(np.quantile(z0_grid, 0.98))),
        aspect="equal",
    )
    cb = fig.colorbar(im, ax=ax2, fraction=0.042, pad=0.02)
    cb.set_label("Residual Macdonald z0_raw (m)", color="#e2e8f0", fontsize=9)
    cb.ax.yaxis.set_tick_params(color="#cbd5e1", labelcolor="#cbd5e1", labelsize=8)
    ax2.set_title("250 m Residual-Only Morphological Roughness (Experimental)", color="#e2e8f0", fontsize=10.5)
    ax2.set_xlabel("Local X (m)", color="#cbd5e1", fontsize=9)
    ax2.set_ylabel("Local Y (m)", color="#cbd5e1", fontsize=9)
    ax2.tick_params(colors="#94a3b8", labelsize=8)
    for sp in ax2.spines.values():
        sp.set_color("#334155")

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.90])
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def run_showcase(name: str, yaml_rel: str, title: str, *, is_regional: bool = False, skip_fetch: bool = False) -> dict:
    t0 = time.perf_counter()
    yaml_path = REPO_ROOT / yaml_rel
    cfg = ProjectConfig.from_yaml(yaml_path)
    lock_p = cfg.base_dir / "inputs.lock.json"
    if skip_fetch:
        if not lock_p.exists():
            raise FileNotFoundError(
                f"--offline was requested for showcase '{name}', but lockfile is missing: {lock_p}"
            )
        print(f"\n=== [{name}] Reusing cached inputs.lock.json (strict offline) ===", flush=True)
    else:
        print(f"\n=== [{name}] Fetching inputs ===", flush=True)
        lock_payload = fetch_project_inputs(cfg)
        print(f"  Fetched lock keys: {list(lock_payload['inputs'].keys())}", flush=True)

    print(f"=== [{name}] Building offline ===", flush=True)
    build_res = build_project(cfg, offline=True)
    print(
        f"  Built groups={build_res.groups_built}, quarantined={build_res.groups_quarantined}, "
        f"tris={build_res.total_triangles:,} in {build_res.elapsed_s:.2f}s",
        flush=True,
    )

    print(f"=== [{name}] Running independent verify --full ===", flush=True)
    # For large regional meshes (>50k tris), cap self-intersection limit high enough to run exhaustively or measure
    rep = verify_artifact_directory(
        build_res.output_dir,
        level=VerificationLevel.FULL,
        check_trimesh=(build_res.total_triangles <= 80_000),
        max_self_intersection_tris=1_000_000,
    )
    rep_dict = rep.to_dict()
    try:
        rep_dict["target_dir"] = pathlib.Path(rep_dict["target_dir"]).resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except Exception:
        pass
    SHOWCASE_DOCS_DIR.mkdir(parents=True, exist_ok=True)
    (SHOWCASE_DOCS_DIR / f"{name}_verify_report.json").write_text(
        json.dumps(rep_dict, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("  Assessments:", rep_dict["assessments"], flush=True)

    q_audit = build_res.audits.get("quarantine") or {}
    bld_q = next((c["metrics"] for c in rep_dict["checks"] if c["check"] == "buildings_stl_structure_and_quality"), {})
    summary = {
        "showcase": name,
        "recipe": yaml_rel,
        "groups_built": build_res.groups_built,
        "groups_quarantined": build_res.groups_quarantined,
        "quarantined_total_area_m2": q_audit.get("quarantined_total_area_m2", 0.0),
        "quarantined_max_height_m": q_audit.get("quarantined_max_height_m", 0.0),
        "total_triangles": build_res.total_triangles,
        "quality_metrics": {
            "bad_quality_union_tris": bld_q.get("bad_quality_union_tris"),
            "max_ar": bld_q.get("max_ar"),
            "min_angle_deg": bld_q.get("min_angle_deg"),
            "min_edge_len_m": bld_q.get("min_edge_len_m"),
        },
        "build_elapsed_s": build_res.elapsed_s,
        "verify_elapsed_s": rep_dict["elapsed_s"],
        "overall_acceptance": rep_dict["overall_acceptance"],
        "assessments": rep_dict["assessments"],
        "terrain_mode": build_res.manifest["terrain"]["mode"],
        "terrain_suitability": build_res.manifest["terrain"]["suitability"],
        "geometry_changes_count": build_res.manifest["buildings"]["geometry_changes_count"],
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }

    if is_regional:
        # Run experimental regional thinning + disjoint inventory audit with actual meridian convergence!
        dom_d = build_res.manifest["domain"]["delivered_domain_local"]
        merid_conv = float(build_res.manifest["domain"]["local_transform"].get("meridian_convergence_deg", 0.0))
        ext = Extent2D(dom_d["xmin"], dom_d["ymin"], dom_d["xmax"], dom_d["ymax"])
        t_surf, _ = build_flat_terrain(ext, resolution_m=cfg.terrain.resolution_m)
        reg_dir = build_res.output_dir / "regional_experimental"
        reg_cfg = RegionalThinningConfig(
            soft_triangle_target=max(10_000, build_res.total_triangles // 3),
            perimeter_clearance_m=200.0,
            tile_size_m=250.0,
            anchors=(ProtectionAnchor("domain_core", 0.0, 0.0, 2000.0),),
        )
        reg_res = run_experimental_regional_thinning(
            build_res.output_dir / CANONICAL_FILES["buildings_stl"],
            build_res.output_dir / CANONICAL_FILES["buildings_roles"],
            build_res.output_dir / CANONICAL_FILES["buildings_catalog"],
            t_surf,
            ext,
            reg_dir,
            config=reg_cfg,
            meridian_convergence_deg=merid_conv,
        )
        inv_chk = verify_regional_disjoint_inventory(
            build_res.output_dir / CANONICAL_FILES["buildings_stl"],
            build_res.output_dir / CANONICAL_FILES["buildings_catalog"],
            reg_res.retained_stl_path,
            reg_res.retained_catalog_path,
            reg_res.removed_catalog_path,
            residual_tiles_path=reg_res.residual_tiles_path,
            perimeter_clearance_m=200.0,
            domain_bounds_xy=(ext.xmin, ext.ymin, ext.xmax, ext.ymax),
        )
        summary["regional_experimental"] = {
            **reg_res.summary,
            "independent_disjoint_inventory_status": inv_chk.status.value,
            "independent_disjoint_inventory_metrics": inv_chk.metrics,
        }
        print("  Regional disjoint inventory:", inv_chk.status.value, reg_res.summary["retained_groups"], "/", reg_res.summary["full_groups"], flush=True)
        render_regional_showcase(
            build_res.output_dir,
            reg_dir,
            SHOWCASE_DOCS_DIR / f"{name}_render.png",
            title,
            f"Retained={reg_res.summary['retained_groups']:,} | Removed={reg_res.summary['removed_groups']:,} | "
            f"Disjoint Inventory={inv_chk.status.value} | Geometry={rep_dict['assessments']['geometry_validity']}",
        )
    else:
        render_urban_showcase(
            build_res.output_dir,
            SHOWCASE_DOCS_DIR / f"{name}_render.png",
            title,
            f"Groups={build_res.groups_built:,} | Triangles={build_res.total_triangles:,} | "
            f"Geometry={rep_dict['assessments']['geometry_validity']} | "
            f"Terrain Suitability={rep_dict['assessments']['terrain_suitability']}",
        )

    (SHOWCASE_DOCS_DIR / f"{name}_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    args = list(sys.argv[1:])
    skip_fetch = "--offline" in args
    targets = [a for a in args if a != "--offline"] or [
        "futian_cbd_public",
        "manhattan_midtown",
        "hongkong_central_admiralty",
        "regional_15km_experimental",
    ]
    specs = {
        "futian_cbd_public": (
            "examples/futian_cbd_public/project.yaml",
            "Geo2CFD Showcase 1 — Shenzhen Futian CBD (Public OSM + Flat Terrain)",
            False,
        ),
        "manhattan_midtown": (
            "examples/manhattan_midtown/project.yaml",
            "Geo2CFD Showcase 2 — New York Manhattan Midtown (Imperial Units + Dense Relations)",
            False,
        ),
        "hongkong_central_admiralty": (
            "examples/hongkong_central_admiralty/project.yaml",
            "Geo2CFD Showcase 3 — Hong Kong Central–Admiralty (Guarded Copernicus DSM Override)",
            False,
        ),
        "regional_15km_experimental": (
            "examples/regional_15km_experimental/project.yaml",
            "Geo2CFD Showcase 4 — 15 km Regional Experimental Thinning & Residual Macdonald z0",
            True,
        ),
    }
    all_summaries = {}
    for t in targets:
        rel, title, is_reg = specs[t]
        all_summaries[t] = run_showcase(t, rel, title, is_regional=is_reg, skip_fetch=skip_fetch)
    print("\n=== ALL REQUESTED SHOWCASES COMPLETE ===")
    print(json.dumps(all_summaries, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
