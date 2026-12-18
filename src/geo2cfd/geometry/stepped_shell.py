"""2.5D single-shell stepped manifold kernel with post-planar-partition policy arbitration.

Pipeline stages:
  Planar partition
        -> Atomic faces + covering member IDs
        -> SourceTrustPolicy evaluates eligible occupancies
        -> Vertical interval union
        -> Policy-gated repair (logged into ``geometry_changes`` ledger)
        -> Frozen wall poles, CDT triangulation, mandatory ``roles`` sidecar, planar evidence
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
from typing import Any

import mapbox_earcut as earcut
import numpy as np
import shapely
from shapely import make_valid, set_precision
from shapely.geometry import LineString, MultiLineString, Point, Polygon
from shapely.ops import polygonize_full, unary_union

from geo2cfd.artifacts.writer import GroupMeshArtifact
from geo2cfd.constants import (
    ROLE_FACADE,
    ROLE_FOUNDATION_BOTTOM,
    ROLE_ROOF,
    ROLE_SOFFIT,
)
from geo2cfd.contracts.buildings import GeometryChangeRecord
from geo2cfd.contracts.terrain import GroundReferenceMethod
from geo2cfd.geometry.primitives import (
    canon_f32,
    check_cap_quality_2d,
    cluster_z_levels,
    extract_polygons,
    interval_contains,
    merge_intervals_1d,
    pack_stl_records,
    prepare_clean_polygon,
    triangulate_2d_polygon_cdt,
    verify_shell_topology_internal,
    signed_area_2d,
)
from geo2cfd.policies.repair import (
    GeometryRepairPolicy,
    enforce_min_interval_thickness,
    resolve_member_vertical_interval,
)
from geo2cfd.policies.trust import SourceTrustPolicy
from geo2cfd.terrain.surface import TerrainSurface


@dataclass
class SteppedShellResult:
    """Result wrapper for building one group shell."""

    ok: bool
    artifact: GroupMeshArtifact | None = None
    error: str | None = None
    pinch_xy: list[tuple[float, float]] = field(default_factory=list)
    geometry_changes: list[GeometryChangeRecord] = field(default_factory=list)
    cross_source_contests: list[dict[str, Any]] = field(default_factory=list)
    pinch_fixes: int = 0


def _polygon_to_boundary_lines(poly: Polygon) -> list[LineString]:
    lines = [LineString(poly.exterior.coords)]
    for ir in poly.interiors:
        lines.append(LineString(ir.coords))
    return lines


def _extract_atomic_faces_snapped(snapped_polys: list[Polygon], snap_grid: float) -> list[Polygon]:
    all_lines: list[LineString] = []
    for p in snapped_polys:
        all_lines.extend(_polygon_to_boundary_lines(p))
    if not all_lines:
        return []

    inv_g = round(1.0 / snap_grid)
    geom = MultiLineString(all_lines)
    for _ in range(3):
        noded = shapely.node(geom)
        if noded is None or noded.is_empty:
            return []
        coords = shapely.get_coordinates(noded)
        if len(coords) == 0:
            return []
        q_coords = np.round(coords * inv_g) / float(inv_g)
        if np.allclose(coords, q_coords, rtol=0.0, atol=1e-12):
            geom = noded
            break
        geom = set_precision(noded, snap_grid)
        if geom is None or geom.is_empty:
            return []
    noded_final = shapely.node(geom)
    polys_gc, _dangles, _cuts, _invalids = polygonize_full(noded_final)
    return extract_polygons(polys_gc, min_area=1e-3)


def _protect_air_gaps(face_layers, roofs, soffits, policy: GeometryRepairPolicy) -> None:
    """Veto snaps that could bridge an original gap, including by thickness enforcement.

    Check the worst of original and proposed endpoints so a veto on a shared
    level cannot invalidate a previously checked face. Keep the 1 mm union rule.
    """
    blocked_roofs, blocked_soffits = set(), set()
    for layers in face_layers:
        for b, t, elevated in layers:
            high = max(t, roofs[t])
            if elevated:
                high = max(high, canon_f32(max(b, soffits[b]) + policy.min_soffit_thickness_m))
            for upper, _, is_soffit in layers:
                if not is_soffit or upper <= t + 1e-4:
                    continue
                if high >= min(upper, soffits[upper]) - 1e-3:
                    blocked_roofs.add(roofs[t])
                    blocked_soffits.add(soffits[upper])
                    if elevated:
                        blocked_soffits.add(soffits[b])
    # Revert the entire cluster. Leaving a neighbour at a synthetic midpoint
    # could snap it onto the gap boundary in pass two, creating a pinched edge.
    for levels, blocked in ((roofs, blocked_roofs), (soffits, blocked_soffits)):
        for z, representative in levels.items():
            if representative in blocked:
                levels[z] = z


def extrude_isolated_prism(
    group_id: str,
    member: dict[str, Any],
    terrain: TerrainSurface,
    *,
    repair_policy: GeometryRepairPolicy | None = None,
    ground_reference_method: GroundReferenceMethod = GroundReferenceMethod.SAMPLE_MEDIAN,
) -> SteppedShellResult:
    """Fast-path watertight extrusion for a single isolated building polygon."""
    rp = repair_policy or GeometryRepairPolicy.urban_explicit()
    xy_scale = int(round(1.0 / rp.xy_grid_m))
    raw_geom: Polygon = member["geom"]
    src_id = str(member.get("src_id", group_id))
    changes: list[GeometryChangeRecord] = []

    prep = prepare_clean_polygon(
        raw_geom,
        min_area=rp.min_member_area_m2,
        min_edge=rp.min_edge_len_m,
        min_hole_area=rp.min_hole_area_m2,
        max_simplify_area_drift_frac=rp.max_simplify_area_drift_frac,
        xy_scale=xy_scale,
    )
    if prep is None:
        return SteppedShellResult(ok=False, error="clean_polygon_failed")

    ext, holes, expected_area, n_dropped_holes, simplified = prep
    clean_poly = Polygon(ext, holes)
    t_stats = terrain.polygon_z_extrema(clean_poly, ground_reference_method=ground_reference_method)

    h_m = float(member["height_m"])
    min_h = float(member.get("min_height_m") or 0.0)
    raw_min_h = float(member.get("raw_min_height_m") or min_h)
    iv_dec = resolve_member_vertical_interval(
        h_m,
        min_h,
        raw_min_h,
        t_ref=t_stats.t_ref,
        t_min=t_stats.t_min,
        t_max=t_stats.t_max,
        policy=rp,
    )
    if not iv_dec.ok:
        return SteppedShellResult(ok=False, error=iv_dec.error or "invalid_vertical_interval")

    is_elev = iv_dec.is_elevated
    z_bot = canon_f32(iv_dec.z_bot)
    if canon_f32(iv_dec.z_top) <= z_bot:
        return SteppedShellResult(ok=False, error="float32_z_precision_collapsed")
    z_top = canon_f32(
        enforce_min_interval_thickness(
            z_bot, canon_f32(iv_dec.z_top), is_elevated=is_elev, policy=rp, fallback_height_m=h_m
        )
    )
    if iv_dec.clamp_operation is not None and iv_dec.declared_z_bot is not None:
        z_bot_decl = canon_f32(iv_dec.declared_z_bot)
        changes.append(
            GeometryChangeRecord(
                group_id=group_id,
                operation=iv_dec.clamp_operation,
                reason=iv_dec.clamp_reason or "vertical_interval_clamped",
                threshold=iv_dec.clamp_threshold,
                affected_source_ids=(src_id,),
                area_before_m2=float(clean_poly.area),
                area_after_m2=float(clean_poly.area),
                volume_before_m3=float(clean_poly.area * max(z_top - z_bot_decl, 0.0)),
                volume_after_m3=float(clean_poly.area * (z_top - z_bot)),
                holes_before=len(holes),
                holes_after=len(holes),
                elevation_delta_m=float(z_bot - z_bot_decl),
                changes_physical_connectivity=True,
                original_wkb=clean_poly.wkb,
                resulting_wkb=clean_poly.wkb,
            )
        )
    h_span = float(z_top) - float(z_bot)

    if n_dropped_holes > 0 or simplified:
        changes.append(
            GeometryChangeRecord(
                group_id=group_id,
                operation="footprint_cleaned",
                reason="dropped_small_holes_or_ring_cleanup",
                threshold=f"min_hole_area={rp.min_hole_area_m2}m2,min_edge={rp.min_edge_len_m}m",
                affected_source_ids=(src_id,),
                area_before_m2=float(raw_geom.area),
                area_after_m2=float(clean_poly.area),
                volume_before_m3=float(raw_geom.area * h_span),
                volume_after_m3=float(clean_poly.area * h_span),
                holes_before=len(raw_geom.interiors),
                holes_after=len(holes),
                elevation_delta_m=0.0,
                changes_physical_connectivity=(n_dropped_holes > 0),
                original_wkb=raw_geom.wkb,
                resulting_wkb=clean_poly.wkb,
            )
        )

    rings = [ext] + holes
    ring_lens = [len(r) for r in rings]
    ring_ends = np.cumsum(ring_lens, dtype=np.uint32)
    stacked = np.vstack(rings).astype(np.float32)
    verts_f32 = np.where(stacked == 0.0, np.float32(0.0), stacked)
    verts_f64 = verts_f32.astype(np.float64)
    m_verts = len(verts_f32)

    cap_tris = None
    tri_flat = earcut.triangulate_float64(verts_f64, ring_ends)
    if len(tri_flat) >= 3:
        cand = tri_flat.reshape(-1, 3).astype(np.int32)
        q_ok, _, _ = check_cap_quality_2d(
            verts_f64, cand, expected_area, ar_limit=rp.ar_limit, min_angle_deg=rp.min_angle_deg
        )
        if q_ok:
            cap_tris = cand

    if cap_tris is None:
        cdt_res = triangulate_2d_polygon_cdt(clean_poly)
        if cdt_res is None:
            return SteppedShellResult(ok=False, error="cdt_cap_failed")
        v_cdt, tris_cdt = cdt_res
        idx_map = {(canon_f32(verts_f64[k, 0]), canon_f32(verts_f64[k, 1])): k for k in range(m_verts)}
        try:
            remap = np.array([idx_map[(canon_f32(x), canon_f32(y))] for x, y in v_cdt], dtype=np.int32)
        except KeyError:
            return SteppedShellResult(ok=False, error="cdt_vertex_remap_failed")
        cap_tris = remap[tris_cdt]
        t2 = verts_f64[cap_tris]
        sa = 0.5 * (
            (t2[:, 1, 0] - t2[:, 0, 0]) * (t2[:, 2, 1] - t2[:, 0, 1])
            - (t2[:, 1, 1] - t2[:, 0, 1]) * (t2[:, 2, 0] - t2[:, 0, 0])
        )
        if np.any(sa <= 1e-6) or abs(float(sa.sum()) - expected_area) > max(0.05, 1e-4 * expected_area):
            return SteppedShellResult(ok=False, error="cdt_area_mismatch")

    t2_final = verts_f64[cap_tris]
    sa_final = 0.5 * (
        (t2_final[:, 1, 0] - t2_final[:, 0, 0]) * (t2_final[:, 2, 1] - t2_final[:, 0, 1])
        - (t2_final[:, 1, 1] - t2_final[:, 0, 1]) * (t2_final[:, 2, 0] - t2_final[:, 0, 0])
    )
    exact_area = float(sa_final.sum())

    poles: list[set[float]] = [{z_bot, z_top} for _ in range(m_verts)]
    ring_edges_dir: list[tuple[int, int]] = []
    offset = 0
    for rlen in ring_lens:
        for k in range(rlen):
            u = offset + k
            v = offset + ((k + 1) % rlen)
            ring_edges_dir.append((u, v))
            ell = math.hypot(verts_f64[v, 0] - verts_f64[u, 0], verts_f64[v, 1] - verts_f64[u, 1])
            if ell > 1e-6:
                nsub = min(rp.max_wall_subdiv, max(1, int(math.ceil(h_span / (rp.max_wall_ar * ell)))))
                if nsub > 1:
                    for s in range(1, nsub):
                        zs = canon_f32(z_bot + s * h_span / nsub)
                        if z_bot < zs < z_top:
                            poles[u].add(zs)
                            poles[v].add(zs)
        offset += rlen

    frozen_poles = [sorted(p) for p in poles]
    v_bot = np.column_stack([verts_f32, np.full(m_verts, np.float32(z_bot), dtype=np.float32)])
    v_top = np.column_stack([verts_f32, np.full(m_verts, np.float32(z_top), dtype=np.float32)])
    top_tris = v_top[cap_tris]
    bot_tris = v_bot[cap_tris[:, [0, 2, 1]]]

    wall_tris_list = []
    for u, v in ring_edges_dir:
        U = frozen_poles[u]
        V = frozen_poles[v]
        ux, uy = float(verts_f32[u, 0]), float(verts_f32[u, 1])
        vx, vy = float(verts_f32[v, 0]), float(verts_f32[v, 1])
        i = j = 0
        nu, nv = len(U), len(V)
        while i < nu - 1 or j < nv - 1:
            if j == nv - 1 or (i < nu - 1 and U[i + 1] <= V[j + 1]):
                wall_tris_list.append(((ux, uy, U[i]), (vx, vy, V[j]), (ux, uy, U[i + 1])))
                i += 1
            else:
                wall_tris_list.append(((ux, uy, U[i]), (vx, vy, V[j]), (vx, vy, V[j + 1])))
                j += 1

    wall_tris = np.asarray(wall_tris_list, dtype=np.float32)
    all_tris = np.concatenate([top_tris, bot_tris, wall_tris], axis=0)
    expected_vol = exact_area * h_span

    topo = verify_shell_topology_internal(
        all_tris,
        expected_volume_m3=expected_vol,
        ar_limit=rp.ar_limit,
        min_angle_deg=rp.min_angle_deg,
    )
    if not topo["ok"]:
        return SteppedShellResult(ok=False, error=topo["error"], pinch_xy=topo.get("pinch_xy", []))

    recs = pack_stl_records(all_tris)
    bot_role = ROLE_SOFFIT if is_elev else ROLE_FOUNDATION_BOTTOM
    roles = np.empty(len(recs), dtype=np.uint8)
    nt_top, nt_bot = len(top_tris), len(bot_tris)
    roles[:nt_top] = ROLE_ROOF
    roles[nt_top : nt_top + nt_bot] = bot_role
    roles[nt_top + nt_bot :] = ROLE_FACADE

    raw_valid = raw_geom if raw_geom.is_valid else make_valid(raw_geom)
    in_area = float(raw_valid.area)
    out_area = float(clean_poly.area)
    fp_drift_pct = 100.0 * abs(out_area - in_area) / max(in_area, 1e-9)
    try:
        fp_sym_pct = 100.0 * float(clean_poly.symmetric_difference(raw_valid).area) / max(in_area, 1e-9)
    except Exception:
        fp_sym_pct = fp_drift_pct

    artifact = GroupMeshArtifact(
        group_id=group_id,
        recs=recs,
        roles=roles,
        signed_volume_m3=float(topo["signed_volume_m3"]),
        expected_volume_m3=float(expected_vol),
        ground_reference_m=float(t_stats.t_ref),
        embedding_target_m=float(rp.embed_target_m),
        geometry_policy=rp.profile.value,
        member_count=1,
        z_bot_m=float(z_bot),
        z_top_m=float(z_top),
        has_elevated_soffit=is_elev,
        tall_height_supported=bool(member.get("height_supported", True)) and not bool(member.get("height_plausibility_flagged", False)),
        n_bad_quality_tris=int(topo["n_bad_quality_tris"]),
        max_ar=float(topo["max_ar"]),
        min_angle_deg=float(topo["min_angle_deg"]),
        footprint_wkb=clean_poly.wkb,
        input_footprint_area_m2=in_area,
        footprint_area_drift_pct=round(fp_drift_pct, 6),
        footprint_sym_diff_pct=round(fp_sym_pct, 6),
        planar_evidence=[{"area_m2": exact_area, "intervals": [[float(z_bot), float(z_top)]]}],
        member_records=[
            {
                **{k: v for k, v in member.items() if k != "geom"},
                "src_id": src_id,
                "source": str(member.get("source", "")),
                "height_m": h_m,
                "min_height_m": min_h if is_elev else 0.0,
                "raw_min_height_m": raw_min_h,
                "is_part": bool(member.get("is_part", False)),
            }
        ],
        geometry_changes=changes,
    )
    return SteppedShellResult(ok=True, artifact=artifact, geometry_changes=changes)


def _build_stepped_shell_attempt(
    group_id: str,
    members: list[dict[str, Any]],
    terrain: TerrainSurface,
    *,
    trust_policy: SourceTrustPolicy,
    repair_policy: GeometryRepairPolicy,
    ground_reference_method: GroundReferenceMethod,
    pinch_cuts: list[tuple[Polygon, int | None, float]] | None = None,
    simplify_tol: float = 0.0,
) -> SteppedShellResult:
    changes: list[GeometryChangeRecord] = []
    snapped_members: list[tuple[dict[str, Any], Polygon]] = []
    xy_grid = float(repair_policy.xy_grid_m)

    for m_idx, m in enumerate(members):
        g = m["geom"]
        orig_g = g
        src_id = str(m.get("src_id", f"{group_id}_m{m_idx}"))
        h_m = float(m["height_m"])

        if simplify_tol > 0.0:
            gs = g.simplify(simplify_tol, preserve_topology=True)
            sym_cap_m = max(2.0 * repair_policy.max_simplify_area_drift_frac, 0.015) * max(float(g.area), 1e-9)
            try:
                gs_sym = float(gs.symmetric_difference(g).area) if (not gs.is_empty and gs.is_valid) else float("inf")
            except Exception:
                gs_sym = float("inf")
            if (
                not gs.is_empty
                and gs.is_valid
                and abs(gs.area - g.area) <= repair_policy.max_simplify_area_drift_frac * max(float(g.area), 1e-9)
                and gs_sym <= sym_cap_m
            ):
                if abs(gs.area - g.area) > 1e-6 or len(gs.exterior.coords) != len(g.exterior.coords):
                    changes.append(
                        GeometryChangeRecord(
                            group_id=group_id,
                            operation="footprint_simplified",
                            reason="topology_preserving_simplification",
                            threshold=f"simplify_tol={simplify_tol:.3f}m",
                            affected_source_ids=(src_id,),
                            area_before_m2=float(g.area),
                            area_after_m2=float(gs.area),
                            volume_before_m3=float(g.area * h_m),
                            volume_after_m3=float(gs.area * h_m),
                            holes_before=len(g.interiors) if g.geom_type == "Polygon" else 0,
                            holes_after=len(gs.interiors) if gs.geom_type == "Polygon" else 0,
                            elevation_delta_m=0.0,
                            changes_physical_connectivity=False,
                            original_wkb=g.wkb,
                            resulting_wkb=gs.wkb,
                        )
                    )
                g = gs

        if pinch_cuts:
            for cut_poly, target_idx, radius_m in pinch_cuts:
                if (target_idx is None or target_idx == m_idx) and g.intersects(cut_poly):
                    g_new = g.difference(cut_poly)
                    changes.append(
                        GeometryChangeRecord(
                            group_id=group_id,
                            operation="pinch_relief_cut",
                            reason="nonmanifold_corner_pinch_relief",
                            threshold=f"disc_radius={radius_m:.3f}m",
                            affected_source_ids=(src_id,),
                            area_before_m2=float(g.area),
                            area_after_m2=float(g_new.area),
                            volume_before_m3=float(g.area * h_m),
                            volume_after_m3=float(g_new.area * h_m),
                            holes_before=len(g.interiors) if g.geom_type == "Polygon" else 0,
                            holes_after=len(g_new.interiors) if g_new.geom_type == "Polygon" else 0,
                            elevation_delta_m=0.0,
                            changes_physical_connectivity=True,
                            original_wkb=g.wkb,
                            resulting_wkb=g_new.wkb,
                        )
                    )
                    g = g_new

        if not g.is_valid:
            g = make_valid(g)
        g = set_precision(g, xy_grid)
        polys = extract_polygons(g, min_area=repair_policy.min_member_area_m2)
        if not polys:
            continue
        for p in polys:
            if p.interiors:
                kept_h = [ir for ir in p.interiors if Polygon(ir).area >= repair_policy.min_hole_area_m2]
                if len(kept_h) != len(p.interiors):
                    p_before = p
                    p = set_precision(Polygon(p.exterior, kept_h), xy_grid)
                    if not p.is_valid:
                        p = make_valid(p)
                    ps2 = extract_polygons(p, min_area=repair_policy.min_member_area_m2)
                    if not ps2:
                        continue
                    p = max(ps2, key=lambda q: q.area)
                    changes.append(
                        GeometryChangeRecord(
                            group_id=group_id,
                            operation="hole_dropped",
                            reason="hole_below_policy_min_area",
                            threshold=f"min_hole_area={repair_policy.min_hole_area_m2}m2",
                            affected_source_ids=(src_id,),
                            area_before_m2=float(p_before.area),
                            area_after_m2=float(p.area),
                            volume_before_m3=float(p_before.area * h_m),
                            volume_after_m3=float(p.area * h_m),
                            holes_before=len(p_before.interiors),
                            holes_after=len(p.interiors),
                            elevation_delta_m=0.0,
                            changes_physical_connectivity=True,
                            original_wkb=p_before.wkb,
                            resulting_wkb=p.wkb,
                        )
                    )
            snapped_members.append((m, p))

    if not snapped_members:
        return SteppedShellResult(ok=False, error="no_snapped_members")

    group_union = unary_union([p for _, p in snapped_members])
    if group_union.is_empty:
        return SteppedShellResult(ok=False, error="empty_group_union")
    g_polys = extract_polygons(group_union, min_area=repair_policy.min_member_area_m2)
    if not g_polys:
        return SteppedShellResult(ok=False, error="empty_group_union")
    t_mins, t_maxs, t_refs, t_areas = [], [], [], []
    for gp in g_polys:
        st = terrain.polygon_z_extrema(gp, ground_reference_method=ground_reference_method)
        t_mins.append(st.t_min)
        t_maxs.append(st.t_max)
        t_refs.append(st.t_ref)
        t_areas.append(float(gp.area))
    tot_t_area = sum(t_areas)
    if tot_t_area <= 0.0:
        return SteppedShellResult(ok=False, error="empty_group_union")
    group_t_min = min(t_mins)
    group_t_max = max(t_maxs)
    group_t_ref = sum(tr * ta for tr, ta in zip(t_refs, t_areas)) / tot_t_area
    use_unified_bot = (group_t_max - group_t_min) <= 10.0
    group_z_bot = canon_f32(group_t_min - repair_policy.embed_target_m)

    member_intervals: list[tuple[float, float, bool, float, float]] = []
    has_parts = any(bool(mm.get("is_part")) for mm, _ in snapped_members)
    for m, p in snapped_members:
        st_m = terrain.polygon_z_extrema(p, ground_reference_method=ground_reference_method)
        z_ref = group_t_ref if (has_parts and (group_t_max - group_t_min) <= 6.0) else st_m.t_ref
        min_h = float(m.get("min_height_m") or 0.0)
        raw_min_h = float(m.get("raw_min_height_m") or min_h)
        h_m = float(m["height_m"])
        iv_dec = resolve_member_vertical_interval(
            h_m,
            min_h,
            raw_min_h,
            t_ref=z_ref,
            t_min=st_m.t_min,
            t_max=st_m.t_max,
            policy=repair_policy,
            grounded_z_bot_override=group_z_bot if use_unified_bot else None,
        )
        if not iv_dec.ok:
            return SteppedShellResult(
                ok=False,
                error=iv_dec.error or "invalid_vertical_interval",
                geometry_changes=changes,
            )
        is_elev = iv_dec.is_elevated
        z_bot = canon_f32(iv_dec.z_bot)
        if canon_f32(iv_dec.z_top) <= z_bot:
            return SteppedShellResult(ok=False, error="float32_z_precision_collapsed")
        z_top = canon_f32(
            enforce_min_interval_thickness(
                z_bot, canon_f32(iv_dec.z_top), is_elevated=is_elev, policy=repair_policy, fallback_height_m=h_m
            )
        )
        if iv_dec.clamp_operation is not None and iv_dec.declared_z_bot is not None:
            z_bot_decl = canon_f32(iv_dec.declared_z_bot)
            changes.append(
                GeometryChangeRecord(
                    group_id=group_id,
                    operation=iv_dec.clamp_operation,
                    reason=iv_dec.clamp_reason or "vertical_interval_clamped",
                    threshold=iv_dec.clamp_threshold,
                    affected_source_ids=(str(m.get("src_id", "")),),
                    area_before_m2=float(p.area),
                    area_after_m2=float(p.area),
                    volume_before_m3=float(p.area * max(z_top - z_bot_decl, 0.0)),
                    volume_after_m3=float(p.area * (z_top - z_bot)),
                    holes_before=len(p.interiors),
                    holes_after=len(p.interiors),
                    elevation_delta_m=float(z_bot - z_bot_decl),
                    changes_physical_connectivity=True,
                    original_wkb=p.wkb,
                    resulting_wkb=p.wkb,
                )
            )
        member_intervals.append((z_bot, z_top, is_elev, st_m.t_min, st_m.t_max))

    # Stage 1: Planar partition
    faces = _extract_atomic_faces_snapped([p for _, p in snapped_members], snap_grid=xy_grid)
    if not faces:
        return SteppedShellResult(ok=False, error="empty_planar_partition")

    face_coverings: list[tuple[Polygon, list[int]]] = []
    for f in faces:
        rp_pt = f.representative_point()
        covering = [idx_m for idx_m, (_m, p) in enumerate(snapped_members) if p.covers(rp_pt)]
        face_coverings.append((f, covering))

    # Role-segregated non-transitive Z-level clustering
    z_tol = float(repair_policy.z_snap_tol_m)
    roof_map = cluster_z_levels([zt for _zb, zt, _ie, _, _ in member_intervals], tol=z_tol)
    gbot_map = cluster_z_levels([zb for zb, _zt, ie, _, _ in member_intervals if not ie], tol=z_tol)
    sof_map = cluster_z_levels([zb for zb, _zt, ie, _, _ in member_intervals if ie], tol=z_tol)
    _protect_air_gaps(
        ([member_intervals[i][:3] for i in covering] for _, covering in face_coverings),
        roof_map, sof_map, repair_policy,
    )
    snapped_m_ivs = []
    min_embed_guard = max(repair_policy.min_acceptable_embed_m + 0.5, repair_policy.embed_target_m - 0.5)
    for zb, zt, is_elev, tmin_m, tmax_m in member_intervals:
        zb2 = (sof_map if is_elev else gbot_map).get(canon_f32(zb), zb)
        zt2 = roof_map.get(canon_f32(zt), zt)
        if not is_elev and zb2 > tmin_m - min_embed_guard:
            zb2 = canon_f32(min(zb, tmin_m - repair_policy.embed_target_m))
        zt2 = canon_f32(enforce_min_interval_thickness(zb2, zt2, is_elevated=is_elev, policy=repair_policy))
        snapped_m_ivs.append((zb2, zt2, is_elev, tmin_m, tmax_m))
    member_intervals = snapped_m_ivs

    # Stage 2: Two-pass post-planar-partition policy arbitration
    # Pass 1 identifies low-trust members that actually competed on a shared face with a higher-trust
    # member, so ghost-skirt suppression never deletes independent nearby small low-trust buildings.
    active_faces: list[Polygon] = []
    face_intervals: list[list[tuple[float, float]]] = []
    face_t_minmax: list[tuple[float, float]] = []
    face_source_ids: list[tuple[str, ...]] = []
    face_winner_indices: list[list[int]] = []
    cross_source_contests: list[dict[str, Any]] = []

    member_dicts = [mm for mm, _ in snapped_members]
    group_has_high = trust_policy.group_has_high_trust([str(mm.get("source", "")) for mm in member_dicts])

    competing_low_trust_indices: set[int] = set()
    if group_has_high:
        for f, covering in face_coverings:
            if len(covering) < 2:
                continue
            d_probe = trust_policy.evaluate_atomic_face(
                f,
                covering,
                member_dicts,
                group_has_high_trust=group_has_high,
                group_member_count=len(snapped_members),
                repair_policy=repair_policy,
                resolved_intervals=member_intervals,
                competing_low_trust_indices=None,
            )
            winners_set = set(d_probe.winner_indices)
            for idx_m in covering:
                if (
                    idx_m not in winners_set
                    and trust_policy.rank_of(str(member_dicts[idx_m].get("source", ""))) <= trust_policy.low_trust_max_rank
                ):
                    competing_low_trust_indices.add(idx_m)

    for f, covering in face_coverings:
        decision = trust_policy.evaluate_atomic_face(
            f,
            covering,
            member_dicts,
            group_has_high_trust=group_has_high,
            group_member_count=len(snapped_members),
            repair_policy=repair_policy,
            resolved_intervals=member_intervals,
            competing_low_trust_indices=competing_low_trust_indices,
        )
        if decision.contest_record is not None:
            cross_source_contests.append(decision.contest_record)

        if not decision.keep:
            if decision.suppressed_reason and decision.suppressed_reason.startswith("ghost_skirt"):
                affected = tuple(sorted({str(member_dicts[k].get("src_id", "")) for k in decision.winner_indices}))
                sup_h = max((float(member_dicts[k].get("height_m", 0.0)) for k in decision.winner_indices), default=0.0)
                changes.append(
                    GeometryChangeRecord(
                        group_id=group_id,
                        operation="ghost_skirt_suppressed",
                        reason=decision.suppressed_reason,
                        threshold=f"area<{repair_policy.ghost_skirt_min_area_m2}m2_or_opening_r={repair_policy.ghost_skirt_opening_radius_m}m",
                        affected_source_ids=affected,
                        area_before_m2=float(f.area),
                        area_after_m2=0.0,
                        volume_before_m3=float(f.area * sup_h),
                        volume_after_m3=0.0,
                        holes_before=0,
                        holes_after=0,
                        elevation_delta_m=0.0,
                        changes_physical_connectivity=False,
                        original_wkb=f.wkb,
                        resulting_wkb=b"",
                    )
                )
            continue

        f_stats = terrain.polygon_z_extrema(f, ground_reference_method=ground_reference_method)
        raw_ivs: list[tuple[float, float]] = []
        win_src_ids = tuple(sorted({str(member_dicts[k].get("src_id", "")) for k in decision.winner_indices}))
        for k in decision.winner_indices:
            zb, zt, is_elev, _, _ = member_intervals[k]
            if not is_elev:
                if zb > f_stats.t_min - min_embed_guard:
                    zb = min(zb, canon_f32(f_stats.t_min - repair_policy.embed_target_m))
            else:
                if zb <= f_stats.t_max + repair_policy.atomic_soffit_clearance_m:
                    zb_old = zb
                    zb = min(group_z_bot, canon_f32(f_stats.t_min - repair_policy.embed_target_m))
                    changes.append(
                        GeometryChangeRecord(
                            group_id=group_id,
                            operation="elevated_bottom_grounded",
                            reason="atomic_face_soffit_too_close_to_terrain",
                            threshold=f"z_bot <= f_tmax + {repair_policy.atomic_soffit_clearance_m:.2f}m",
                            affected_source_ids=win_src_ids,
                            area_before_m2=float(f.area),
                            area_after_m2=float(f.area),
                            volume_before_m3=float(f.area * max(zt - zb_old, 0.0)),
                            volume_after_m3=float(f.area * (zt - zb)),
                            holes_before=0,
                            holes_after=0,
                            elevation_delta_m=float(zb - zb_old),
                            changes_physical_connectivity=True,
                            original_wkb=f.wkb,
                            resulting_wkb=f.wkb,
                        )
                    )
            raw_ivs.append((zb, zt))

        ivs = merge_intervals_1d(raw_ivs)
        if not ivs:
            continue
        active_faces.append(f)
        face_intervals.append(ivs)
        face_t_minmax.append((f_stats.t_min, f_stats.t_max))
        face_source_ids.append(win_src_ids)
        face_winner_indices.append(list(decision.winner_indices))

    if not active_faces:
        return SteppedShellResult(ok=False, error="no_active_faces")

    # Re-cluster final face intervals by role within z_tol
    roof_f_map = cluster_z_levels([t for ivs in face_intervals for _b, t in ivs], tol=z_tol)
    gbot_f_map = cluster_z_levels(
        [b for f_i, ivs in enumerate(face_intervals) for b, _t in ivs if b <= face_t_minmax[f_i][1] + 0.1],
        tol=z_tol,
    )
    sof_f_map = cluster_z_levels(
        [b for f_i, ivs in enumerate(face_intervals) for b, _t in ivs if b > face_t_minmax[f_i][1] + 0.1],
        tol=z_tol,
    )
    _protect_air_gaps(
        ([(b, t, b > face_t_minmax[i][1] + 0.1) for b, t in ivs] for i, ivs in enumerate(face_intervals)),
        roof_f_map, sof_f_map, repair_policy,
    )
    for idx_f, ivs in enumerate(face_intervals):
        f_tmin, f_tmax = face_t_minmax[idx_f]
        new_ivs = []
        for b, t in ivs:
            is_sof = b > f_tmax + 0.1
            b2 = (sof_f_map if is_sof else gbot_f_map).get(canon_f32(b), b)
            t2 = roof_f_map.get(canon_f32(t), t)
            if (not is_sof) and b2 > f_tmin - min_embed_guard:
                b2 = canon_f32(min(b, f_tmin - repair_policy.embed_target_m))
            t2 = canon_f32(enforce_min_interval_thickness(b2, t2, is_elevated=is_sof, policy=repair_policy))
            new_ivs.append((b2, t2))
        face_intervals[idx_f] = merge_intervals_1d(new_ivs)

    # Stage 3: Build unified 2D vertex registry, CDT cap triangulation & edge adjacency
    xy_map: dict[tuple[float, float], int] = {}
    xy_list: list[tuple[float, float]] = []

    def get_xy_id(x: float, y: float) -> int:
        k = (canon_f32(x), canon_f32(y))
        vid = xy_map.get(k)
        if vid is None:
            vid = len(xy_list)
            xy_map[k] = vid
            xy_list.append(k)
        return vid

    edge_adj: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    face_cap_tris_2d: list[list[tuple[int, int, int]]] = []
    face_exact_areas: list[float] = []

    for f_idx, f in enumerate(active_faces):
        ext_c = np.asarray(f.exterior.coords, dtype=np.float64)
        if signed_area_2d(ext_c[:-1]) < 0.0:
            ext_c = ext_c[::-1]
        hole_cs = []
        for ir in f.interiors:
            hc = np.asarray(ir.coords, dtype=np.float64)
            if signed_area_2d(hc[:-1]) > 0.0:
                hc = hc[::-1]
            hole_cs.append(hc)
        f_orient = Polygon(ext_c, hole_cs)
        cdt_res = triangulate_2d_polygon_cdt(f_orient)
        if cdt_res is None:
            return SteppedShellResult(ok=False, error=f"cdt_failed_face_{f_idx}")
        v_cdt, tris_cdt = cdt_res
        g_vids = [get_xy_id(x, y) for x, y in v_cdt]
        mapped_tris = []
        f_area = 0.0
        for a, b, c in tris_cdt:
            ga, gb, gc = g_vids[a], g_vids[b], g_vids[c]
            p0, p1, p2 = xy_list[ga], xy_list[gb], xy_list[gc]
            det = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
            if det <= 1e-8:
                return SteppedShellResult(ok=False, error=f"cdt_degen_tri_face_{f_idx}")
            f_area += 0.5 * det
            mapped_tris.append((ga, gb, gc))

        face_cap_tris_2d.append(mapped_tris)
        face_exact_areas.append(f_area)

        for ring_c in [ext_c] + hole_cs:
            rids: list[int] = []
            for x, y in ring_c[:-1]:
                vid = get_xy_id(x, y)
                if not rids or rids[-1] != vid:
                    rids.append(vid)
            if len(rids) >= 2 and rids[0] == rids[-1]:
                rids.pop()
            m = len(rids)
            for k in range(m):
                u = rids[k]
                v = rids[(k + 1) % m]
                if u == v:
                    continue
                if u < v:
                    edge_adj[(u, v)].append((f_idx, +1))
                else:
                    edge_adj[(v, u)].append((f_idx, -1))

    # Policy-gated horizontal chessboard / enclosed-void repairs
    face_bnd_edges: list[list[tuple[int, int]]] = [[] for _ in range(len(active_faces))]
    for ek, adj_list in edge_adj.items():
        for f_idx, _sgn in adj_list:
            face_bnd_edges[f_idx].append(ek)

    # 3D Exterior-Air Reachability BFS: fill 100% sealed internal hollow cavities unreachable
    # by exterior airflow (eliminates negative-volume internal cavity shells without affecting
    # any exterior-reachable underpass, courtyard, or elevated soffit!).
    def _run_air_bfs(
        air_lists: list[list[tuple[float, float]]],
        neighbors: list[set[int]],
        seeds: list[tuple[int, int]],
    ) -> set[tuple[int, int]]:
        visited: set[tuple[int, int]] = set(seeds)
        queue: list[tuple[int, int]] = list(seeds)
        while queue:
            cf, ca = queue.pop()
            za0, za1 = air_lists[cf][ca]
            for nf in neighbors[cf]:
                for na, (zb0, zb1) in enumerate(air_lists[nf]):
                    if (nf, na) in visited:
                        continue
                    if max(za0, zb0) < min(za1, zb1) - 1e-4:
                        visited.add((nf, na))
                        queue.append((nf, na))
        return visited

    if len(active_faces) >= 2:
        n_af = len(active_faces)
        face_air: list[list[tuple[float, float]]] = []
        for f_idx, ivs in enumerate(face_intervals):
            airs: list[tuple[float, float]] = [(-1e9, float(ivs[0][0]))]
            for k in range(len(ivs) - 1):
                airs.append((float(ivs[k][1]), float(ivs[k + 1][0])))
            airs.append((float(ivs[-1][1]), 1e9))
            face_air.append(airs)

        face_neighbors: list[set[int]] = [set() for _ in range(n_af)]
        face_is_exterior_edge = [False] * n_af
        for ek, adj_list in edge_adj.items():
            if len(adj_list) == 1:
                face_is_exterior_edge[adj_list[0][0]] = True
            elif len(adj_list) == 2:
                fa, fb = adj_list[0][0], adj_list[1][0]
                if fa != fb:
                    face_neighbors[fa].add(fb)
                    face_neighbors[fb].add(fa)

        seeds_air: list[tuple[int, int]] = []
        for f_idx in range(n_af):
            # Top sky air interval is always exterior
            seeds_air.append((f_idx, len(face_air[f_idx]) - 1))
            # Bottom subterranean/ground air interval is exterior (below solid foundation)
            if face_is_exterior_edge[f_idx] or float(face_intervals[f_idx][0][0]) <= face_t_minmax[f_idx][1] + 0.5:
                seeds_air.append((f_idx, 0))
            # Any air interval on a face touching the exterior group boundary is exterior-reachable
            if face_is_exterior_edge[f_idx]:
                for a_i in range(len(face_air[f_idx])):
                    seeds_air.append((f_idx, a_i))

        visited_air = _run_air_bfs(face_air, face_neighbors, seeds_air)

        # Any unvisited finite air interval is a completely sealed internal hollow cavity!
        for f_idx in range(n_af):
            sealed_gaps: list[tuple[float, float]] = []
            for a_i, (za0, za1) in enumerate(face_air[f_idx]):
                if (f_idx, a_i) not in visited_air and za0 > -1e8 and za1 < 1e8 and za1 > za0 + 1e-4:
                    sealed_gaps.append((za0, za1))
            if sealed_gaps:
                vol_before = sum(face_exact_areas[f_idx] * (t - b) for b, t in face_intervals[f_idx])
                face_intervals[f_idx] = merge_intervals_1d(face_intervals[f_idx] + sealed_gaps)
                vol_after = sum(face_exact_areas[f_idx] * (t - b) for b, t in face_intervals[f_idx])
                changes.append(
                    GeometryChangeRecord(
                        group_id=group_id,
                        operation="sealed_internal_cavity_filled",
                        reason="internal_air_pocket_unreachable_from_exterior",
                        threshold="3d_exterior_air_bfs",
                        affected_source_ids=face_source_ids[f_idx],
                        area_before_m2=face_exact_areas[f_idx],
                        area_after_m2=face_exact_areas[f_idx],
                        volume_before_m3=vol_before,
                        volume_after_m3=vol_after,
                        holes_before=0,
                        holes_after=0,
                        elevation_delta_m=0.0,
                        changes_physical_connectivity=False,
                        original_wkb=active_faces[f_idx].wkb,
                        resulting_wkb=active_faces[f_idx].wkb,
                    )
                )

        # Policy-gated sub-soffit enclosed-void fill unified with above-ground 3D exterior-air BFS:
        # only fills an elevated sub-soffit pocket when strictly unreachable from exterior above-ground
        # airflow (never fills exterior-reachable elevated courtyards or rings with open clearance/doorways).
        if repair_policy.allow_enclosed_void_fill:
            atomic_clr = float(repair_policy.atomic_soffit_clearance_m)
            ag_air: list[list[tuple[float, float]]] = []
            has_sub_soffit = [False] * n_af
            snapshot_grounded_bot: dict[int, float] = {}
            for f_idx, ivs in enumerate(face_intervals):
                f_tmin, f_tmax = face_t_minmax[f_idx]
                f_tmin_f = float(f_tmin)
                b0_f = float(ivs[0][0])
                airs_ag: list[tuple[float, float]] = []
                if b0_f > float(f_tmax) + atomic_clr:
                    airs_ag.append((f_tmin_f, b0_f))
                    has_sub_soffit[f_idx] = True
                else:
                    snapshot_grounded_bot[f_idx] = b0_f
                for k in range(len(ivs) - 1):
                    lo_a = max(float(ivs[k][1]), f_tmin_f)
                    hi_a = float(ivs[k + 1][0])
                    if hi_a > lo_a + 1e-4:
                        airs_ag.append((lo_a, hi_a))
                airs_ag.append((max(float(ivs[-1][1]), f_tmin_f), 1e9))
                ag_air.append(airs_ag)

            ag_seeds: list[tuple[int, int]] = []
            for f_idx in range(n_af):
                # Sky above every face is exterior
                ag_seeds.append((f_idx, len(ag_air[f_idx]) - 1))
                # Every above-ground air interval on a face touching the exterior group boundary is exterior
                if face_is_exterior_edge[f_idx]:
                    for a_i in range(len(ag_air[f_idx])):
                        ag_seeds.append((f_idx, a_i))

            visited_ag = _run_air_bfs(ag_air, face_neighbors, ag_seeds)
            unreached_sub_soffits = [
                f_idx
                for f_idx in range(n_af)
                if has_sub_soffit[f_idx] and face_bnd_edges[f_idx] and (f_idx, 0) not in visited_ag
            ]
            for f_idx in unreached_sub_soffits:
                ivs = face_intervals[f_idx]
                b0 = ivs[0][0]
                f_tmin, _f_tmax = face_t_minmax[f_idx]
                collar_bots = [snapshot_grounded_bot[nf] for nf in face_neighbors[f_idx] if nf in snapshot_grounded_bot]
                base_z = canon_f32(min(collar_bots + [canon_f32(f_tmin - repair_policy.embed_target_m)]))
                vol_before = sum(face_exact_areas[f_idx] * (t - b) for b, t in ivs)
                face_intervals[f_idx] = merge_intervals_1d(ivs + [(base_z, b0)])
                vol_after = sum(face_exact_areas[f_idx] * (t - b) for b, t in face_intervals[f_idx])
                changes.append(
                    GeometryChangeRecord(
                        group_id=group_id,
                        operation="enclosed_void_filled",
                        reason="elevated_void_unreachable_from_exterior_above_ground",
                        threshold="above_ground_3d_exterior_air_bfs",
                        affected_source_ids=face_source_ids[f_idx],
                        area_before_m2=face_exact_areas[f_idx],
                        area_after_m2=face_exact_areas[f_idx],
                        volume_before_m3=vol_before,
                        volume_after_m3=vol_after,
                        holes_before=0,
                        holes_after=0,
                        elevation_delta_m=float(base_z - b0),
                        changes_physical_connectivity=True,
                        original_wkb=active_faces[f_idx].wkb,
                        resulting_wkb=active_faces[f_idx].wkb,
                    )
                )

    if repair_policy.allow_edge_pinch_lowering:
        lower_m = float(repair_policy.edge_pinch_lower_m)
        for _pass in range(2):
            changed_h = False
            for ek, adj_list in edge_adj.items():
                if len(adj_list) != 2:
                    continue
                fL, fR = adj_list[0][0], adj_list[1][0]
                for fa, fb in ((fL, fR), (fR, fL)):
                    iva, ivb = face_intervals[fa], face_intervals[fb]
                    for idx_b, (bb, tb) in enumerate(ivb):
                        if not any(abs(ta - bb) <= 1e-4 for _ba, ta in iva):
                            continue
                        if (not interval_contains(iva, bb + 1e-3)) and (not interval_contains(ivb, bb - 1e-3)):
                            new_bb = canon_f32(bb - lower_m)
                            f_tmin_b, f_tmax_b = face_t_minmax[fb]
                            if float(bb) > f_tmax_b + 0.5 and float(new_bb) <= f_tmax_b + 0.25:
                                new_bb = canon_f32(f_tmin_b - repair_policy.embed_target_m)
                            vol_before = sum(face_exact_areas[fb] * (t - b) for b, t in ivb)
                            ivb_new = list(ivb)
                            ivb_new[idx_b] = (new_bb, tb)
                            face_intervals[fb] = merge_intervals_1d(ivb_new)
                            vol_after = sum(face_exact_areas[fb] * (t - b) for b, t in face_intervals[fb])
                            changes.append(
                                GeometryChangeRecord(
                                    group_id=group_id,
                                    operation="edge_pinch_bottom_lowered",
                                    reason="chessboard_horizontal_edge_pinch_resolution",
                                    threshold=f"lower_m={lower_m:.3f}m",
                                    affected_source_ids=face_source_ids[fb],
                                    area_before_m2=face_exact_areas[fb],
                                    area_after_m2=face_exact_areas[fb],
                                    volume_before_m3=vol_before,
                                    volume_after_m3=vol_after,
                                    holes_before=0,
                                    holes_after=0,
                                    elevation_delta_m=float(new_bb - bb),
                                    changes_physical_connectivity=True,
                                    original_wkb=active_faces[fb].wkb,
                                    resulting_wkb=active_faces[fb].wkb,
                                )
                            )
                            changed_h = True
                            break
            if not changed_h:
                break

    # Stage 4: Frozen wall poles & triangulation
    wall_bands: list[tuple[int, int, float, float, int]] = []
    poles: list[set[float]] = [set() for _ in range(len(xy_list))]
    v_ref = sum(
        face_exact_areas[f_idx] * (float(t) - float(b))
        for f_idx, ivs in enumerate(face_intervals)
        for b, t in ivs
    )

    for (u, v), adj_list in edge_adj.items():
        if len(adj_list) > 2:
            return SteppedShellResult(
                ok=False, error="planar_edge_degree_gt_2", pinch_xy=[xy_list[u], xy_list[v]]
            )
        left_f = right_f = None
        for f_idx, sgn in adj_list:
            if sgn == +1:
                if left_f is not None:
                    return SteppedShellResult(
                        ok=False, error="duplicate_left_face", pinch_xy=[xy_list[u], xy_list[v]]
                    )
                left_f = f_idx
            else:
                if right_f is not None:
                    return SteppedShellResult(
                        ok=False, error="duplicate_right_face", pinch_xy=[xy_list[u], xy_list[v]]
                    )
                right_f = f_idx

        iv_L = face_intervals[left_f] if left_f is not None else []
        iv_R = face_intervals[right_f] if right_f is not None else []
        z_pts = sorted({z for iv in (iv_L, iv_R) for pair in iv for z in pair})
        if len(z_pts) < 2:
            continue

        slabs: list[tuple[float, float, int]] = []
        for k in range(len(z_pts) - 1):
            za, zb = z_pts[k], z_pts[k + 1]
            if zb - za <= 1e-6:
                continue
            zm = 0.5 * (za + zb)
            occ_L, occ_R = interval_contains(iv_L, zm), interval_contains(iv_R, zm)
            if occ_L == occ_R:
                continue
            side = +1 if occ_L else -1
            if slabs and slabs[-1][2] == side and abs(slabs[-1][1] - za) <= 1e-6:
                slabs[-1] = (slabs[-1][0], zb, side)
            else:
                slabs.append((za, zb, side))

        ell = math.hypot(xy_list[v][0] - xy_list[u][0], xy_list[v][1] - xy_list[u][1])
        for za, zb, side in slabs:
            wall_bands.append((u, v, za, zb, side))
            poles[u].add(za)
            poles[u].add(zb)
            poles[v].add(za)
            poles[v].add(zb)
            if ell > 1e-4:
                dh = zb - za
                nsub = min(
                    repair_policy.max_wall_subdiv,
                    max(1, int(math.ceil(dh / (repair_policy.max_wall_ar * ell)))),
                )
                if nsub > 1:
                    for s in range(1, nsub):
                        zs = canon_f32(za + s * dh / nsub)
                        if za < zs < zb:
                            poles[u].add(zs)
                            poles[v].add(zs)

    frozen_poles = [sorted(p) for p in poles]
    tris_out = []
    roles_out = []
    n_soffit_tris = 0
    planar_evidence: list[dict[str, Any]] = []

    for f_idx, ivs in enumerate(face_intervals):
        cap_tris = face_cap_tris_2d[f_idx]
        _f_tmin, f_tmax = face_t_minmax[f_idx]
        planar_evidence.append(
            {
                "area_m2": float(face_exact_areas[f_idx]),
                "intervals": [[float(b), float(t)] for b, t in ivs],
            }
        )
        for b, t in ivs:
            is_soffit = float(b) > (f_tmax + 0.1)
            bot_role = ROLE_SOFFIT if is_soffit else ROLE_FOUNDATION_BOTTOM
            if is_soffit:
                n_soffit_tris += len(cap_tris)
            for a_id, b_id, c_id in cap_tris:
                ax, ay = xy_list[a_id]
                bx, by = xy_list[b_id]
                cx, cy = xy_list[c_id]
                tris_out.append(((ax, ay, t), (bx, by, t), (cx, cy, t)))
                roles_out.append(ROLE_ROOF)
                tris_out.append(((ax, ay, b), (cx, cy, b), (bx, by, b)))
                roles_out.append(bot_role)

    for u, v, za, zb, side in wall_bands:
        U = [z for z in frozen_poles[u] if za - 1e-7 <= z <= zb + 1e-7]
        V = [z for z in frozen_poles[v] if za - 1e-7 <= z <= zb + 1e-7]
        if len(U) < 2 or len(V) < 2:
            return SteppedShellResult(
                ok=False, error="empty_wall_pole_slice", pinch_xy=[xy_list[u], xy_list[v]]
            )
        ux, uy = xy_list[u]
        vx, vy = xy_list[v]
        i = j = 0
        nu, nv = len(U), len(V)
        while i < nu - 1 or j < nv - 1:
            if j == nv - 1 or (i < nu - 1 and U[i + 1] <= V[j + 1]):
                p0, p1, p2 = (ux, uy, U[i]), (vx, vy, V[j]), (ux, uy, U[i + 1])
                i += 1
            else:
                p0, p1, p2 = (ux, uy, U[i]), (vx, vy, V[j]), (vx, vy, V[j + 1])
                j += 1
            tris_out.append((p0, p1, p2) if side == +1 else (p0, p2, p1))
            roles_out.append(ROLE_FACADE)

    verts_f32 = np.asarray(tris_out, dtype=np.float32)
    topo = verify_shell_topology_internal(
        verts_f32,
        expected_volume_m3=v_ref,
        ar_limit=repair_policy.ar_limit,
        min_angle_deg=repair_policy.min_angle_deg,
    )
    if not topo["ok"]:
        return SteppedShellResult(
            ok=False,
            error=topo["error"],
            pinch_xy=topo.get("pinch_xy", []),
            geometry_changes=changes,
            cross_source_contests=cross_source_contests,
        )

    recs = pack_stl_records(verts_f32)
    roles_arr = np.asarray(roles_out, dtype=np.uint8)
    fp_union = unary_union(active_faces)
    z_bot_min = float(verts_f32[:, :, 2].min())
    z_top_max = float(verts_f32[:, :, 2].max())

    # End-to-end input-vs-output footprint fidelity audit
    raw_valid_geoms = [
        m["geom"] if m["geom"].is_valid else make_valid(m["geom"])
        for m in members
        if m.get("geom") is not None and not m["geom"].is_empty
    ]
    raw_union = unary_union(raw_valid_geoms) if raw_valid_geoms else fp_union
    in_area = float(raw_union.area)
    out_area = float(fp_union.area)
    area_diff = abs(out_area - in_area)
    fp_drift_frac = area_diff / max(in_area, 1e-9)
    try:
        fp_sym_area = float(fp_union.symmetric_difference(raw_union).area)
    except Exception:
        try:
            fp_sym_area = float(make_valid(fp_union).symmetric_difference(make_valid(raw_union)).area)
        except Exception:
            return SteppedShellResult(
                ok=False,
                error="footprint_fidelity_symdiff_failed",
                geometry_changes=changes,
                cross_source_contests=cross_source_contests,
            )
    fp_sym_frac = fp_sym_area / max(in_area, 1e-9)

    auth_ops = (
        "hole_dropped",
        "ghost_skirt_suppressed",
        "pinch_relief_cut",
        "enclosed_void_filled",
        "footprint_simplified",
    )
    authorized_area_delta = sum(abs(float(c.area_after_m2) - float(c.area_before_m2)) for c in changes if c.operation in auth_ops)
    has_auth_area_change = any(c.operation in auth_ops for c in changes)
    unexplained_area_diff = max(0.0, area_diff - authorized_area_delta)
    unexplained_sym_area = max(0.0, fp_sym_area - authorized_area_delta)
    unexplained_drift_frac = unexplained_area_diff / max(in_area, 1e-9)
    unexplained_sym_frac = unexplained_sym_area / max(in_area, 1e-9)

    area_cap = max(repair_policy.max_simplify_area_drift_frac, 0.005)
    sym_cap = max(2.0 * area_cap, 0.015)
    if (
        (unexplained_area_diff > 0.25 and unexplained_drift_frac > area_cap)
        or (unexplained_sym_area > 0.35 and unexplained_sym_frac > sym_cap)
    ):
        return SteppedShellResult(
            ok=False,
            error=(
                f"footprint_fidelity_drift_exceeded("
                f"unexplained_area={unexplained_drift_frac * 100.0:.2f}%,"
                f"unexplained_sym={unexplained_sym_frac * 100.0:.2f}%)"
            ),
            geometry_changes=changes,
            cross_source_contests=cross_source_contests,
        )

    if area_diff > 1e-3 and not has_auth_area_change:
        changes.append(
            GeometryChangeRecord(
                group_id=group_id,
                operation="planar_quantization_cleanup",
                reason="xy_grid_quantization_or_planar_partition_delta",
                threshold=f"xy_grid={xy_grid:.6f}m",
                affected_source_ids=tuple(sorted({str(m.get("src_id", "")) for m in members})),
                area_before_m2=in_area,
                area_after_m2=out_area,
                volume_before_m3=float(v_ref * (in_area / max(out_area, 1e-9))),
                volume_after_m3=float(v_ref),
                holes_before=0,
                holes_after=0,
                elevation_delta_m=0.0,
                changes_physical_connectivity=False,
                original_wkb=raw_union.wkb,
                resulting_wkb=fp_union.wkb,
            )
        )

    member_records = [
        {
            **{k: v for k, v in m.items() if k != "geom"},
            "src_id": str(m.get("src_id", "")),
            "source": str(m.get("source", "")),
            "height_m": float(m.get("height_m", 0.0)),
            "min_height_m": float(m.get("min_height_m", 0.0) or 0.0),
            "raw_min_height_m": float(m.get("raw_min_height_m", m.get("min_height_m", 0.0)) or 0.0),
            "is_part": bool(m.get("is_part", False)),
        }
        for m in members
    ]

    # Compute tall_height_supported strictly from members winning the actual highest exposed roof
    # (never credit a lower buried member merely within 0.5 m of z_top_max).
    contributing_tall_indices: set[int] = set()
    roof_top_tol_m = max(1e-4, 1e-6 * abs(float(z_top_max)))
    for f_idx, ivs in enumerate(face_intervals):
        if not ivs or not face_winner_indices[f_idx]:
            continue
        face_top = float(ivs[-1][1])
        if face_top < z_top_max - roof_top_tol_m:
            continue
        win_tops = [
            (k, float(roof_f_map.get(canon_f32(member_intervals[k][1]), member_intervals[k][1])))
            for k in face_winner_indices[f_idx]
        ]
        max_win_top = max(mt for _k, mt in win_tops)
        for k, mt in win_tops:
            if mt >= max_win_top - roof_top_tol_m:
                contributing_tall_indices.add(k)
    tall_supported = (
        any(
            bool(member_dicts[k].get("height_supported", True))
            and not bool(member_dicts[k].get("height_plausibility_flagged", False))
            for k in contributing_tall_indices
        )
        if contributing_tall_indices
        else False
    )

    artifact = GroupMeshArtifact(
        group_id=group_id,
        recs=recs,
        roles=roles_arr,
        signed_volume_m3=float(topo["signed_volume_m3"]),
        expected_volume_m3=float(v_ref),
        ground_reference_m=float(group_t_ref),
        embedding_target_m=float(repair_policy.embed_target_m),
        geometry_policy=repair_policy.profile.value,
        member_count=len(members),
        z_bot_m=z_bot_min,
        z_top_m=z_top_max,
        has_elevated_soffit=(n_soffit_tris > 0),
        tall_height_supported=tall_supported,
        n_bad_quality_tris=int(topo["n_bad_quality_tris"]),
        max_ar=float(topo["max_ar"]),
        min_angle_deg=float(topo["min_angle_deg"]),
        footprint_wkb=fp_union.wkb,
        input_footprint_area_m2=in_area,
        footprint_area_drift_pct=round(fp_drift_frac * 100.0, 6),
        footprint_sym_diff_pct=round(fp_sym_frac * 100.0, 6),
        planar_evidence=planar_evidence,
        member_records=member_records,
        geometry_changes=changes,
        cross_source_contests=cross_source_contests,
    )
    return SteppedShellResult(
        ok=True,
        artifact=artifact,
        geometry_changes=changes,
        cross_source_contests=cross_source_contests,
    )


def build_stepped_shell_group(
    group_id: str,
    members: list[dict[str, Any]],
    terrain: TerrainSurface,
    *,
    trust_policy: SourceTrustPolicy | None = None,
    repair_policy: GeometryRepairPolicy | None = None,
    ground_reference_method: GroundReferenceMethod = GroundReferenceMethod.SAMPLE_MEDIAN,
) -> SteppedShellResult:
    """Build a verified watertight 2.5D stepped shell with policy-governed recovery and ledger."""
    tp = trust_policy or SourceTrustPolicy()
    rp = repair_policy or GeometryRepairPolicy.urban_explicit()

    res = _build_stepped_shell_attempt(
        group_id,
        members,
        terrain,
        trust_policy=tp,
        repair_policy=rp,
        ground_reference_method=ground_reference_method,
        pinch_cuts=None,
        simplify_tol=0.0,
    )
    if res.ok and res.artifact is not None:
        if (
            rp.allow_quality_simplify
            and res.artifact.n_bad_quality_tris > 0
            and not any(bool(m.get("is_part")) for m in members)
        ):
            res_q = _build_stepped_shell_attempt(
                group_id,
                members,
                terrain,
                trust_policy=tp,
                repair_policy=rp,
                ground_reference_method=ground_reference_method,
                pinch_cuts=None,
                simplify_tol=rp.quality_simplify_tol_m,
            )
            if (
                res_q.ok
                and res_q.artifact is not None
                and res_q.artifact.n_bad_quality_tris < res.artifact.n_bad_quality_tris
            ):
                return res_q
        return res

    # Policy-gated degenerate/CDT/hairpin simplification recovery
    if rp.allow_degenerate_recovery_simplify and (
        "degenerate_tri" in str(res.error or "")
        or "cdt_" in str(res.error or "")
        or "folded_hairpin" in str(res.error or "")
    ):
        for stol in rp.recovery_simplify_tols_m:
            r_s = _build_stepped_shell_attempt(
                group_id,
                members,
                terrain,
                trust_policy=tp,
                repair_policy=rp,
                ground_reference_method=ground_reference_method,
                pinch_cuts=None,
                simplify_tol=stol,
            )
            if r_s.ok:
                return r_s
            res = r_s

    # Policy-gated localized pinch-relief cuts (disabled in strict urban_explicit; enabled & logged in regional)
    if rp.allow_pinch_relief_cuts and res.pinch_xy:
        all_pinches = list(res.pinch_xy)
        for radius, selective, stol in rp.pinch_cut_schedule:
            cuts: list[tuple[Polygon, int | None, float]] = []
            for px, py in all_pinches:
                disc = Point(px, py).buffer(radius, quad_segs=2)
                target_idx = None
                if selective and len(members) >= 2:
                    touching = [i for i, m in enumerate(members) if m["geom"].distance(Point(px, py)) <= 0.15]
                    if len(touching) >= 2:
                        target_idx = min(
                            touching,
                            key=lambda i: (
                                tp.rank_of(str(members[i].get("source", ""))),
                                float(members[i]["height_m"]),
                                float(members[i]["geom"].area),
                            ),
                        )
                cuts.append((disc, target_idx, radius))
            res2 = _build_stepped_shell_attempt(
                group_id,
                members,
                terrain,
                trust_policy=tp,
                repair_policy=rp,
                ground_reference_method=ground_reference_method,
                pinch_cuts=cuts,
                simplify_tol=stol,
            )
            if res2.ok:
                res2.pinch_fixes = len(all_pinches)
                return res2
            for pxy in res2.pinch_xy:
                if pxy not in all_pinches:
                    all_pinches.append(pxy)
            res = res2

    return res
