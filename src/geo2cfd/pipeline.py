"""Offline-reproducible end-to-end Geo2CFD build pipeline (ZERO implicit network access).

Consumes local cached inputs (optionally pinned via ``inputs.lock.json``) and writes the
authoritative canonical artifact bundle + auditable fusion, underground, quarantine, and
attribution reports.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import pathlib
import time
from typing import Any

import numpy as np

from geo2cfd.artifacts import GroupMeshArtifact, write_canonical_artifact_bundle
from geo2cfd.config import ProjectConfig
from geo2cfd.contracts.terrain import TerrainMode
from geo2cfd.fusion import build_group_plans, deduplicate_sources_with_tombstones, fuse_building_heights
from geo2cfd.geometry import build_stepped_shell_group, extract_above_ground_feature_edges, extrude_isolated_prism
from geo2cfd.ingest import (
    FloorHeightModel,
    NormalizedBuildingRecord,
    load_overture_parquet,
    parse_osm_object_graph,
)
from geo2cfd.policies import GeometryRepairPolicy, SourceTrustPolicy, build_domain_spec_from_lonlat
from geo2cfd.terrain import build_flat_terrain, build_terrain_from_raster


@dataclass
class BuildResult:
    output_dir: pathlib.Path
    manifest: dict[str, Any]
    groups_built: int
    groups_quarantined: int
    total_triangles: int
    elapsed_s: float
    audits: dict[str, Any] = field(default_factory=dict)


def _load_lockfile_paths(cfg: ProjectConfig) -> dict[str, Any]:
    lock_p = cfg.resolve_path(cfg.inputs.lockfile)
    if lock_p is None:
        cand = cfg.base_dir / "inputs.lock.json"
        if cand.exists():
            lock_p = cand
    if lock_p is not None and lock_p.exists():
        return json.loads(lock_p.read_text(encoding="utf-8"))
    return {}


def _resolve_input_path(
    cfg: ProjectConfig,
    explicit: str | None,
    lock_data: dict[str, Any],
    lock_key: str,
) -> pathlib.Path | None:
    if explicit:
        return cfg.resolve_path(explicit)
    entry = (lock_data.get("inputs") or {}).get(lock_key)
    if isinstance(entry, dict) and entry.get("path"):
        return cfg.resolve_path(str(entry["path"]))
    return None


def _build_attribution_report(
    cfg: ProjectConfig,
    lock_data: dict[str, Any],
    used_sources: set[str],
    terrain_mode: TerrainMode,
) -> list[dict[str, Any]]:
    report: list[dict[str, Any]] = []
    if any(s.startswith("osm") or s == "overture_osm" for s in used_sources):
        report.append(
            {
                "dataset": "OpenStreetMap",
                "license": "ODbL 1.0",
                "attribution": "© OpenStreetMap contributors (https://www.openstreetmap.org/copyright)",
                "redistribution_note": "Derived structured databases/catalogs may carry ODbL share-alike obligations; do NOT mark derived outputs as MIT.",
            }
        )
    if any(s.startswith("overture") for s in used_sources):
        report.append(
            {
                "dataset": "Overture Maps Buildings",
                "license": "ODbL 1.0 (with upstream source attributions)",
                "attribution": "© Overture Maps Foundation and upstream contributors (https://docs.overturemaps.org/guides/buildings/)",
                "redistribution_note": "Building parts derive from OpenStreetMap; preserve source lineage and applicable ODbL terms.",
            }
        )
    if terrain_mode == TerrainMode.DSM:
        report.append(
            {
                "dataset": "Copernicus DEM / Surface Model",
                "license": "Copernicus Free-Use Terms (check exact raster provenance)",
                "attribution": "© DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA",
                "redistribution_note": "DSM is NOT bare-earth terrain; suitability recorded as unvalidated.",
            }
        )
    for k, entry in (lock_data.get("inputs") or {}).items():
        if isinstance(entry, dict) and entry.get("license"):
            report.append(
                {
                    "lock_key": k,
                    "provider": entry.get("provider"),
                    "release": entry.get("release"),
                    "license": entry.get("license"),
                    "attribution": entry.get("attribution"),
                    "sha256": entry.get("sha256"),
                }
            )
    return report


def build_project(
    cfg: ProjectConfig,
    *,
    offline: bool = True,
    repair_policy: GeometryRepairPolicy | None = None,
    trust_policy: SourceTrustPolicy | None = None,
    output_dir_override: pathlib.Path | None = None,
) -> BuildResult:
    """Execute the complete offline Geo2CFD build pipeline from cached local inputs."""
    if not offline:
        raise ValueError(
            "Implicit network downloads during `build` are disabled by design (Astra §4.1). "
            "Run `geo2cfd fetch <project.yaml>` first, then `geo2cfd build <project.yaml> --offline`."
        )

    t0 = time.perf_counter()
    out_dir = pathlib.Path(output_dir_override) if output_dir_override else (cfg.resolve_path(cfg.output_dir) or (cfg.base_dir / "output"))
    out_dir.mkdir(parents=True, exist_ok=True)

    rp = repair_policy or GeometryRepairPolicy.from_profile(cfg.profile)
    tp = trust_policy or SourceTrustPolicy()
    lock_data = _load_lockfile_paths(cfg)

    # 1. DomainSpec + CRS + float32 precision preflight
    pref_crs = None if cfg.aoi.horizontal_crs.lower() == "auto" else cfg.aoi.horizontal_crs
    domain_spec, crs_sel, prec_report = build_domain_spec_from_lonlat(
        cfg.aoi.lon_min,
        cfg.aoi.lat_min,
        cfg.aoi.lon_max,
        cfg.aoi.lat_max,
        acquisition_halo_m=cfg.aoi.acquisition_halo_m,
        terrain_resolution_m=cfg.terrain.resolution_m,
        preferred_crs=pref_crs,
        origin_policy=cfg.aoi.origin_policy,
        explicit_origin_en=cfg.aoi.explicit_origin_en,
        vertical_offset_m=cfg.aoi.vertical_offset_m,
        vertical_reference=cfg.terrain.vertical_reference,
        boundary_clip_policy=cfg.aoi.boundary_clip_policy,
    )

    # 2. Terrain construction (with P0 DSM guardrail & strict nodata policy)
    if cfg.terrain.mode == TerrainMode.FLAT:
        terrain_surf, terrain_contract = build_flat_terrain(
            domain_spec.requested_aoi_local,
            resolution_m=cfg.terrain.resolution_m,
            constant_elevation_m=cfg.terrain.constant_elevation_m,
            name=f"{cfg.name}_flat",
        )
        terrain_metrics: dict[str, Any] = {"mode": "flat", "constant_elevation_m": cfg.terrain.constant_elevation_m}
    else:
        t_path = _resolve_input_path(cfg, cfg.terrain.path, lock_data, "terrain")
        if t_path is None:
            raise ValueError(
                f"terrain.mode='{cfg.terrain.mode.value}' requires an explicit local raster path "
                f"(missing terrain never silently falls back to flat)."
            )
        terrain_surf, terrain_contract, terrain_metrics = build_terrain_from_raster(
            t_path,
            domain_spec,
            mode=cfg.terrain.mode,
            resolution_m=cfg.terrain.resolution_m,
            explicit_buildings=True,
            experimental_dsm_override=cfg.terrain.experimental_dsm_override,
            nodata_policy=cfg.terrain.nodata_policy,
            elevation_units=cfg.terrain.elevation_units,
            ground_reference_method=cfg.terrain.ground_reference_method,
            name=f"{cfg.name}_{cfg.terrain.mode.value}",
        )

    # 3. Ingestion (OSM object graph + Overture building / building_part)
    fhm = (
        FloorHeightModel.manhattan_profile()
        if cfg.heights.floor_height_profile == "manhattan_nyc_v01"
        else FloorHeightModel()
    )

    pri_b: list[NormalizedBuildingRecord] = []
    pri_p: list[NormalizedBuildingRecord] = []
    sec_b: list[NormalizedBuildingRecord] = []
    sec_p: list[NormalizedBuildingRecord] = []
    tombstones: list[NormalizedBuildingRecord] = []
    uncertain: list[NormalizedBuildingRecord] = []
    ingest_stats: dict[str, Any] = {}

    osm_path = _resolve_input_path(cfg, cfg.inputs.osm_json, lock_data, "osm")
    if osm_path is not None and osm_path.exists():
        osm_payload = json.loads(osm_path.read_text(encoding="utf-8"))
        elems = osm_payload.get("elements", osm_payload) if isinstance(osm_payload, dict) else osm_payload
        osm_res = parse_osm_object_graph(
            elems,
            domain_spec,
            floor_height_model=fhm,
            height_min_m=cfg.heights.min_height_m,
            height_plausibility_max_m=cfg.heights.height_plausibility_max_m,
        )
        pri_b.extend(osm_res.buildings)
        pri_p.extend(osm_res.parts)
        tombstones.extend(osm_res.tombstones)
        uncertain.extend(osm_res.uncertain)
        ingest_stats["osm"] = osm_res.stats

    aoi_bbox = (cfg.aoi.lon_min, cfg.aoi.lat_min, cfg.aoi.lon_max, cfg.aoi.lat_max)
    ov_b_path = _resolve_input_path(cfg, cfg.inputs.overture_buildings, lock_data, "overture_buildings")
    if ov_b_path is not None and ov_b_path.exists():
        ov_b_res = load_overture_parquet(
            ov_b_path,
            domain_spec,
            is_part_dataset=False,
            aoi_lonlat_bbox=aoi_bbox,
            floor_height_model=fhm,
            height_min_m=cfg.heights.min_height_m,
            height_plausibility_max_m=cfg.heights.height_plausibility_max_m,
        )
        sec_b.extend(ov_b_res.buildings)
        tombstones.extend(ov_b_res.tombstones)
        uncertain.extend(ov_b_res.uncertain)
        ingest_stats["overture_buildings"] = ov_b_res.stats

    ov_p_path = _resolve_input_path(cfg, cfg.inputs.overture_parts, lock_data, "overture_parts")
    if ov_p_path is not None and ov_p_path.exists():
        ov_p_res = load_overture_parquet(
            ov_p_path,
            domain_spec,
            is_part_dataset=True,
            aoi_lonlat_bbox=aoi_bbox,
            floor_height_model=fhm,
            height_min_m=cfg.heights.min_height_m,
            height_plausibility_max_m=cfg.heights.height_plausibility_max_m,
        )
        sec_p.extend(ov_p_res.parts)
        tombstones.extend(ov_p_res.tombstones)
        uncertain.extend(ov_p_res.uncertain)
        ingest_stats["overture_parts"] = ov_p_res.stats

    # 4. Underground tombstone suppression + trust-ordered dedup + adaptive height fusion
    dedup_res = deduplicate_sources_with_tombstones(
        pri_b, pri_p, sec_b, sec_p, tombstones, trust_policy=tp
    )
    height_res = fuse_building_heights(
        dedup_res.kept_buildings,
        dedup_res.kept_parts,
        floor_height_model=fhm,
        unresolved_policy=cfg.heights.unresolved_policy,
        min_height_m=cfg.heights.min_height_m,
        run_cv=True,
    )

    # 5. Deterministic grouping & watertight 2.5D shell extrusion
    plans = build_group_plans(height_res.resolved, domain_spec)
    built_artifacts: list[GroupMeshArtifact] = []
    quarantined: list[dict[str, Any]] = []
    used_sources: set[str] = set()

    for plan in plans:
        for m in plan.members:
            used_sources.add(m.record.source)

        if plan.use_isolated_prism_fastpath:
            m0 = plan.members[0]
            r = extrude_isolated_prism(
                plan.group_id,
                {
                    "src_id": m0.record.src_id,
                    "source": m0.record.source,
                    "geom": m0.record.geom,
                    "height_m": m0.height_m,
                    "min_height_m": m0.min_height_m,
                    "is_part": m0.record.is_part,
                },
                terrain_surf,
                repair_policy=rp,
                ground_reference_method=cfg.terrain.ground_reference_method,
            )
            if not r.ok:
                # Fallback to full stepped shell builder before quarantining
                r = build_stepped_shell_group(
                    plan.group_id,
                    [
                        {
                            "src_id": m0.record.src_id,
                            "source": m0.record.source,
                            "geom": m0.record.geom,
                            "height_m": m0.height_m,
                            "min_height_m": m0.min_height_m,
                            "is_part": m0.record.is_part,
                        }
                    ],
                    terrain_surf,
                    trust_policy=tp,
                    repair_policy=rp,
                    ground_reference_method=cfg.terrain.ground_reference_method,
                )
        else:
            r = build_stepped_shell_group(
                plan.group_id,
                [
                    {
                        "src_id": m.record.src_id,
                        "source": m.record.source,
                        "geom": m.record.geom,
                        "height_m": m.height_m,
                        "min_height_m": m.min_height_m,
                        "is_part": m.record.is_part,
                    }
                    for m in plan.members
                ],
                terrain_surf,
                trust_policy=tp,
                repair_policy=rp,
                ground_reference_method=cfg.terrain.ground_reference_method,
            )

        if r.ok and r.artifact is not None:
            built_artifacts.append(r.artifact)
        else:
            quarantined.append(
                {
                    "group_id": plan.group_id,
                    "member_count": len(plan.members),
                    "src_ids": [m.record.src_id for m in plan.members],
                    "error": r.error or "unknown_shell_failure",
                    "pinch_xy": [[round(px, 3), round(py, 3)] for px, py in r.pinch_xy],
                }
            )

    # 6. Extract pure above-ground feature edges
    if built_artifacts:
        all_recs = np.concatenate([g.recs for g in built_artifacts], axis=0)
        all_roles = np.concatenate([g.roles for g in built_artifacts], axis=0)
        f_verts, f_edges, feat_stats = extract_above_ground_feature_edges(all_recs, all_roles, terrain_surf)
    else:
        f_verts = np.empty((0, 3), dtype=np.float64)
        f_edges = np.empty((0, 2), dtype=np.int32)
        feat_stats = {"above_ground_segments": 0, "total_length_m": 0.0}

    attribution = _build_attribution_report(cfg, lock_data, used_sources, cfg.terrain.mode)

    # 7. Write authoritative canonical bundle + audit JSONs
    manifest = write_canonical_artifact_bundle(
        out_dir,
        groups=built_artifacts,
        terrain_surface=terrain_surf,
        terrain_contract=terrain_contract,
        domain_spec=domain_spec,
        feature_verts=f_verts,
        feature_edges=f_edges,
        requested_embed_m=rp.embed_target_m,
        min_acceptable_embed_m=rp.min_acceptable_embed_m,
        attribution=attribution,
    )

    underground_audit = {
        "tombstones_count": len(tombstones),
        "uncertain_count": len(uncertain),
        "suppressed_by_tombstone_count": len(dedup_res.suppressed_by_tombstone),
        "suppressed_records": dedup_res.suppressed_by_tombstone[:200],
    }
    fusion_audit = {
        "crs": crs_sel.__dict__,
        "precision_preflight": prec_report,
        "terrain_metrics": terrain_metrics,
        "ingest_stats": ingest_stats,
        "dedup_stats": dedup_res.stats,
        "height_stats": height_res.stats,
        "height_cv_audit": height_res.cv_audit,
        "feature_stats": feat_stats,
    }
    quarantine_audit = {
        "profile": cfg.profile.value,
        "groups_planned": len(plans),
        "groups_built": len(built_artifacts),
        "groups_quarantined": len(quarantined),
        "quarantined_groups": quarantined,
    }

    (out_dir / "underground_audit.json").write_text(json.dumps(underground_audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "fusion_and_height_audit.json").write_text(json.dumps(fusion_audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "quarantine_audit.json").write_text(json.dumps(quarantine_audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "attribution_report.json").write_text(json.dumps(attribution, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return BuildResult(
        output_dir=out_dir,
        manifest=manifest,
        groups_built=len(built_artifacts),
        groups_quarantined=len(quarantined),
        total_triangles=sum(int(len(g.recs)) for g in built_artifacts),
        elapsed_s=round(time.perf_counter() - t0, 3),
        audits={
            "underground": underground_audit,
            "fusion": fusion_audit,
            "quarantine": quarantine_audit,
        },
    )


__all__ = ["BuildResult", "build_project"]
