# Reproducibility Protocol (`REPRODUCIBILITY.md`)

## 1. Strict Acquisition / Computation Decoupling & Lockfile Enforcement

Geo2CFD enforces a four-stage workflow:

```text
geo2cfd fetch project.yaml            # Remote acquisition ONLY -> cached inputs + inputs.lock.json
        ↓
geo2cfd build project.yaml --offline  # Deterministic local build (ZERO network calls; verifies lockfile SHA256/AOI)
        ↓
geo2cfd verify output/ --full         # Independent verification (verifies manifest.artifacts_sha256 + geometry)
        ↓
geo2cfd export output/ --format ...   # Optional compatibility export (e.g., named ASCII STL)
```
### Input safeguards in v0.1.7

Fetch checks the project, local input and destination paths for aliases before creating caches. Temporary files are unique siblings. Cached Overpass tiles undergo the same payload checks as downloaded tiles. A failed tile must be replaced before reuse. STAC discovery resolves relative asset links and rejects paginated catalogs. It assumes one logical Parquet asset per item. Lock schema versions must match `0.1.x` with a numeric patch component. Explicit YAML file digests are checked again against the lock at resolution.

Retain the height audit with any reported CV scores. Only one representative per parent enters spatial validation. Raster pit repair uses world elevations before float32 conversion. The default `roof_pierce_tol_m = 0.05 m` also applies to `shenzhen-v31`. Physical roof penetration above 0.0001 m is counted separately. Only penetration exceeding the engineering tolerance fails the roof check, except under an explicit DSM override.

Leave the optional FABDEM water heuristic off on flat plains, airports and engineered platforms. Low relief can mimic inland water. Use vetted water polygons where available. Only the low-level CRS API supports crossing 180 degrees longitude. YAML projects require a single ordered longitude interval.


Before running any offline build when a lockfile is present or declared, `geo2cfd build --offline` strictly verifies:
1. Lockfile contains a valid 4-element finite numeric `aoi_lonlat` list matching `project.yaml` AOI bounds within `1e-6` deg, and every entry's `aoi_lonlat` (when present) covers the configured project AOI; note that offline builds verify pinned file bytes, AOI coverage, and completeness — they do not re-validate current YAML remote-fetch release/endpoint settings against the lockfile's historical fetch query parameters;
2. Lockfile `inputs` is a non-empty object and every locked entry explicitly declares `completeness.status == "complete"` with zero failures;
3. Every locked input file exists on disk and its recomputed SHA256 matches the lockfile's 64-hex digest verbatim;
4. Every explicit YAML input path (including `terrain.path` and `terrain.water_polygons_geojson`) is pinned in the active lockfile and resolves to the identical file (no unpinned overrides or silent conflicts). `geo2cfd fetch` automatically pins both remotely fetched inputs and any explicit local YAML inputs (such as a local bare-earth DTM or water GeoJSON) into `inputs.lock.json` so hybrid remote + local workflows run `fetch -> build --offline -> verify` in one step without manual lockfile edits. When a water mask is attached, `manifest.terrain.content_sha256` reflects the terrain + water-state payload while `manifest.terrain.stl_sha256` records the serialized STL digest;
5. Missing declared inputs, zero configured building inputs, or builds producing 0 valid building groups / 0 triangles raise an explicit error (`EmptyBuildError`) instead of emitting an unverifiable empty bundle or overwriting an existing valid output directory (pass `--allow-empty-build` only for diagnostic inspection).

When fetching Overture Maps via `geo2cfd fetch`, explicitly pinning `fetch.overture_release` matches the STAC catalog by exact title or URL path segment (never substring matching) and fails closed if absent; `building` and `building_part` collections are likewise matched strictly by exact segment/title with Parquet asset verification, and empty-AOI fetches emit typed 0-row Parquet + complete lockfile entries. All build outputs (canonical artifacts, audit JSONs, optional `terrain.water_state.uint8`, optional `regional_experimental/` directory, ownership marker `.geo2cfd_output_dir`, and final `manifest.json`) are assembled in a staging directory and committed via **staged rename-with-backup rollback** (preventing mixed stale files and restoring previous outputs if moving the staged directory fails; note that replacing an existing directory uses two sequential renames rather than a POSIX single-syscall crash-consistent atomic swap). Before writing or committing, Geo2CFD rejects symlinks, filesystem roots, the project directory, the current working directory, protected input/cache directories (or their ancestors), directories containing VCS/project files (`.git`, `project.yaml`, `inputs.lock.json`, `pyproject.toml`), and any existing non-empty directory lacking `.geo2cfd_output_dir` or an `embedded_solids` `manifest.json`.

---

## 2. Self-Contained MIT Offline Quickstart Benchmark

Because upstream ODbL / Copernicus caches and derived STL/Parquet products are intentionally excluded from Git via `.gitignore`, this repository ships a **100% original, MIT-licensed offline quickstart** at [`examples/synthetic_quickstart/`](examples/synthetic_quickstart/) (`project.yaml`, `synthetic_osm.json`, and `synthetic_lock.json`) that requires **zero network access** and runs in GitHub Actions CI on every push:

```bash
geo2cfd build examples/synthetic_quickstart/project.yaml --offline
geo2cfd verify examples/synthetic_quickstart/output --full --check-trimesh
geo2cfd verify examples/synthetic_quickstart/output --profile strict-quality
```

---

## 3. Two Reproducibility Tiers

1. **Pinned Reference Environment**: Within identical Python, NumPy, SciPy, Shapely/GEOS, PROJ, and GDAL versions on identical locked local inputs, Geo2CFD sorts groups deterministically by `group_id` and produces bit-identical `buildings.stl`, `buildings.roles.uint8`, and `terrain.stl` hashes.
2. **Supported Environment Matrix (Python 3.10–3.12, Windows & Linux, `shapely>=2.1.0`)**: Minor GEOS/CDT library updates across OS/versions may legitimately change valid interior triangulation diagonals. Across the supported matrix, Geo2CFD verifies identical topology (0 boundary/non-manifold/pinch/self-intersection defects), modeled occupancy, signed volume within tolerance, provenance decisions, and grounding clearance.

---

## 4. Historical Baseline vs. Contemporary Public Showcases

- `baselines/shenzhen_v3_1_reference.json` records a read-only historical metadata snapshot (environment versions and 59 artifact SHA256 checksums) of the frozen external Shenzhen v3.1 baseline. Because the restricted historical inputs and derived meshes are not redistributed in this repository, this file serves as a **historical provenance record** rather than an automated live regression check inside public CI.
- Contemporary public showcase recipes (`examples/futian_cbd_public`, `examples/manhattan_midtown`, `examples/hongkong_central_admiralty`, `examples/regional_15km_experimental`) fetch live upstream open data; because OpenStreetMap and Overture Maps evolve over time, fresh `geo2cfd fetch` runs may differ from the snapshot reports archived under `docs/showcases/`.
