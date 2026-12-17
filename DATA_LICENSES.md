# Data Licenses, Attribution, and Redistribution Boundaries

**Geo2CFD's original source code is licensed under the [MIT License](LICENSE).**
**MIT code licensing does NOT automatically apply to downloaded geodata or derived geospatial catalogs.**

Users are solely responsible for complying with the license terms of every upstream dataset they fetch or supply locally.

---

## 1. Component-by-Component Licensing Matrix

| Component / Dataset | Upstream License | Key Obligations & Geo2CFD Treatment |
|---|---|---|
| **Geo2CFD source code & original synthetic test fixtures** | MIT License | Permissive open-source software; original synthetic geometries in `tests/` are original works. |
| **OpenStreetMap (OSM)** | ODbL 1.0 | Requires attribution (`© OpenStreetMap contributors`). Structured derived databases (such as fused Parquet building catalogs) may trigger ODbL share-alike obligations under the [OSMF Produced Work Guideline](https://osmfoundation.org/wiki/Licence/Community_Guidelines/Produced_Work_-_Guideline). |
| **Overture Maps Buildings & Building Parts** | ODbL 1.0 (with upstream source attributions) | Requires attribution and preservation of `sources` lineage. Per [Overture Buildings documentation](https://docs.overturemaps.org/guides/buildings/), `building_part` features originate from OpenStreetMap. |
| **Copernicus DEM GLO-30 (AWS COG)** | Copernicus Free-Use Terms | Requires prescribed attribution: *© DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA*. **Note: GLO-30 is a DSM, not bare-earth terrain.** |
| **FABDEM V1-2** *(optional external local DTM)* | **CC BY-NC-SA 4.0** | **Non-commercial, ShareAlike.** Not bundled and not fetched by Geo2CFD. Combining non-commercial datasets with ODbL-derived data for public redistribution requires an explicit legal compatibility review. |
| **GBA / SinoBF-1 / CMAB / Municipal Datasets** *(optional external local inputs)* | Varies by dataset & release | Not bundled and not fetched by Geo2CFD. Verify each release's exact license and redistribution terms before combining or publishing outputs. |

---

## 2. Derived Artifacts Are NOT Automatically MIT

Every `geo2cfd build` writes a machine-generated `attribution_report.json` alongside `manifest.json`.

- **Fused catalogs (`buildings_catalog.parquet`, `building_members.parquet`, `geometry_changes.parquet`)** contain structured, georeferenced attributes transformed from OSM / Overture inputs and **must NOT be relabeled as MIT**.
- **Exported meshes (`buildings.stl`, `terrain.stl`, `buildings_above.obj`)** may have distinct legal classifications depending on how they are produced and redistributed (e.g., Produced Work vs. Derivative Database under ODbL 1.0); review upstream guidelines before public redistribution.
- **This Git repository** commits only MIT-licensed code, synthetic test fixtures, lightweight verification JSON summaries, and PNG showcase renders. Raw downloaded caches, GeoTIFFs, Parquet catalogs, and STL meshes are excluded via `.gitignore`.
