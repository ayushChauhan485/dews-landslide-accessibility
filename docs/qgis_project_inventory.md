# QGIS Project Inventory

Source project: `WGH Recovered.qgz`

## Extractable from the archive

- `WGH Recovered.qgs` project XML
- `aItXHk_styles.db` embedded QGIS style database
- `baOMkq_styles.db` embedded QGIS style database

## Core files already present in the support folder

These are the files that are most directly reusable for the dynamic CRAI / ML hazard workflow:

- `WGH Final.gpkg`
- `Habitations.gpkg`, `Habitations.shp`, `Habitations.csv`
- `Hab_dist_roads.shp`
- `Roads.shp`, `Roads.csv`, `Roads_Raster.tif`
- `Slope_raster.tif`, `Slope_analysed.tif`, `Masked_slope_raster.tif`
- `WGH_LSZ_H.tif`
- `landslide-susceptibility-wgh.tif`
- `Accessibility Score.shp` and `Accessibility_3_2000.csv`
- `H Score.shp`, `Climate_Score.csv`, `E score.shp`
- `Score.csv`, `Score_updated.csv`
- `Penalized Score.shp`, `Penalized Access Score.csv`, `Penalty.csv`, `Penalty1.csv`, `Penalty2.csv`, `Penalty3.csv`
- `Mode_Statistics_phase1.csv`, `Mode_Statistics_phase2.csv`, `Mode_Statistics_phase3.csv`
- `Phase1_penalty.gpkg`, `Phase2_penalty.gpkg`, `Phase3_penalty.gpkg`
- `Phase1_2 km Buffered Population.csv`, `Phase2_2 km Buffered Population.csv`, `Phase3_2 km Buffered Population.csv`

## Useful service layers already present in the project

These are good candidates for dashboard mapping, network analysis, and accessibility enhancement:

- Health: `Hospitals.shp`, `Hospitals_Clipped.gpkg`, `Hospital Points Reprojected.gpkg`, `HQ_Clipped.gpkg`, `Emergency Points_Clipped.gpkg`
- Education: `Schools.shp`, `School Points Reprojected.gpkg`, `Colleges_Clipped.gpkg`, `Universities_Clipped.gpkg`
- Transport: `Bus Terminals_Clipped.gpkg`, `Public Transport.gpkg`, `Public Transport Points Reprojected.gpkg`, `ISBT_Clipped.gpkg`
- Markets and commerce: `Markets.shp`, `Market_points_reprojected.gpkg`, `Small Industries_Clipped.gpkg`, `EV Stations_Clipped.gpkg`
- Tourism / land customs / border access: `Tourist Points.shp`, `Religious Places.gpkg`, `Land Customs_Clipped.gpkg`, `Border Haats_Clipped.gpkg`, `Airports_Clipped.gpkg`, `Helipads_Clipped.gpkg`
- Administrative / census support: `Meghalaya Census.gpkg`, `Reprojected WGH.gpkg`, `Dissolved Habitation Boundaries.shp`, `Habitation Boundaries.shp`, `Habitation Boundaries with Accessibility.shp`, `Major Habitations.shp`, `Major+Normal Habitations.shp`

## Enhancement layers worth adding to the project

These are not strictly required by the current report, but they will strengthen the dynamic system:

- `Accessibility Heatmap.tif` for a quick visual layer in the dashboard
- `WGH Complete.0.tif` if it is a full-area raster base for derived terrain analysis
- `Roads.csv` / `Highways.csv` if you want attribute-driven network weighting
- `Connected Villages.csv` and `Unconnected Villages.csv` for isolation-risk reporting
- `Training layer.shp` and `Vectorized.shp` for model training or GIS QA
- `Hab_identified.shp` if it stores the identified resilience-desert habitations
- `Habitation Int.csv` if it contains habitation-level intervention metadata
- `Statistics_phase1.gpkg`, `Statistics_phase2.gpkg`, `Statistics_phase3.gpkg` for summary reporting

## What I would prepare next

1. Build a clean geospatial input bundle from the core files above.
2. Standardize them to one CRS, one naming scheme, and one folder layout.
3. Use the service layers to enrich the dashboard and the graph analysis.
4. Keep the enhancement layers as optional overlays so they do not block the main pipeline.

## Important note

The `.qgz` archive does not contain the actual shapefiles, GeoTIFFs, or GeoPackages for most layers. It mainly stores the project definition and styles. The real data lives in the external support folder referenced by the project.