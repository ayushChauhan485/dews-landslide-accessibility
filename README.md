# DEWS - Disaster Emergency Warning System
Climate-Resilient Accessibility and Hazard Intelligence for West Garo Hills, Meghalaya

> Final-year major project, B.Tech Civil Engineering, Punjab Engineering College (Deemed to be University), Chandigarh (Jan–May 2026).

![DEWS dashboard](docs/screenshots/02_tab1_dashboard.png)

> **Data not included.** The raster, vector and tabular inputs (`extraction_bundle/`, about 4 GB) are not part of this repository. See *Data and Inputs* below for the expected layout, or run `generate_demo_data.py` to create a synthetic training table for testing the hazard model.

Last updated: 22 May 2026

## Executive Summary
DEWS is a research-grade civil engineering decision-support system for monsoon-triggered landslide risk and accessibility resilience. The system couples QGIS-based geospatial preparation with Python pipelines for machine learning, network analysis, and a Streamlit dashboard. It produces a Climate-Resilient Accessibility Index (CRAI), hazard baselines, road vulnerability metrics, and intervention planning outputs for emergency operations and infrastructure prioritization.

This repository is structured around a clean extraction bundle that standardizes data handoff, model training, diagnostics, and dashboard outputs. The project supports two complementary ML tracks:
- Landslide hazard classification with a stacked raster training matrix.
- CRAI regression on habitation-level service distance and terrain features.

The dashboard consumes lightweight baseline predictions and can also process custom datasets for new districts.

## Project Objectives
- Convert static hazard and accessibility layers into a dynamic, update-ready analysis stack.
- Train ML models for hazard probability and CRAI scoring.
- Explain model behavior via spatial cross-validation, residual diagnostics, and SHAP.
- Quantify road-network criticality and emergency isolation risk.
- Provide a Web-GIS dashboard for planning, monitoring, and intervention design.

## Study Area and Scope
- Geography: West Garo Hills, Meghalaya, India.
- Coverage: 1,169 habitations in the baseline CRAI dataset.
- Primary hazard: monsoon-triggered landslides.
- Infrastructure focus: road accessibility and service reach under hazard stress.
- Standards referenced in the dashboard: IS 14496:2017 and IEC 61025.

## System Architecture
The workflow is divided into Phase I (QGIS preparation) and Phase II (Python pipelines and dashboard).

```mermaid
flowchart TD
    QGIS[Phase I - QGIS preparation] --> Bundle[Extraction bundle]
    Bundle --> Prep[setup_dews_data.py]
    Prep --> HazardData[data_pipeline.py]
    HazardData --> HazardML[ml_hazard_engine.py]
    Bundle --> CraiExtract[crai_feature_extraction.py]
    CraiExtract --> CraiML[ml_crai_engine.py]
    Bundle --> ClimateML[climate_regression_pipeline.py]
    Bundle --> Network[network_analysis.py]
    HazardML --> BaselineRisk[web_baseline_risk.geoparquet]
    CraiML --> BaselineCrai[web_baseline_crai.parquet]
    BaselineRisk --> App[app.py]
    BaselineCrai --> App
    Network --> App
```

## Data and Inputs

### Extraction bundle layout
```
extraction_bundle/
  core_inputs/
    rasters/
    vector/
    tabular/
    Geopackage/
  enhancement_layers/
    service_points/
    admin_and_context/
  derived_outputs/
    model_artifacts/
    reports/
    maps/
```

### Core required inputs
- GeoPackage: WGH Final.gpkg (habitations, service distance tables, scores)
- Habitation and training layers: Habitations, Training layer
- Roads: Roads shapefile or CSV
- Terrain rasters: DEM, slope, aspect, and derived terrain layers
- Landslide susceptibility (LSZ) raster
- Climate_Score.csv for the climate regression pipeline

### Stacked raster for hazard training (12-feature methodology)
The hazard classification pipeline uses a 12-band stacked raster with this order:
1. Elevation
2. Slope
3. Aspect
4. Curvature
5. TWI
6. Lithology
7. Soil_Texture
8. Distance_to_Faults
9. LULC
10. NDVI
11. Drainage_Density
12. Geological_Susceptibility

### CRAI regression feature set (habitation level)
The CRAI model uses service distances, infrastructure, terrain, and hazard features:
- Service distances: dist_snapped_* columns (healthcare, education, markets, transport)
- Infrastructure: dist_to_road_m, population
- Terrain: elevation, slope_deg, aspect_deg
- Hazard: lsz_class
- Derived: terrain_vulnerability, impedance_cost
- Target: crai_target

### Climate regression feature set
- Features: H_final, T_final, I_norm, Population, Distance Score, Time Score, Rainfall_Intensity
- Target: Climate_Final

## Methodology

### CRAI computation (core index)
CRAI is computed from service accessibility, terrain impedance, and hazard exposure. The AHP service weights are:
- Healthcare: 0.38
- Education: 0.32
- Economic or markets: 0.30

A simplified distance decay is modeled as:
$S = e^{-d / (k \cdot 1000)}$

Impedance weights for travel cost:
- Terrain slope: 0.38
- Distance: 0.35
- Hazard risk: 0.27

### Landslide hazard classification (ml_hazard_engine.py)
- Input: training_matrix.geoparquet from data_pipeline.py
- Models: RandomForestClassifier and XGBClassifier
- Spatial k-fold CV using coordinate blocks to reduce leakage
- Outputs: ROC curves, SHAP summary, web_baseline_risk.geoparquet

### CRAI regression (ml_crai_engine.py)
- Input: crai_training_matrix.parquet from crai_feature_extraction.py
- Models: RandomForestRegressor and XGBRegressor
- Spatial k-fold CV for generalization to nearby blocks
- Outputs: regression diagnostics, SHAP summary, web_baseline_crai.parquet, model artifacts

### Climate regression (climate_regression_pipeline.py)
- Input: Climate_Score.csv
- Models: RandomForestRegressor and XGBRegressor with RandomizedSearchCV
- Outputs: metrics, feature importance, residual diagnostics, SHAP explainability

### Dynamic rainfall stress
Dynamic accessibility is computed with rainfall-triggered stress:

- Antecedent accumulation with decay:
$R_{total} = R_{72h} + \sum_{t=4}^{D} R_{72h} \cdot e^{-\lambda (t - 3)}$

- CRAI stress model (normal regime):
$CRAI_{stressed} = \frac{CRAI_{static}}{(1 + r \cdot s_r)(1 + p \cdot t_r)}$

Where:
- $r$ is rainfall in mm
- $s_r$ is rainfall_sensitivity
- $p$ is hazard_probability
- $t_r$ is a rainfall trigger in [0, 1]

If rainfall exceeds 150mm and hazard_probability > 0.75, an exponential decay regime is applied.

### Risk stratification (dashboard)
CRAI is converted to 4 engineering serviceability levels:
- L1 Safe: 0.50 to 1.00
- L2 Watch: 0.30 to 0.50
- L3 Alert: 0.15 to 0.30
- L4 Critical: 0.00 to 0.15

### Road network vulnerability (network_analysis.py)
- Build a road graph from edges and dynamic weights.
- Compute betweenness centrality and cut edges (bridges).
- Output edge_vulnerability.csv for maintenance prioritization.

### Custom area analysis
- Users can upload habitations CSV and optional DEM, LSZ, and service points.
- The pipeline derives features, fills missing values with training medians, and predicts CRAI using trained models.
- A synthetic road network can be generated if roads are not provided.

## Pipelines and Scripts

| Script | Purpose | Primary Inputs | Outputs |
| --- | --- | --- | --- |
| setup_dews_data.py | Reproject vectors, resolve rasters, stack 12-band GeoTIFF | Support folder GIS inputs | stacked_multichannel.tif, prepared vectors |
| generate_missing_rasters.py | Create Aspect and Distance_to_Road rasters | DEM, roads | Aspect.tif, Distance_to_Road.tif |
| data_pipeline.py | Build hazard training matrix with stratified negatives | Training layer, stacked raster | training_matrix.geoparquet |
| ml_hazard_engine.py | Train hazard classifiers, export web baseline | training_matrix.geoparquet | web_baseline_risk.geoparquet, ROC, SHAP |
| crai_feature_extraction.py | Build CRAI training matrix | WGH Final.gpkg, rasters | crai_training_matrix.parquet |
| ml_crai_engine.py | Train CRAI regressors, export baseline, save artifacts | crai_training_matrix.parquet | web_baseline_crai.parquet, model_artifacts |
| climate_regression_pipeline.py | Surrogate modeling of Climate_Final | Climate_Score.csv | reports, plots, SHAP |
| network_analysis.py | Road network vulnerability | Roads CSV | edge_vulnerability.csv |
| user_upload_pipeline.py | Custom dataset feature derivation and prediction | Uploads | custom predictions and diagnostics |
| app.py | Streamlit dashboard | Baselines, roads, artifacts | Web-GIS UI, exports |
| run_dews.sh | Orchestrates setup and run | .venv, bundle | End to end run |

## Dashboard (app.py)

The Streamlit app is organized into eight engineering-focused tabs:

1. Infrastructure Serviceability
   - KPI dashboard for serviceability and isolation exposure
   - Risk distribution and spatial serviceability map
   - Priority register export

2. Custom Area Analysis
   - Upload habitations CSV (required)
   - Optional DEM, LSZ, service points, and roads
   - CRAI prediction, map, and CSV export

3. Input Layers
   - Preview baseline and custom rasters and vectors
   - On-map layer control, optional EPSG override
   - Custom roads overlay

4. Design Storm Scenarios
   - Rainfall and duration sliders with decay rate
   - Stressed CRAI and risk shift analysis
   - Critical communities list

5. Network Criticality
   - Betweenness centrality and cut edge analysis
   - Maintenance priority table and export

6. Intervention Portfolio
   - Drainage, road, and service interventions
   - CRAI improvement and CAPEX estimates
   - Risk category shift

7. Research Validation
   - Spatial CV metrics from model_metadata.json
   - Regression diagnostic plots and SHAP summary

8. Engineering Methodology
   - AHP weights, standards, and formulas

The app loads baseline predictions from:
- extraction_bundle/derived_outputs/web_baseline_crai.parquet (preferred)
- extraction_bundle/derived_outputs/web_baseline_risk.geoparquet (fallback)

## Outputs and Artifacts

### Derived outputs (extraction_bundle/derived_outputs)
- model_artifacts/
  - xgboost_pipeline.joblib
  - random_forest_pipeline.joblib
  - model_metadata.json
- reports/
  - training_matrix.geoparquet
  - crai_training_matrix.parquet
  - edge_vulnerability.csv
  - regression_model_metrics.csv
  - best_model_params.json
  - feature_importance_matrix.csv
  - regression_summary.txt
- maps/
  - roc_curves.png
  - xgboost_shap_summary.png
  - crai_regression_plots.png
  - crai_shap_summary.png
  - predicted_vs_observed.png
  - residuals_vs_predicted.png
  - error_distribution.png
  - shap_global_importance.png
  - shap_feature_effects.png
  - shap_force_plot_sample0.png
- web_baseline_crai.parquet
- web_baseline_risk.geoparquet

### Dashboard exports
- Serviceability priority register CSV
- Road maintenance priority CSV
- Custom area results CSV

## Running the Project

### 1. Environment setup
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

macOS note for XGBoost:
```
brew install libomp
```

### 2. One-command run (hazard workflow + dashboard)
```
chmod +x run_dews.sh
./run_dews.sh
```

### 3. CRAI workflow (recommended for dashboard baseline)
```
python3 crai_feature_extraction.py
python3 ml_crai_engine.py
streamlit run app.py
```

### 4. Hazard workflow (classification baseline)
```
python3 setup_dews_data.py
python3 data_pipeline.py
python3 ml_hazard_engine.py
```

### 5. Climate regression workflow
```
python3 climate_regression_pipeline.py
```

With custom settings:
```
python3 climate_regression_pipeline.py --input extraction_bundle/core_inputs/tabular/Climate_Score.csv --cv-folds 10 --n-iter 50
```

### 6. Road network analysis
```
python3 network_analysis.py
```

Custom roads:
```
python3 network_analysis.py --roads-csv /path/to/roads.csv --output-vulnerability /path/to/edge_vulnerability.csv
```

### 7. Demo training matrix (optional)
```
python3 generate_demo_data.py
```

## Deployment (Streamlit Cloud)

1. Generate a baseline file locally:
   - For CRAI: run ml_crai_engine.py
   - For hazard: run ml_hazard_engine.py
2. Commit the baseline file or upload to cloud storage.
3. Deploy app.py on Streamlit Cloud.

For a step-by-step guide, see docs/QUICK_START.md.

## Validation and QA
- Spatial k-fold CV avoids spatial autocorrelation bias.
- ROC curves (hazard classification) and residual diagnostics (regression) are generated in maps/.
- SHAP plots provide global and local explainability.

## Reproducibility and Configuration
- Centralized paths in project_paths.py prevent hard-coded path drift.
- Random seeds are fixed in model training routines.
- CLI arguments allow explicit control over inputs and outputs.

## Troubleshooting
- Baseline not found: run ml_crai_engine.py or ml_hazard_engine.py to generate web_baseline files.
- Missing Climate_Score.csv columns: ensure exact column names, including "Distance Score" and "Time Score".
- xgboost libomp error on macOS: install libomp via brew.
- Missing rasters or vectors: run setup_dews_data.py or generate_missing_rasters.py.
- Custom area analysis fails: confirm model_artifacts exist and habitations CSV includes latitude, longitude, population.

## Documentation Index
- docs/QUICK_START.md - deployment workflow
- docs/IMPLEMENTATION_REPORT.md - refactoring and performance report
- docs/REFACTORING_GUIDE.md - architecture changes and code notes
- docs/CODE_CHANGES_REFERENCE.md - side-by-side code changes
- docs/DEPLOYMENT_SUMMARY.md - production readiness checklist
- docs/NEW_FEATURES_GUIDE.md - dashboard feature guide
- docs/DYNAMIC_FEATURES_GUIDE.md - dynamic fallback architecture
- docs/IMPROVEMENTS_IMPLEMENTED.md - UI and methodology upgrades
- docs/UI_UX_ANALYSIS.md - design rationale
- docs/DEWS_pipeline_flowchart.md - workflow diagram
- docs/qgis_project_inventory.md - QGIS layer inventory

## Limitations and Assumptions
- Rainfall stress models are simplified and use a single triggering mechanism.
- Hazard susceptibility depends on the quality of the LSZ raster and terrain inputs.
- Custom area analysis uses training medians for missing features, which may reduce accuracy.
- Network analysis assumes clean road topology and may require preprocessing for large networks.

## License and Data Use
No license file is included. Add a LICENSE and data-use constraints before external distribution. Ensure that any government datasets, raster licensing terms, and third-party service data are respected.

## Credits
- **Ayush** and **Bhupinderjit Singh**: design, data preparation, modelling and dashboard
- **Guide:** Dr. Karan Moolchandani, Department of Civil Engineering, Punjab Engineering College
- Builds on the team's 7th-semester CRAI (Climate-Resilient Accessibility Index) GIS–AHP framework.
