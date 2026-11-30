# DEWS Pipeline Flowchart

```mermaid
flowchart TD
    A[run_dews.sh] --> B{Dependencies installed?}
    B -- No --> B1[pip install -r requirements.txt]
    B -- Yes --> C{crai_training_matrix.parquet exists?}
    B1 --> C

    C -- No --> D[crai_feature_extraction.py]
    D --> D1[Extract 1,169 habitations from GeoPackage]
    D1 --> D2[Extract service distances from dist_snapped_* layers]
    D2 --> D3[Sample terrain rasters at habitation coordinates]
    D3 --> D4[Compute CRAI targets with corrected AHP weights]
    D4 --> D5[Save crai_training_matrix.parquet]
    C -- Yes --> E[ml_crai_engine.py]
    D5 --> E

    E --> E1[Train RandomForest + XGBoost Regressors]
    E1 --> E2[Spatial K-Fold CV with coordinate blocks]
    E2 --> E3[Diagnostic plots: predicted vs actual, residuals]
    E3 --> E4[SHAP summary for feature importance]
    E4 --> E5[Export web_baseline_crai.parquet]

    E5 --> F[streamlit run app.py]
    F --> F1[Load CRAI predictions for 1,169 habitations]
    F1 --> F2[Monsoon simulator: rainfall stress on CRAI]
    F2 --> F3[4-level risk: Safe/Watch/Alert/Red Alert]
    F3 --> F4[Folium map: habitation markers by risk level]
    F4 --> F5[Export Red Alert priority list CSV]

    G[network_analysis.py] --> G1[Build stressed road graph]
    G1 --> G2[Exponential CRAI degradation under hazard+rainfall]
    G2 --> G3[Edge vulnerability + cut-edge isolation]

    H[climate_regression_pipeline.py] --> H1[Load Climate_Score.csv]
    H1 --> H2[Train RFRegressor + XGBRegressor]
    H2 --> H3[RandomizedSearchCV]
    H3 --> H4[Residual diagnostics]
    H4 --> H5[SHAP global + local explainability]

    F5 -. consumes road vulnerability .-> G3
    D4 -. uses corrected AHP: CR < 0.10 .-> E1
```

## Key Architecture Changes (Phase 2)

| Component | Before | After |
|-----------|--------|-------|
| Training unit | Landslide points (synthetic) | 1,169 habitation points (real) |
| Target variable | Binary landslide class | Continuous CRAI (0-1) |
| Model type | Classification (RF+XGB) | Regression (RF+XGB) |
| Feature source | 5-band raster sampling | GeoPackage distances + rasters |
| AHP weights | CR > 0.10 (invalid) | CR = 0.087 (valid) |
| Data pipeline | `data_pipeline.py` | `crai_feature_extraction.py` |
| ML engine | `ml_hazard_engine.py` | `ml_crai_engine.py` |
