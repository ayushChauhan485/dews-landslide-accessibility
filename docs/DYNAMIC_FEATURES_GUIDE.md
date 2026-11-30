# Dynamic Fallback Architecture Guide

This document explains the refactored **Dynamic Fallback Architecture** that replaces hardcoded data paths and mock stubs with flexible, user-configurable alternatives.

## Overview

The refactoring removes all **fake/mock data stubs** and implements intelligent **fallback logic** across four modules:

| Module | Change | Benefit |
|--------|--------|---------|
| **app.py** | Sidebar file uploaders + dynamic fallback | Users can upload custom baseline risk or use pre-computed defaults |
| **network_analysis.py** | CLI argparse for --roads-csv | Process custom road networks or default to project defaults |
| **ml_hazard_engine.py** | CLI argparse for --input-matrix, --output-baseline | Train on custom data and save to custom locations |
| **data_pipeline.py** | CLI argparse for spatial extraction inputs | Extract training data from new districts seamlessly |

---

## 1. Streamlit App (app.py) - Sidebar File Uploaders

### Architecture

```
┌─────────────────────────────────────────────────────────────┐
│ STREAMLIT SIDEBAR: DATA CONFIGURATION                        │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│ 📂 Upload Custom Baseline Risk (GeoParquet or CSV)          │
│    └─→ If user uploads → Read from uploaded file            │
│       Else → Load web_baseline_risk.geoparquet (default)    │
│                                                               │
│ 📂 Upload Custom Road Network (CSV)                         │
│    └─→ If user uploads → Read from uploaded file            │
│       Else → Load DEFAULT_ROADS_TABLE (default)             │
│                                                               │
└─────────────────────────────────────────────────────────────┘
```

### How to Use

#### Option 1: Use Default Pre-Computed Baseline (Recommended)
1. Run the app: `streamlit run app.py`
2. Leave both file uploaders **empty**
3. App automatically loads `web_baseline_risk.geoparquet`

#### Option 2: Upload Custom Baseline Risk
1. Run the app: `streamlit run app.py`
2. In the sidebar, click **"Upload Custom Baseline Risk"**
3. Select a CSV or GeoParquet file with columns: `hazard_probability, x_coord, y_coord` (minimum)
4. App dynamically loads your custom data
5. Map, risk metrics, and Red Alert list all update to reflect custom data

#### Option 3: Upload Custom Road Network
1. In the sidebar, click **"Upload Custom Road Network"**
2. Select a CSV file with columns: `source, target, weight` (minimum)
3. App caches the roads data for future sessions

### Code Example

```python
# Sidebar file uploaders with fallback logic
baseline_upload = st.sidebar.file_uploader("Upload Custom Baseline Risk...", type=["csv", "parquet"])

if baseline_upload is not None:
    baseline_df = pd.read_parquet(baseline_upload)  # Read uploaded file
else:
    baseline_df = load_web_baseline()  # Fallback to default
```

### Key Features

✅ **No Mock Data** - Removed hardcoded `load_demo_habitations()` stub  
✅ **Dynamic Red Alert Export** - Filters actual dataframe for "Red Alert" status  
✅ **Graceful Fallback** - If upload fails, seamlessly reverts to defaults  
✅ **Session Caching** - 24-hour TTL on loaded dataframes  

---

## 2. Road Network Analysis (network_analysis.py) - CLI Flexibility

### Removed
❌ `demo_edges` DataFrame - No longer creates fake road networks for testing

### Added
✅ `argparse` module with `--roads-csv` argument
✅ Fallback to `DEFAULT_ROADS_TABLE` from project_paths
✅ Clear error handling with FileNotFoundError

### How to Use

#### Option 1: Process Default Road Network
```bash
python network_analysis.py
```

- Loads from `DEFAULT_ROADS_TABLE` (configured in project_paths.py)
- Calculates edge vulnerability metrics
- Saves to `DEFAULT_EDGE_VULNERABILITY`

#### Option 2: Process Custom Road Network
```bash
python network_analysis.py --roads-csv /path/to/custom_roads.csv --output-vulnerability /path/to/output.csv
```

**Arguments:**
- `--roads-csv` - Path to CSV file with columns: `source, target, weight, hazard_score` (optional)
- `--output-vulnerability` - Path to save results (default: DEFAULT_EDGE_VULNERABILITY)

### Example CSV Format
```csv
source,target,weight,hazard_score,Rainfall_72h
Node_A,Node_B,1.5,0.2,50
Node_B,Node_C,2.0,0.8,120
Node_C,Node_D,1.0,0.5,75
```

### Error Handling
```
FileNotFoundError: Roads CSV file not found at /path/to/roads.csv
Provide a valid path via --roads-csv or ensure DEFAULT_ROADS_TABLE is configured.
```

---

## 3. ML Training Engine (ml_hazard_engine.py) - Dynamic Training

### Removed
❌ Hardcoded `DEFAULT_TRAINING_MATRIX` loading

### Added
✅ `argparse` with `--input-matrix`, `--output-baseline`, `--roc-plot`  
✅ Clear error messages for missing files  
✅ Flexible model artifact output  

### How to Use

#### Option 1: Train on Default Data (Recommended)
```bash
python ml_hazard_engine.py
```

- Loads `DEFAULT_TRAINING_MATRIX` from project_paths
- Exports baseline to `DERIVED_ROOT / web_baseline_risk.geoparquet`
- Saves ROC curves to `DEFAULT_ROC_PLOT`

#### Option 2: Train on Custom Data
```bash
python ml_hazard_engine.py \
    --input-matrix /path/to/custom_training.csv \
    --output-baseline /path/to/custom_baseline.geoparquet \
    --roc-plot /path/to/custom_roc.png
```

**Arguments:**
- `--input-matrix` - Path to training CSV/Parquet (must include "target" column)
- `--output-baseline` - Where to save web baseline predictions (GeoParquet)
- `--roc-plot` - Where to save ROC curves plot

### Expected Training Data Format

```csv
Elevation,Slope,Aspect,LULC,Distance_to_Road,x_coord,y_coord,target
1200,15,45,2,500,560000,2840000,0
1150,25,90,1,300,560100,2840100,1
1180,10,180,3,1000,560200,2840200,0
```

### Validation
```
✗ FileNotFoundError: Training matrix not found at /path/to/data.csv
  Provide a valid path via --input-matrix or ensure DEFAULT_TRAINING_MATRIX is configured.
```

---

## 4. Spatial Data Extraction (data_pipeline.py) - Dynamic Preprocessing

### Removed
❌ Hardcoded `SamplingConfig` instantiation

### Added
✅ `argparse` for `--occurrence-path`, `--stacked-raster`, `--output-matrix`  
✅ Fallback to project_paths defaults  
✅ Detailed validation for input files  

### How to Use

#### Option 1: Extract Default District Data
```bash
python data_pipeline.py
```

- Loads landslide points from `MINIMUM_FIRST_TRAINING_OCCURRENCE`
- Reads multi-channel raster from `CORE_RASTER_ROOT / stacked_multichannel.tif`
- Saves training matrix to `REPORT_ROOT / training_matrix.geoparquet`

#### Option 2: Extract Data for New District
```bash
python data_pipeline.py \
    --occurrence-path /path/to/new_district_landslides.shp \
    --stacked-raster /path/to/new_district_raster.tif \
    --output-matrix /path/to/new_district_training.geoparquet
```

**Arguments:**
- `--occurrence-path` - Shapefile/GeoJSON with landslide points
- `--stacked-raster` - 5-channel GeoTIFF (Elevation, Slope, Aspect, LULC, Distance_to_Road)
- `--output-matrix` - Output GeoParquet path

### Raster Band Order (Must Match)
```
Band 1: Elevation (meters)
Band 2: Slope (degrees)
Band 3: Aspect (degrees)
Band 4: LULC (land use/land cover code)
Band 5: Distance_to_Road (meters)
```

### Error Handling
```
FileNotFoundError: Occurrence points file not found at /path/to/district.shp
Provide a valid shapefile via --occurrence-path or ensure paths are configured.
```

---

## Complete Workflow Example

### Scenario: Adding a New District (Mizoram)

```bash
# Step 1: Extract training data from Mizoram GIS layers
python data_pipeline.py \
    --occurrence-path ./data/Mizoram_landslides_2020_2023.shp \
    --stacked-raster ./data/Mizoram_stacked_5band.tif \
    --output-matrix ./models/Mizoram_training_matrix.geoparquet

# Step 2: Train XGBoost model on Mizoram data
python ml_hazard_engine.py \
    --input-matrix ./models/Mizoram_training_matrix.geoparquet \
    --output-baseline ./data/Mizoram_web_baseline_risk.geoparquet

# Step 3: Upload baseline to Streamlit app
# Open app.py and upload Mizoram_web_baseline_risk.geoparquet in sidebar

# Step 4: View Mizoram-specific dashboard
streamlit run app.py
# → Upload Mizoram baseline in sidebar → Instant visualization!
```

---

## Migration from Mock Data to Real Data

| Before (Mock) | After (Dynamic) |
|---------------|-----------------|
| `load_demo_habitations()` hardcoded 5 habitations | `st.file_uploader()` accepts any CSV/GeoParquet |
| `demo_edges` DataFrame with 4 nodes | `--roads-csv` argument processes real road networks |
| Hardcoded training matrix path | `--input-matrix` for custom or default training data |
| Hardcoded occurrence points | `--occurrence-path` for any district's landslide points |

---

## Troubleshooting

### Issue: "File not found" error

**Solution:**
```bash
# Check if file exists
ls -la /path/to/your/file.csv

# Use absolute path
python data_pipeline.py --occurrence-path path/to/landslides.shp
```

### Issue: Streamlit app shows "No baseline risk data available"

**Solution:**
1. Ensure `ml_hazard_engine.py` has been executed (generates baseline)
   ```bash
   python ml_hazard_engine.py
   ```

2. Or upload a custom baseline via sidebar:
   - Click "Upload Custom Baseline Risk"
   - Select your CSV/GeoParquet file

### Issue: Training fails with "Missing feature columns"

**Solution:**
Ensure your training CSV includes these columns:
```
Elevation, Slope, Aspect, LULC, Distance_to_Road, target (0/1)
```

---

## Benefits of Dynamic Architecture

✅ **Flexibility** - Use any data source without code changes  
✅ **Scalability** - Support new districts/regions seamlessly  
✅ **Reproducibility** - CLI arguments document exact processing steps  
✅ **No Mock Data** - All code processes real data  
✅ **Graceful Degradation** - Sensible defaults when custom data unavailable  
✅ **User-Friendly** - Sidebar uploads for non-technical stakeholders  

---

## Next Steps

1. **Test with custom data**: Upload a CSV to the Streamlit sidebar
2. **Process new district**: Use `--occurrence-path` in data_pipeline.py
3. **Retrain models**: Use `--input-matrix` in ml_hazard_engine.py
4. **Deploy with confidence**: All code paths validated and documented

---

*This architecture enables your DEWS system to scale across multiple districts with minimal code changes.*
