"""Process user-uploaded geospatial files into CRAI predictions.

Accepts minimal inputs (habitations CSV + DEM raster) and derives all 18 features
needed by the pre-trained CRAI model. Optional inputs (LSZ raster, service points)
improve prediction accuracy.
"""

from __future__ import annotations

import math
import tempfile
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from crai_feature_extraction import (
    FEATURE_COLUMNS,
    LSZ_CLASS_MAP,
    SERVICE_CATEGORY_MAP,
    SERVICE_DECAY_KM,
    _fallback_terrain_estimation,
    compute_impedance_cost,
    terrain_vulnerability,
)
from ml_crai_engine import (
    CRAIModelArtifacts,
    get_training_medians,
    load_model_artifacts,
    predict_crai,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TORTUOSITY_FACTOR = 1.4

SERVICE_TYPE_TO_COLUMNS = {
    # Broad categories
    "healthcare": [
        "dist_snapped_hospitals",
        "dist_snapped_hospital_points",
        "dist_snapped_emergency_points",
    ],
    "education": [
        "dist_snapped_school_points",
        "dist_snapped_colleges",
    ],
    "economic": [
        "dist_snapped_market_points",
        "dist_snapped_agriculture_points",
        "dist_snapped_small_industries",
        "dist_snapped_bus_terminals",
        "dist_snapped_public_transport",
    ],
    # Specific types
    "hospital": ["dist_snapped_hospitals", "dist_snapped_hospital_points"],
    "emergency": ["dist_snapped_emergency_points"],
    "school": ["dist_snapped_school_points"],
    "college": ["dist_snapped_colleges"],
    "market": ["dist_snapped_market_points"],
    "agriculture": ["dist_snapped_agriculture_points"],
    "small_industry": ["dist_snapped_small_industries"],
    "bus_terminal": ["dist_snapped_bus_terminals"],
    "public_transport": ["dist_snapped_public_transport"],
}

HABITATION_REQUIRED_COLS = {"latitude", "longitude", "population"}
HABITATION_NAME_ALIASES = {"name", "habitation", "village", "settlement"}

SERVICE_REQUIRED_COLS = {"type", "latitude", "longitude"}

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class UploadedFiles:
    habitations_df: pd.DataFrame
    dem_path: Path | None = None
    lsz_path: Path | None = None
    service_points_df: pd.DataFrame | None = None


@dataclass
class ValidationResult:
    is_valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    summary: str = ""


@dataclass
class ProcessingResult:
    predictions_df: pd.DataFrame
    feature_matrix: pd.DataFrame
    diagnostics: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate_habitations_csv(df: pd.DataFrame) -> ValidationResult:
    """Validate habitations CSV structure and values."""
    errors = []
    warnings = []

    df.columns = [c.strip().lower() for c in df.columns]

    has_name = bool(HABITATION_NAME_ALIASES & set(df.columns))
    if not has_name:
        warnings.append(
            "No name/habitation column found. Habitations will be numbered."
        )

    for col in HABITATION_REQUIRED_COLS:
        if col not in df.columns:
            # Check common aliases
            if col == "latitude" and "lat" in df.columns:
                df.rename(columns={"lat": "latitude"}, inplace=True)
            elif col == "longitude" and ("lon" in df.columns or "lng" in df.columns):
                alias = "lon" if "lon" in df.columns else "lng"
                df.rename(columns={alias: "longitude"}, inplace=True)
            elif col == "latitude" and "y" in df.columns:
                df.rename(columns={"y": "latitude"}, inplace=True)
            elif col == "longitude" and "x" in df.columns:
                df.rename(columns={"x": "longitude"}, inplace=True)
            else:
                errors.append(f"Missing required column: '{col}'")

    if errors:
        return ValidationResult(is_valid=False, errors=errors, warnings=warnings)

    if not pd.api.types.is_numeric_dtype(df["latitude"]):
        errors.append("'latitude' column must be numeric.")
    if not pd.api.types.is_numeric_dtype(df["longitude"]):
        errors.append("'longitude' column must be numeric.")

    if errors:
        return ValidationResult(is_valid=False, errors=errors, warnings=warnings)

    lat_range = df["latitude"].dropna()
    lon_range = df["longitude"].dropna()
    if (lat_range < -90).any() or (lat_range > 90).any():
        errors.append("Latitude values must be between -90 and 90.")
    if (lon_range < -180).any() or (lon_range > 180).any():
        errors.append("Longitude values must be between -180 and 180.")

    if len(df) == 0:
        errors.append("File contains no data rows.")
    elif len(df) < 5:
        warnings.append(f"Only {len(df)} habitations — results may be limited.")

    if (df["population"] < 0).any():
        warnings.append("Some population values are negative; setting to 0.")

    summary = f"{len(df)} habitations | Lat: [{lat_range.min():.3f}, {lat_range.max():.3f}] | Lon: [{lon_range.min():.3f}, {lon_range.max():.3f}]"

    return ValidationResult(
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        summary=summary,
    )


def validate_dem_raster(file_bytes: BytesIO) -> ValidationResult:
    """Validate DEM GeoTIFF."""
    errors = []
    warnings = []

    try:
        import rasterio
    except ImportError:
        warnings.append(
            "rasterio not installed. Terrain will be estimated from coordinates (less accurate)."
        )
        return ValidationResult(
            is_valid=True,
            errors=errors,
            warnings=warnings,
            summary="DEM accepted (will use coordinate-based terrain fallback)",
        )

    try:
        with rasterio.open(file_bytes) as src:
            if src.count < 1:
                errors.append("Raster has no bands.")
            if src.width == 0 or src.height == 0:
                errors.append("Raster has zero dimensions.")
            if src.crs is None:
                warnings.append(
                    "No CRS defined. Assuming EPSG:4326 (WGS84)."
                )
            elif src.crs.to_epsg() != 4326:
                warnings.append(
                    f"CRS is {src.crs}. Will reproject coordinates to match."
                )
            bounds = src.bounds
            summary = (
                f"Size: {src.width}x{src.height} | "
                f"Bounds: [{bounds.left:.3f}, {bounds.bottom:.3f}] to "
                f"[{bounds.right:.3f}, {bounds.top:.3f}]"
            )
    except Exception as e:
        errors.append(f"Cannot open as GeoTIFF: {e}")
        summary = ""

    return ValidationResult(
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        summary=summary,
    )


def validate_service_points_csv(df: pd.DataFrame) -> ValidationResult:
    """Validate service points CSV."""
    errors = []
    warnings = []

    df.columns = [c.strip().lower() for c in df.columns]

    for col in SERVICE_REQUIRED_COLS:
        if col not in df.columns:
            if col == "latitude" and "lat" in df.columns:
                df.rename(columns={"lat": "latitude"}, inplace=True)
            elif col == "longitude" and ("lon" in df.columns or "lng" in df.columns):
                alias = "lon" if "lon" in df.columns else "lng"
                df.rename(columns={alias: "longitude"}, inplace=True)
            else:
                errors.append(f"Missing required column: '{col}'")

    if errors:
        return ValidationResult(is_valid=False, errors=errors, warnings=warnings)

    recognized_types = set(SERVICE_TYPE_TO_COLUMNS.keys())
    user_types = set(df["type"].str.strip().str.lower().unique())
    unrecognized = user_types - recognized_types
    if unrecognized:
        warnings.append(
            f"Unrecognized service types (will be ignored): {sorted(unrecognized)}"
        )

    matched = user_types & recognized_types
    summary = f"{len(df)} service points | Types: {sorted(matched)}"

    return ValidationResult(
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        summary=summary,
    )


def validate_lsz_raster(file_bytes: BytesIO) -> ValidationResult:
    """Validate landslide susceptibility zone GeoTIFF."""
    errors = []
    warnings = []

    try:
        import rasterio
    except ImportError:
        return ValidationResult(
            is_valid=True,
            errors=[],
            warnings=["rasterio not installed. LSZ will default to moderate hazard (0.5)."],
            summary="LSZ accepted (will use default hazard)",
        )

    try:
        with rasterio.open(file_bytes) as src:
            if src.count < 1:
                errors.append("Raster has no bands.")
            sample = src.read(1)
            valid = sample[sample != src.nodata] if src.nodata is not None else sample.ravel()
            if len(valid) > 0:
                vmin, vmax = float(valid.min()), float(valid.max())
                if vmax > 5:
                    warnings.append(
                        f"LSZ values range {vmin}-{vmax}. Expected 1-5. Will normalize."
                    )
            summary = f"Size: {src.width}x{src.height} | Value range: [{vmin:.1f}, {vmax:.1f}]"
    except Exception as e:
        errors.append(f"Cannot open as GeoTIFF: {e}")
        summary = ""

    return ValidationResult(
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        summary=summary,
    )


# ---------------------------------------------------------------------------
# File helpers
# ---------------------------------------------------------------------------


def save_uploaded_raster(file_bytes: BytesIO, suffix: str = ".tif") -> Path:
    """Write uploaded raster bytes to a temporary file."""
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(file_bytes.getvalue())
    tmp.close()
    return Path(tmp.name)


def cleanup_temp_files(*paths: Path) -> None:
    """Remove temporary files safely."""
    for p in paths:
        if p is not None:
            try:
                Path(p).unlink(missing_ok=True)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Core processing
# ---------------------------------------------------------------------------


def _haversine_distance(lat1: np.ndarray, lon1: np.ndarray, lat2: float, lon2: float) -> np.ndarray:
    """Vectorized haversine distance in meters."""
    R = 6_371_000.0
    lat1_r = np.radians(lat1)
    lat2_r = np.radians(lat2)
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)

    a = np.sin(dlat / 2) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return R * c


def sample_terrain_from_dem(
    dem_path: Path, lats: np.ndarray, lons: np.ndarray
) -> dict[str, np.ndarray]:
    """Sample elevation from DEM and derive slope + aspect in-memory."""
    import rasterio
    from rasterio.transform import rowcol

    n = len(lats)
    elevation = np.full(n, np.nan)
    slope_deg = np.full(n, np.nan)
    aspect_deg = np.full(n, np.nan)

    with rasterio.open(dem_path) as src:
        dem_data = src.read(1).astype(np.float64)
        nodata = src.nodata
        if nodata is not None:
            dem_data[dem_data == nodata] = np.nan

        transform = src.transform
        crs = src.crs
        res_x = abs(transform.a)
        res_y = abs(transform.e)

        # Compute slope and aspect from full DEM grid
        dy, dx = np.gradient(dem_data, res_y * 111320, res_x * 111320 * np.cos(np.radians((src.bounds.top + src.bounds.bottom) / 2)))
        slope_grid = np.degrees(np.arctan(np.sqrt(dx ** 2 + dy ** 2)))
        aspect_grid = np.mod(90.0 - np.degrees(np.arctan2(-dy, dx)), 360.0)

        # Coordinate transform if needed
        if crs and crs.to_epsg() != 4326:
            from pyproj import Transformer
            transformer = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
            xs, ys = transformer.transform(lons, lats)
        else:
            xs, ys = lons, lats

        for i in range(n):
            try:
                row, col = rowcol(transform, xs[i], ys[i])
                row, col = int(row), int(col)
                if 0 <= row < src.height and 0 <= col < src.width:
                    elevation[i] = dem_data[row, col]
                    slope_deg[i] = slope_grid[row, col]
                    aspect_deg[i] = aspect_grid[row, col]
            except Exception:
                continue

    return {"elevation": elevation, "slope_deg": slope_deg, "aspect_deg": aspect_deg}


def sample_lsz_raster(
    lsz_path: Path, lats: np.ndarray, lons: np.ndarray
) -> np.ndarray:
    """Sample LSZ raster at habitation coordinates and map to hazard probability."""
    import rasterio
    from rasterio.transform import rowcol

    n = len(lats)
    lsz_class = np.full(n, 0.5)

    with rasterio.open(lsz_path) as src:
        data = src.read(1)
        nodata = src.nodata
        transform = src.transform
        crs = src.crs

        if crs and crs.to_epsg() != 4326:
            from pyproj import Transformer
            transformer = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
            xs, ys = transformer.transform(lons, lats)
        else:
            xs, ys = lons, lats

        # Detect value range for normalization
        valid = data[data != nodata] if nodata is not None else data.ravel()
        vmax = float(valid.max()) if len(valid) > 0 else 5.0

        for i in range(n):
            try:
                row, col = rowcol(transform, xs[i], ys[i])
                row, col = int(row), int(col)
                if 0 <= row < src.height and 0 <= col < src.width:
                    val = data[row, col]
                    if nodata is not None and val == nodata:
                        continue
                    if vmax > 5:
                        # Normalize to 0-1 range
                        lsz_class[i] = float(val) / vmax
                    else:
                        # Standard 1-5 classification
                        lsz_class[i] = LSZ_CLASS_MAP.get(
                            int(round(float(val))), 0.5
                        )
            except Exception:
                continue

    return lsz_class


def compute_service_distances(
    hab_lats: np.ndarray,
    hab_lons: np.ndarray,
    service_points_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute nearest-service distances for each habitation using haversine."""
    service_points_df = service_points_df.copy()
    service_points_df.columns = [c.strip().lower() for c in service_points_df.columns]
    service_points_df["type"] = service_points_df["type"].str.strip().str.lower()

    all_dist_columns = [
        "dist_snapped_hospitals",
        "dist_snapped_hospital_points",
        "dist_snapped_emergency_points",
        "dist_snapped_school_points",
        "dist_snapped_colleges",
        "dist_snapped_market_points",
        "dist_snapped_agriculture_points",
        "dist_snapped_small_industries",
        "dist_snapped_bus_terminals",
        "dist_snapped_public_transport",
    ]

    n = len(hab_lats)
    result = pd.DataFrame(np.nan, index=range(n), columns=all_dist_columns)

    # For each recognized service type, compute distances
    for svc_type, target_cols in SERVICE_TYPE_TO_COLUMNS.items():
        type_points = service_points_df[service_points_df["type"] == svc_type]
        if len(type_points) == 0:
            continue

        svc_lats = type_points["latitude"].values
        svc_lons = type_points["longitude"].values

        # Vectorized: compute distance from each habitation to all points of this type
        # Shape: (n_habitations, n_service_points)
        distances = np.zeros((n, len(svc_lats)))
        for j in range(len(svc_lats)):
            distances[:, j] = _haversine_distance(
                hab_lats, hab_lons, svc_lats[j], svc_lons[j]
            )

        min_dist = distances.min(axis=1) * TORTUOSITY_FACTOR

        for col in target_cols:
            if col in result.columns:
                # Only overwrite if NaN (don't overwrite more specific with broader)
                mask = result[col].isna()
                result.loc[mask, col] = min_dist[mask]

    return result


def build_feature_matrix(uploaded: UploadedFiles) -> tuple[pd.DataFrame, dict]:
    """Build the 18-feature matrix from user uploads."""
    diagnostics: dict = {"features_from_data": [], "features_defaulted": [], "warnings": []}

    hab_df = uploaded.habitations_df.copy()
    hab_df.columns = [c.strip().lower() for c in hab_df.columns]

    # Normalize name column
    name_col = None
    for alias in HABITATION_NAME_ALIASES:
        if alias in hab_df.columns:
            name_col = alias
            break
    if name_col and name_col != "habitation":
        hab_df.rename(columns={name_col: "habitation"}, inplace=True)
    elif name_col is None:
        hab_df["habitation"] = [f"Habitation_{i+1}" for i in range(len(hab_df))]

    # Normalize coordinate columns
    if "lat" in hab_df.columns and "latitude" not in hab_df.columns:
        hab_df.rename(columns={"lat": "latitude"}, inplace=True)
    if "lon" in hab_df.columns and "longitude" not in hab_df.columns:
        hab_df.rename(columns={"lon": "longitude"}, inplace=True)
    if "lng" in hab_df.columns and "longitude" not in hab_df.columns:
        hab_df.rename(columns={"lng": "longitude"}, inplace=True)
    if "y" in hab_df.columns and "latitude" not in hab_df.columns:
        hab_df.rename(columns={"y": "latitude"}, inplace=True)
    if "x" in hab_df.columns and "longitude" not in hab_df.columns:
        hab_df.rename(columns={"x": "longitude"}, inplace=True)

    hab_df["population"] = pd.to_numeric(hab_df["population"], errors="coerce").fillna(0).clip(lower=0)

    lats = hab_df["latitude"].values.astype(float)
    lons = hab_df["longitude"].values.astype(float)
    n = len(hab_df)

    # --- Terrain from DEM ---
    if uploaded.dem_path is not None:
        try:
            terrain = sample_terrain_from_dem(uploaded.dem_path, lats, lons)
            # Check coverage
            valid_count = np.isfinite(terrain["elevation"]).sum()
            if valid_count == 0:
                diagnostics["warnings"].append(
                    "DEM does not cover any habitation coordinates. Using fallback estimates."
                )
                terrain = _terrain_fallback(hab_df)
                diagnostics["features_defaulted"].extend(["elevation", "slope_deg", "aspect_deg"])
            else:
                if valid_count < n:
                    diagnostics["warnings"].append(
                        f"DEM covers {valid_count}/{n} habitations. "
                        f"Remaining {n - valid_count} use fallback estimates."
                    )
                diagnostics["features_from_data"].extend(["elevation", "slope_deg", "aspect_deg"])
        except Exception as e:
            diagnostics["warnings"].append(f"DEM processing failed: {e}. Using fallback.")
            terrain = _terrain_fallback(hab_df)
            diagnostics["features_defaulted"].extend(["elevation", "slope_deg", "aspect_deg"])
    else:
        terrain = _terrain_fallback(hab_df)
        diagnostics["features_defaulted"].extend(["elevation", "slope_deg", "aspect_deg"])

    # --- LSZ from raster ---
    if uploaded.lsz_path is not None:
        try:
            lsz_values = sample_lsz_raster(uploaded.lsz_path, lats, lons)
            diagnostics["features_from_data"].append("lsz_class")
        except Exception as e:
            diagnostics["warnings"].append(f"LSZ processing failed: {e}. Using default 0.5.")
            lsz_values = np.full(n, 0.5)
            diagnostics["features_defaulted"].append("lsz_class")
    else:
        lsz_values = np.full(n, 0.5)
        diagnostics["features_defaulted"].append("lsz_class")

    # --- Service distances ---
    if uploaded.service_points_df is not None and len(uploaded.service_points_df) > 0:
        try:
            svc_dist_df = compute_service_distances(lats, lons, uploaded.service_points_df)
            computed_cols = svc_dist_df.columns[svc_dist_df.notna().any()].tolist()
            diagnostics["features_from_data"].extend(computed_cols)
            defaulted_cols = [c for c in svc_dist_df.columns if c not in computed_cols]
            diagnostics["features_defaulted"].extend(defaulted_cols)
        except Exception as e:
            diagnostics["warnings"].append(f"Service distance computation failed: {e}")
            svc_dist_df = pd.DataFrame(
                np.nan, index=range(n),
                columns=[c for c in FEATURE_COLUMNS if c.startswith("dist_snapped_")],
            )
            diagnostics["features_defaulted"].extend(svc_dist_df.columns.tolist())
    else:
        svc_dist_df = pd.DataFrame(
            np.nan, index=range(n),
            columns=[c for c in FEATURE_COLUMNS if c.startswith("dist_snapped_")],
        )
        diagnostics["features_defaulted"].extend(svc_dist_df.columns.tolist())

    # --- Assemble feature matrix ---
    feature_matrix = pd.DataFrame(index=range(n))
    feature_matrix["population"] = hab_df["population"].values

    # Service distances
    for col in svc_dist_df.columns:
        feature_matrix[col] = svc_dist_df[col].values

    # Terrain
    feature_matrix["elevation"] = terrain["elevation"]
    feature_matrix["slope_deg"] = terrain["slope_deg"]
    feature_matrix["aspect_deg"] = terrain["aspect_deg"]
    feature_matrix["lsz_class"] = lsz_values

    # dist_to_road_m — no good way to derive from DEM alone, will use median
    feature_matrix["dist_to_road_m"] = np.nan
    diagnostics["features_defaulted"].append("dist_to_road_m")

    # Derived features
    slopes = feature_matrix["slope_deg"].fillna(15.0).values
    feature_matrix["terrain_vulnerability"] = np.array([
        terrain_vulnerability(s) for s in slopes
    ])

    dist_road = feature_matrix["dist_to_road_m"].values
    hazard = feature_matrix["lsz_class"].values
    feature_matrix["impedance_cost"] = np.array([
        compute_impedance_cost(
            slopes[i] if np.isfinite(slopes[i]) else 15.0,
            dist_road[i] if np.isfinite(dist_road[i]) else 5000.0,
            hazard[i] if np.isfinite(hazard[i]) else 0.5,
        )
        for i in range(n)
    ])

    if np.isfinite(terrain["elevation"]).any():
        diagnostics["features_from_data"].append("terrain_vulnerability")
        diagnostics["features_from_data"].append("impedance_cost")
    else:
        diagnostics["features_defaulted"].extend(["terrain_vulnerability", "impedance_cost"])

    # --- Fill NaN with training medians ---
    try:
        medians = get_training_medians()
    except FileNotFoundError:
        medians = {}

    for col in FEATURE_COLUMNS:
        if col in feature_matrix.columns:
            nan_count = feature_matrix[col].isna().sum()
            if nan_count > 0 and col in medians:
                feature_matrix[col] = feature_matrix[col].fillna(medians[col])

    # Ensure all required columns exist
    for col in FEATURE_COLUMNS:
        if col not in feature_matrix.columns:
            feature_matrix[col] = medians.get(col, 0.0)

    # Reorder to match model expectation
    feature_matrix = feature_matrix[FEATURE_COLUMNS]

    # Summary
    from_data = len(set(diagnostics["features_from_data"]))
    from_default = len(set(diagnostics["features_defaulted"]))
    diagnostics["summary"] = f"{from_data} features from your data, {from_default} used training defaults"

    return feature_matrix, diagnostics


def _terrain_fallback(hab_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Fallback terrain estimation from coordinates."""
    result = _fallback_terrain_estimation(hab_df)
    return {
        "elevation": result["elevation"].values,
        "slope_deg": result["slope_deg"].values,
        "aspect_deg": result["aspect_deg"].values,
    }


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def run_custom_analysis(uploaded: UploadedFiles) -> ProcessingResult:
    """End-to-end: process uploads → features → predictions."""
    artifacts = load_model_artifacts()

    feature_matrix, diagnostics = build_feature_matrix(uploaded)

    predictions = predict_crai(artifacts, feature_matrix)

    # Assemble results
    hab_df = uploaded.habitations_df.copy()
    hab_df.columns = [c.strip().lower() for c in hab_df.columns]

    # Normalize name column
    name_col = None
    for alias in HABITATION_NAME_ALIASES:
        if alias in hab_df.columns:
            name_col = alias
            break

    results_df = pd.DataFrame()
    if name_col:
        results_df["Habitation"] = hab_df[name_col].values
    else:
        results_df["Habitation"] = [f"Habitation_{i+1}" for i in range(len(hab_df))]

    # Handle coordinate aliases
    if "lat" in hab_df.columns and "latitude" not in hab_df.columns:
        hab_df.rename(columns={"lat": "latitude"}, inplace=True)
    if "lon" in hab_df.columns and "longitude" not in hab_df.columns:
        hab_df.rename(columns={"lon": "longitude"}, inplace=True)
    if "lng" in hab_df.columns and "longitude" not in hab_df.columns:
        hab_df.rename(columns={"lng": "longitude"}, inplace=True)
    if "y" in hab_df.columns and "latitude" not in hab_df.columns:
        hab_df.rename(columns={"y": "latitude"}, inplace=True)
    if "x" in hab_df.columns and "longitude" not in hab_df.columns:
        hab_df.rename(columns={"x": "longitude"}, inplace=True)

    results_df["latitude"] = hab_df["latitude"].values
    results_df["longitude"] = hab_df["longitude"].values
    results_df["population"] = hab_df.get("population", pd.Series([0] * len(hab_df))).values
    results_df["predicted_crai"] = predictions.values

    # Risk stratification
    def _risk_level(crai: float) -> str:
        crai = max(0.0, min(1.0, float(crai)))
        if crai >= 0.50:
            return "Safe"
        elif crai >= 0.30:
            return "Watch"
        elif crai >= 0.15:
            return "Alert"
        else:
            return "Red Alert"

    results_df["risk_level"] = results_df["predicted_crai"].apply(_risk_level)

    return ProcessingResult(
        predictions_df=results_df,
        feature_matrix=feature_matrix,
        diagnostics=diagnostics,
    )
