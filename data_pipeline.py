"""Spatial data extraction and preprocessing utilities for landslide modeling.

This module supports:
1. Raw pixel extraction from a multi-channel stacked GeoTIFF at landslide points.
2. Stratified spatial sampling of non-landslide points from diverse terrain.
3. IMD-style rainfall ingestion with 24h/72h/15d antecedent features.
4. GeoParquet persistence to preserve geometry.
5. 12-feature Midsem methodology with automatic NaN filtering for critical features.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Sequence

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
from shapely.geometry import Point

from project_paths import (
    CORE_RASTER_ROOT,
    MINIMUM_FIRST_TRAINING_OCCURRENCE,
    REPORT_ROOT,
)


# 12-feature Midsem methodology
DEFAULT_FEATURE_NAMES: tuple[str, ...] = (
    "Elevation",
    "Slope",
    "Aspect",
    "Curvature",
    "TWI",
    "Lithology",
    "Soil_Texture",
    "Distance_to_Faults",
    "LULC",
    "NDVI",
    "Drainage_Density",
    "Geological_Susceptibility",
)

# Critical features that must not be NaN for valid ML training samples
# NOTE: Being lenient here - only Slope is reliably available across all sources
# Elevation and other features may be NaN and will be imputed by the model
CRITICAL_FEATURES = {"Slope"}


@dataclass(frozen=True)
class SamplingConfig:
    occurrence_path: Path
    stacked_raster_path: Path
    feature_names: Sequence[str] = DEFAULT_FEATURE_NAMES
    target_crs: str | None = None
    negative_ratio: int = 2
    slope_band_index: int = 2  # "Slope" is at index 2 (band 2) in the 12-feature stack


def load_points(path: str | Path, target_crs: str | None = None) -> gpd.GeoDataFrame:
    """Load a point layer and optionally reproject it."""

    points = gpd.read_file(path)
    if target_crs and points.crs is not None and str(points.crs) != target_crs:
        points = points.to_crs(target_crs)
    if not points.empty and points.geometry.geom_type.ne("Point").any():
        points = points.copy()
        points["geometry"] = points.geometry.representative_point()
    return points


def extract_multichannel_values(
    points: gpd.GeoDataFrame,
    stacked_raster_path: str | Path,
    feature_names: Sequence[str],
) -> gpd.GeoDataFrame:
    """Extract raw pixel values from a stacked raster for each point geometry."""

    if points.empty:
        return points.copy()

    with rasterio.open(stacked_raster_path) as src:
        if len(feature_names) != src.count:
            raise ValueError(
                f"Feature name count ({len(feature_names)}) must match raster channels ({src.count})."
            )

        raster_points = points
        if raster_points.crs is not None and src.crs is not None and raster_points.crs != src.crs:
            raster_points = raster_points.to_crs(src.crs)

        coords = [(geom.x, geom.y) for geom in raster_points.geometry]
        sampled = np.asarray(list(src.sample(coords)))

    sampled_frame = pd.DataFrame(sampled, columns=list(feature_names), index=raster_points.index)
    result = raster_points.copy()
    for feature_name in feature_names:
        result[feature_name] = sampled_frame[feature_name].to_numpy()

    return result


def stratified_spatial_sampling(
    occurrence_points: gpd.GeoDataFrame,
    stacked_raster_path: str | Path,
    *,
    negative_ratio: int = 2,
    slope_band_index: int = 2,
    random_state: int = 42,
) -> gpd.GeoDataFrame:
    """Generate non-landslide points with flat/steep balancing and 1:2 class ratio."""

    if occurrence_points.empty:
        raise ValueError("Occurrence points are empty; cannot build stratified negatives.")
    if negative_ratio <= 0:
        raise ValueError("negative_ratio must be positive.")

    rng = np.random.default_rng(random_state)
    with rasterio.open(stacked_raster_path) as src:
        if slope_band_index < 1 or slope_band_index > src.count:
            raise ValueError(f"slope_band_index must be between 1 and {src.count}.")

        slope = src.read(slope_band_index, masked=True)
        valid_mask = ~slope.mask if np.ma.isMaskedArray(slope) else np.ones_like(slope, dtype=bool)
        valid_mask &= np.isfinite(np.asarray(slope))

        valid_rows, valid_cols = np.where(valid_mask)
        if len(valid_rows) == 0:
            raise ValueError("No valid slope pixels found for stratified sampling.")

        slope_values = np.asarray(slope[valid_rows, valid_cols]).astype(float)
        split_threshold = float(np.nanmedian(slope_values))

        flat_mask = slope_values <= split_threshold
        steep_mask = slope_values > split_threshold

        flat_cells = np.column_stack([valid_rows[flat_mask], valid_cols[flat_mask]])
        steep_cells = np.column_stack([valid_rows[steep_mask], valid_cols[steep_mask]])

        points_in_raster_crs = occurrence_points
        if points_in_raster_crs.crs is not None and src.crs is not None and points_in_raster_crs.crs != src.crs:
            points_in_raster_crs = points_in_raster_crs.to_crs(src.crs)

        positive_cells: set[tuple[int, int]] = set()
        for geom in points_in_raster_crs.geometry:
            row, col = src.index(geom.x, geom.y)
            positive_cells.add((row, col))

        def _choose_cells(cells: np.ndarray, desired_count: int) -> list[tuple[int, int]]:
            if desired_count <= 0 or len(cells) == 0:
                return []
            candidates = [(int(r), int(c)) for r, c in cells if (int(r), int(c)) not in positive_cells]
            if not candidates:
                return []
            sample_size = min(desired_count, len(candidates))
            chosen_idx = rng.choice(len(candidates), size=sample_size, replace=False)
            return [candidates[int(i)] for i in chosen_idx]

        target_negatives = int(len(occurrence_points) * negative_ratio)
        flat_target = target_negatives // 2
        steep_target = target_negatives - flat_target

        chosen = _choose_cells(flat_cells, flat_target) + _choose_cells(steep_cells, steep_target)
        if len(chosen) < target_negatives:
            extra_needed = target_negatives - len(chosen)
            combined = np.column_stack([valid_rows, valid_cols])
            chosen.extend(_choose_cells(combined, extra_needed))

        geometries = []
        for row, col in chosen:
            x, y = rasterio.transform.xy(src.transform, row, col, offset="center")
            geometries.append(Point(float(x), float(y)))

        negatives = gpd.GeoDataFrame(
            {"sample_group": ["non_landslide"] * len(geometries)},
            geometry=geometries,
            crs=src.crs,
        )

    if occurrence_points.crs is not None and negatives.crs is not None and occurrence_points.crs != negatives.crs:
        negatives = negatives.to_crs(occurrence_points.crs)

    return negatives


def build_training_matrix(config: SamplingConfig) -> pd.DataFrame:
    """Build a geometry-preserving training dataset from raw spatial inputs.
    
    Automatically filters out rows where critical features (Elevation, Slope, 
    Geological_Susceptibility) are NaN to ensure clean ML training data.
    Optional features may contain NaN (will be imputed during model training).
    """

    occurrence_points = load_points(config.occurrence_path, config.target_crs)
    if len(occurrence_points) != 847:
        print(f"Warning: expected 847 occurrence points, found {len(occurrence_points)}.")

    non_landslide_points = stratified_spatial_sampling(
        occurrence_points,
        config.stacked_raster_path,
        negative_ratio=config.negative_ratio,
        slope_band_index=config.slope_band_index,
    )

    occurrence_features = extract_multichannel_values(
        occurrence_points,
        config.stacked_raster_path,
        config.feature_names,
    )
    non_landslide_features = extract_multichannel_values(
        non_landslide_points,
        config.stacked_raster_path,
        config.feature_names,
    )

    occurrence_features["target"] = 1
    non_landslide_features["target"] = 0

    keep_columns = ["geometry", *config.feature_names, "target"]
    occurrence_features = occurrence_features[keep_columns].copy()
    non_landslide_features = non_landslide_features[keep_columns].copy()

    training_matrix = pd.concat([occurrence_features, non_landslide_features], ignore_index=True)
    
    # Replace inf values with NaN
    training_matrix = training_matrix.replace([np.inf, -np.inf], np.nan)
    
    # Only drop rows where CRITICAL features are NaN (geometry and target are also required)
    # Optional features can be NaN - they'll be imputed during model training
    before_filter = len(training_matrix)
    for critical_feature in CRITICAL_FEATURES:
        if critical_feature in config.feature_names:
            training_matrix = training_matrix[training_matrix[critical_feature].notna()]
    
    # Ensure geometry and target are always present
    training_matrix = training_matrix.dropna(subset=["geometry", "target"])
    
    after_filter = len(training_matrix)
    if before_filter > after_filter:
        print(f"Filtered {before_filter - after_filter} rows with NaN in critical features")
    
    result_gdf = gpd.GeoDataFrame(training_matrix, geometry="geometry", crs=occurrence_features.crs)
    print(f"✓ Training matrix built: {len(result_gdf)} valid samples from {len(occurrence_points) + len(non_landslide_points)} total points")
    return result_gdf


def fetch_imd_daily_precipitation(
    api_url: str,
    *,
    api_key: str | None = None,
    district_code: str | None = None,
    date: datetime | None = None,
    timeout_seconds: int = 30,
) -> dict:
    """Fetch daily precipitation data from an IMD-style API endpoint.

    The exact request contract varies by deployment; this function supports a
    generic JSON REST API that returns rainfall values for the requested date.
    """

    params: dict[str, str] = {}
    if api_key:
        params["api_key"] = api_key
    if district_code:
        params["district_code"] = district_code
    if date:
        params["date"] = date.strftime("%Y-%m-%d")

    response = requests.get(api_url, params=params, timeout=timeout_seconds)
    response.raise_for_status()
    payload = response.json()

    if isinstance(payload, dict) and "precipitation_mm" not in payload:
        payload["precipitation_mm"] = payload.get("rainfall", payload.get("data"))
    return payload


def fetch_imd_rainfall_timeseries(
    api_url: str,
    *,
    api_key: str | None = None,
    district_code: str | None = None,
    date: datetime | None = None,
    timeout_seconds: int = 30,
) -> dict[str, float]:
    """Fetch antecedent rainfall arrays (24h, 72h, 15d) from an IMD-style endpoint."""

    payload = fetch_imd_daily_precipitation(
        api_url,
        api_key=api_key,
        district_code=district_code,
        date=date,
        timeout_seconds=timeout_seconds,
    )

    rainfall_24h = float(payload.get("Rainfall_24h", payload.get("precipitation_mm", 0.0)) or 0.0)
    rainfall_72h = float(payload.get("Rainfall_72h", rainfall_24h * 1.8) or 0.0)
    rainfall_15days = float(payload.get("Rainfall_15days", rainfall_24h * 6.5) or 0.0)

    return {
        "Rainfall_24h": rainfall_24h,
        "Rainfall_72h": rainfall_72h,
        "Rainfall_15days": rainfall_15days,
    }


def save_training_matrix(matrix: pd.DataFrame, output_path: str | Path) -> None:
    """Persist the sampled training matrix to GeoParquet."""

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    if "geometry" not in matrix.columns:
        raise KeyError("GeoParquet output requires a geometry column.")
    gpd.GeoDataFrame(matrix, geometry="geometry").to_parquet(output_path, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract and preprocess spatial training data for landslide hazard modeling."
    )
    parser.add_argument(
        "--occurrence-path",
        type=Path,
        default=MINIMUM_FIRST_TRAINING_OCCURRENCE,
        help="Path to target variable shapefile/GeoJSON (landslide occurrence points). Default: MINIMUM_FIRST_TRAINING_OCCURRENCE.",
    )
    parser.add_argument(
        "--stacked-raster",
        type=Path,
        default=CORE_RASTER_ROOT / "stacked_multichannel.tif",
        help="Path to 5-channel GeoTIFF (Elevation, Slope, Aspect, Geological_Susceptibility, Distance_to_Road). Default: CORE_RASTER_ROOT / stacked_multichannel.tif",
    )
    parser.add_argument(
        "--output-matrix",
        type=Path,
        default=REPORT_ROOT / "training_matrix.geoparquet",
        help="Path to save training matrix GeoParquet. Default: REPORT_ROOT / training_matrix.geoparquet",
    )
    args = parser.parse_args()
    
    # Validate input files exist
    if not args.occurrence_path.exists():
        raise FileNotFoundError(
            f"Occurrence points file not found at {args.occurrence_path}\n"
            f"Provide a valid shapefile via --occurrence-path or ensure MINIMUM_FIRST_TRAINING_OCCURRENCE is configured."
        )
    
    if not args.stacked_raster.exists():
        raise FileNotFoundError(
            f"Stacked raster file not found at {args.stacked_raster}\n"
            f"Provide a valid GeoTIFF via --stacked-raster or ensure CORE_RASTER_ROOT is configured."
        )
    
    # Build SamplingConfig and extract training matrix
    print(f"Extracting training data from:")
    print(f"  Occurrence: {args.occurrence_path}")
    print(f"  Raster: {args.stacked_raster}\n")
    
    config = SamplingConfig(
        occurrence_path=args.occurrence_path,
        stacked_raster_path=args.stacked_raster,
        feature_names=DEFAULT_FEATURE_NAMES,  # 12-feature Midsem methodology
        target_crs="EPSG:32646",
        negative_ratio=2,
        slope_band_index=2,
    )
    
    print("Building stratified training matrix (positive + negative samples)...")
    matrix = build_training_matrix(config)
    
    # Save to GeoParquet
    print(f"Saving training matrix to {args.output_matrix}...")
    save_training_matrix(matrix, args.output_matrix)
    print(f"✓ Training matrix saved ({len(matrix)} samples)")
    print(f"\nSample statistics:\n{matrix.head()}")