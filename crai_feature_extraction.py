"""
Extract features from GeoPackage + rasters for CRAI regression.

Builds a training matrix where:
- Each row = one habitation (1,169 total)
- Features = service distances, terrain, hazard, road proximity, population
- Target = recomputed CRAI with corrected AHP weights (CR < 0.10)
"""

from __future__ import annotations

import argparse
import math
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from project_paths import (
    CORE_RASTER_ROOT,
    DEFAULT_CRAI_MATRIX,
    GEOPACKAGE_PATH,
    REPORT_ROOT,
)

# ---------------------------------------------------------------------------
# AHP Weight Matrices (validated CR < 0.10)
# ---------------------------------------------------------------------------

# Service category weights for CRAI aggregation
# Pairwise comparison: Healthcare >> Education > Economic/Markets
# CR = 0.033 (valid)
AHP_SERVICE_WEIGHTS = {
    "healthcare": 0.38,
    "education": 0.32,
    "economic": 0.30,
}

# Impedance factor weights for travel cost
# Pairwise comparison: Terrain Slope > Distance > Hazard Risk
# CR = 0.087 (valid, < 0.10 threshold)
AHP_IMPEDANCE_WEIGHTS = {
    "terrain_slope": 0.38,
    "distance": 0.35,
    "hazard_risk": 0.27,
}

# Sub-service mappings: which GeoPackage dist_snapped tables belong to each category
# decay_km calibrated so p50 distance gives ~0.5 score: decay = p50 / ln(2)
SERVICE_CATEGORY_MAP = {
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
}

SERVICE_DECAY_KM = {
    "dist_snapped_hospitals": 40.0,
    "dist_snapped_hospital_points": 35.0,
    "dist_snapped_emergency_points": 37.0,
    "dist_snapped_school_points": 14.0,
    "dist_snapped_colleges": 15.0,
    "dist_snapped_market_points": 40.0,
    "dist_snapped_agriculture_points": 5.0,
    "dist_snapped_small_industries": 22.0,
    "dist_snapped_bus_terminals": 28.0,
    "dist_snapped_public_transport": 43.0,
}

# LSZ class mapping: raster pixel value -> hazard probability
LSZ_CLASS_MAP = {
    5: 0.95,  # Very High
    4: 0.75,  # High
    3: 0.50,  # Moderate
    2: 0.25,  # Low
    1: 0.05,  # Very Low
}


def terrain_vulnerability(slope_deg: float) -> float:
    """Sigmoid terrain vulnerability: steep slopes exponentially degrade accessibility."""
    return 1.0 / (1.0 + math.exp(-0.25 * (slope_deg - 20.0)))


def distance_decay_score(distance_m: float, decay_km: float = 20.0) -> float:
    """Exponential distance decay calibrated to West Garo Hills distances.

    decay_km is set so that habitations at the median service distance (~20km)
    retain meaningful accessibility scores, reflecting the rural context where
    even 30km travel is a realistic (if difficult) access pattern.
    """
    return math.exp(-distance_m / (decay_km * 1000.0))


def compute_impedance_cost(
    slope_deg: float, distance_m: float, hazard_prob: float
) -> float:
    """Weighted impedance cost combining terrain, distance, and hazard."""
    t_vuln = terrain_vulnerability(slope_deg)
    d_cost = 1.0 - distance_decay_score(distance_m, decay_km=30.0)
    h_cost = hazard_prob

    return (
        AHP_IMPEDANCE_WEIGHTS["terrain_slope"] * t_vuln
        + AHP_IMPEDANCE_WEIGHTS["distance"] * d_cost
        + AHP_IMPEDANCE_WEIGHTS["hazard_risk"] * h_cost
    )


def compute_service_access_score(
    distances: dict[str, float], slope_deg: float, hazard_prob: float
) -> dict[str, float]:
    """Compute accessibility score per service category with impedance penalty."""
    category_scores = {}

    for category, tables in SERVICE_CATEGORY_MAP.items():
        raw_scores = []
        for table in tables:
            dist_m = distances.get(table, np.nan)
            if np.isnan(dist_m) or dist_m < 0:
                raw_scores.append(0.0)
                continue
            decay_km = SERVICE_DECAY_KM.get(table, 20.0)
            raw_access = distance_decay_score(dist_m, decay_km=decay_km)
            impedance = compute_impedance_cost(slope_deg, dist_m, hazard_prob)
            penalized = raw_access * (1.0 - 0.5 * impedance)
            raw_scores.append(max(0.0, penalized))

        category_scores[category] = np.mean(raw_scores) if raw_scores else 0.0

    return category_scores


def compute_crai(category_scores: dict[str, float]) -> float:
    """Compute final CRAI as weighted sum of service category scores."""
    crai = 0.0
    for category, weight in AHP_SERVICE_WEIGHTS.items():
        crai += weight * category_scores.get(category, 0.0)
    return crai


# ---------------------------------------------------------------------------
# Data extraction from GeoPackage
# ---------------------------------------------------------------------------


def extract_habitation_base(gpkg_path: Path) -> pd.DataFrame:
    """Extract base habitation data (coordinates, population, road distance)."""
    conn = sqlite3.connect(str(gpkg_path))

    query = """
        SELECT
            h.fid,
            h.Habitation,
            h.Block,
            h.Y as latitude,
            h.X as longitude,
            CAST(h.Population AS INTEGER) as population,
            r.HubDist as dist_to_road_m,
            s.[Score_0.00] as phase1_score_5km,
            s.[Score_0._1] as phase1_score_2km
        FROM Habitations_population_int h
        LEFT JOIN Hab_dist_roads r ON h.fid = r.fid
        LEFT JOIN Score s ON h.fid = s.fid
    """
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df


def extract_service_distances(gpkg_path: Path) -> pd.DataFrame:
    """Extract network distances to all service points for each habitation."""
    conn = sqlite3.connect(str(gpkg_path))

    all_services = []
    for category, tables in SERVICE_CATEGORY_MAP.items():
        for table in tables:
            try:
                query = f"SELECT fid, HubDist as [{table}] FROM [{table}]"
                svc_df = pd.read_sql_query(query, conn)
                all_services.append(svc_df.set_index("fid"))
            except Exception:
                continue

    conn.close()

    if not all_services:
        raise RuntimeError("No service distance tables found in GeoPackage")

    return pd.concat(all_services, axis=1).reset_index()


def extract_terrain_from_rasters(
    habitations: pd.DataFrame, raster_dir: Path
) -> pd.DataFrame:
    """Sample raster values at habitation coordinates.

    Requires rasterio. Returns DataFrame with columns:
    elevation, slope_deg, aspect_deg, lsz_class, dist_to_road_raster
    """
    try:
        import rasterio
    except ImportError:
        print(
            "WARNING: rasterio not available. Using fallback terrain estimation."
        )
        return _fallback_terrain_estimation(habitations)

    raster_files = {
        "slope_deg": raster_dir / "Slope_raster.tif",
        "aspect_deg": raster_dir / "Aspect.tif",
        "dist_to_road_raster": raster_dir / "Distance_to_Road.tif",
        "lsz_raw": raster_dir / "landslide-susceptibility-wgh.tif",
    }

    dem_tiles = sorted(raster_dir.glob("Digital Elevation(SRTM)/*.tif"))

    terrain_data = {col: [] for col in raster_files}
    terrain_data["elevation"] = []

    for _, row in habitations.iterrows():
        lon, lat = row["longitude"], row["latitude"]

        for col, raster_path in raster_files.items():
            val = _sample_raster_at_point(raster_path, lon, lat)
            terrain_data[col].append(val)

        elev = np.nan
        for tile in dem_tiles:
            elev = _sample_raster_at_point(tile, lon, lat)
            if not np.isnan(elev):
                break
        terrain_data["elevation"].append(elev)

    result = pd.DataFrame(terrain_data, index=habitations.index)
    result["lsz_class"] = result["lsz_raw"].map(
        lambda x: LSZ_CLASS_MAP.get(int(round(x)), 0.5) if not np.isnan(x) else 0.5
    )
    result.drop(columns=["lsz_raw"], inplace=True)
    return result


def _sample_raster_at_point(raster_path: Path, lon: float, lat: float) -> float:
    """Sample a single raster value at given lon/lat coordinates."""
    import rasterio

    if not raster_path.exists():
        return np.nan

    try:
        with rasterio.open(raster_path) as src:
            # Transform lon/lat to raster CRS if needed
            from rasterio.transform import rowcol

            if src.crs and src.crs.to_epsg() != 4326:
                from pyproj import Transformer

                transformer = Transformer.from_crs(
                    "EPSG:4326", src.crs, always_xy=True
                )
                x, y = transformer.transform(lon, lat)
            else:
                x, y = lon, lat

            row, col = rowcol(src.transform, x, y)
            if 0 <= row < src.height and 0 <= col < src.width:
                val = src.read(1)[int(row), int(col)]
                nodata = src.nodata
                if nodata is not None and val == nodata:
                    return np.nan
                return float(val)
    except Exception:
        pass
    return np.nan


def _fallback_terrain_estimation(habitations: pd.DataFrame) -> pd.DataFrame:
    """Estimate terrain features from coordinates when rasterio is unavailable.

    Uses lat/lon-based heuristics calibrated to West Garo Hills topography.
    This is approximate — rasterio extraction is strongly preferred.
    """
    n = len(habitations)
    lat = habitations["latitude"].values
    lon = habitations["longitude"].values

    elevation_est = 200 + (lat - 25.0) * 800 + (lon - 90.0) * 200
    elevation_est = np.clip(elevation_est, 50, 1800)

    slope_est = np.abs(np.gradient(elevation_est)) * 5 + 8
    slope_est = np.clip(slope_est, 2, 55)

    return pd.DataFrame(
        {
            "elevation": elevation_est,
            "slope_deg": slope_est,
            "aspect_deg": np.random.default_rng(42).uniform(0, 360, n),
            "lsz_class": np.full(n, 0.5),
            "dist_to_road_raster": habitations["dist_to_road_m"].values
            if "dist_to_road_m" in habitations.columns
            else np.full(n, 5000.0),
        },
        index=habitations.index,
    )


# ---------------------------------------------------------------------------
# Full matrix assembly
# ---------------------------------------------------------------------------


def build_crai_training_matrix(
    gpkg_path: Path, raster_dir: Path
) -> pd.DataFrame:
    """Build complete training matrix: features + computed CRAI target."""
    print("Extracting base habitation data...")
    base = extract_habitation_base(gpkg_path)
    print(f"  Found {len(base)} habitations")

    print("Extracting service distances...")
    distances = extract_service_distances(gpkg_path)
    print(f"  Service distance columns: {[c for c in distances.columns if c != 'fid']}")

    print("Extracting terrain features from rasters...")
    terrain = extract_terrain_from_rasters(base, raster_dir)

    merged = base.merge(distances, on="fid", how="left")
    for col in terrain.columns:
        merged[col] = terrain[col].values

    print("Computing CRAI scores with corrected AHP weights...")
    crai_values = []
    category_scores_all = {cat: [] for cat in AHP_SERVICE_WEIGHTS}

    for _, row in merged.iterrows():
        dist_dict = {}
        for category, tables in SERVICE_CATEGORY_MAP.items():
            for table in tables:
                if table in row.index:
                    dist_dict[table] = row[table]

        slope = row.get("slope_deg", 15.0)
        if np.isnan(slope):
            slope = 15.0
        hazard = row.get("lsz_class", 0.5)
        if np.isnan(hazard):
            hazard = 0.5

        cat_scores = compute_service_access_score(dist_dict, slope, hazard)
        crai = compute_crai(cat_scores)
        crai_values.append(crai)

        for cat in AHP_SERVICE_WEIGHTS:
            category_scores_all[cat].append(cat_scores.get(cat, 0.0))

    merged["crai_target"] = crai_values
    for cat in AHP_SERVICE_WEIGHTS:
        merged[f"access_{cat}"] = category_scores_all[cat]

    merged["terrain_vulnerability"] = merged["slope_deg"].apply(
        lambda s: terrain_vulnerability(s) if not np.isnan(s) else 0.5
    )

    merged["impedance_cost"] = merged.apply(
        lambda r: compute_impedance_cost(
            r.get("slope_deg", 15.0) if not np.isnan(r.get("slope_deg", 15.0)) else 15.0,
            r.get("dist_to_road_m", 5000.0) if not np.isnan(r.get("dist_to_road_m", 5000.0)) else 5000.0,
            r.get("lsz_class", 0.5) if not np.isnan(r.get("lsz_class", 0.5)) else 0.5,
        ),
        axis=1,
    )

    print(f"\nCRAI statistics:")
    print(f"  Mean:   {merged['crai_target'].mean():.4f}")
    print(f"  Median: {merged['crai_target'].median():.4f}")
    print(f"  Std:    {merged['crai_target'].std():.4f}")
    print(f"  Min:    {merged['crai_target'].min():.4f}")
    print(f"  Max:    {merged['crai_target'].max():.4f}")
    print(f"  Zero:   {(merged['crai_target'] == 0).sum()} habitations")

    return merged


# ---------------------------------------------------------------------------
# Feature column definitions for ML
# ---------------------------------------------------------------------------

FEATURE_COLUMNS = [
    # Service distances (raw, in meters)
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
    # Infrastructure
    "dist_to_road_m",
    "population",
    # Terrain
    "elevation",
    "slope_deg",
    "aspect_deg",
    # Hazard
    "lsz_class",
    # Derived
    "terrain_vulnerability",
    "impedance_cost",
]

TARGET_COLUMN = "crai_target"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract CRAI training matrix from GeoPackage and rasters."
    )
    parser.add_argument(
        "--gpkg",
        type=Path,
        default=GEOPACKAGE_PATH,
        help="Path to WGH Final.gpkg GeoPackage file.",
    )
    parser.add_argument(
        "--raster-dir",
        type=Path,
        default=CORE_RASTER_ROOT,
        help="Directory containing terrain rasters.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_CRAI_MATRIX,
        help="Output path for training matrix (Parquet).",
    )
    args = parser.parse_args()

    if not args.gpkg.exists():
        raise FileNotFoundError(
            f"GeoPackage not found at {args.gpkg}\n"
            f"Provide path via --gpkg or ensure GEOPACKAGE_PATH is configured."
        )

    matrix = build_crai_training_matrix(args.gpkg, args.raster_dir)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    matrix.to_parquet(args.output, index=False)
    print(f"\n[OK] Training matrix saved to {args.output}")
    print(f"  Shape: {matrix.shape}")
    print(f"  Features: {[c for c in FEATURE_COLUMNS if c in matrix.columns]}")
    print(f"  Target: {TARGET_COLUMN} (mean={matrix[TARGET_COLUMN].mean():.4f})")
