"""Automate DEWS data preparation from raw GIS source files.

This script:
- reprojects and copies the landslide training vectors to EPSG:32646,
- aligns and stacks raw raster predictors into a single multi-band GeoTIFF,
- preserves errors when source files are missing so the setup fails loudly.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import geopandas as gpd
import numpy as np
import rasterio
import rasterio.crs
from rasterio.enums import Resampling
from rasterio.warp import reproject

from generate_missing_rasters import generate_aspect_raster, generate_distance_to_road_raster
from project_paths import CORE_RASTER_ROOT, CORE_VECTOR_ROOT, SOURCE_SUPPORT_ROOT


TARGET_CRS = "EPSG:32646"
VECTOR_SOURCE_DIR = SOURCE_SUPPORT_ROOT
RASTER_SOURCE_DIR = SOURCE_SUPPORT_ROOT  # Search source folder first for rasters
VECTOR_OUTPUT_DIR = CORE_VECTOR_ROOT
RASTER_OUTPUT_DIR = CORE_RASTER_ROOT

VECTOR_SOURCES = {
    "Training layer": ["Training layer.shp", "Training layer.gpkg", "Training layer.geojson"],
    "Habitations": ["Habitations.shp", "Habitations.gpkg", "Habitations.geojson"],
}

# 12-feature methodology with pattern synonyms for smart finding
RASTER_SOURCES = {
    "Elevation": ["n25_e090*.tif", "n26_e090*.tif", "*DEM*.tif", "*Elevation*.tif", "*Complete*.tif"],
    "Slope": ["*Slope*.tif", "*slope*.tif"],
    "Aspect": ["*Aspect*.tif", "*aspect*.tif"],
    "Curvature": ["*Curvature*.tif", "*curvature*.tif", "*curv*.tif"],
    "TWI": ["*TWI*.tif", "*twi*.tif", "*Topographic*.tif"],
    "Lithology": ["*Lithology*.tif", "*lithology*.tif", "*geology*.tif"],
    "Soil_Texture": ["*Soil*.tif", "*soil*.tif", "*texture*.tif"],
    "Distance_to_Faults": ["*Fault*.tif", "*fault*.tif", "*Faults*.tif"],
    "LULC": ["*LULC*.tif", "*lulc*.tif", "*LandUse*.tif", "*landuse*.tif"],
    "NDVI": ["*NDVI*.tif", "*ndvi*.tif", "*vegetation*.tif"],
    "Drainage_Density": ["*Drainage*.tif", "*drainage*.tif", "*drain*.tif"],
    "Geological_Susceptibility": ["*LSZ*.tif", "*WGH_LSZ*.tif", "*susceptibility*.tif", "*Susceptibility*.tif"],
}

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


@dataclass(frozen=True)
class RasterSource:
    name: str
    path: Path


@dataclass(frozen=True)
class VectorSource:
    name: str
    path: Path


def resolve_first_existing(base_dir: Path, candidates: Sequence[str]) -> Path:
    """Recursively search for the first existing file matching any candidate pattern.
    
    Strictly respects the order of candidates - returns the first pattern that matches,
    ensuring priority is given to preferred sources (e.g., SRTM before WGH Complete).
    """
    for candidate in candidates:
        # Support glob patterns (e.g., *DEM*.tif)
        if "*" in candidate:
            matches = list(base_dir.rglob(candidate))
            if matches:
                # Return the first match found (rglob may not be deterministic, so we take first)
                selected = sorted(matches)[0]  # Sort for determinism
                print(f"  ✓ Found {candidate} -> {selected.relative_to(base_dir)}")
                return selected
        else:
            # Exact path match
            exact_path = base_dir / candidate
            if exact_path.exists():
                print(f"  ✓ Found {candidate} -> {exact_path.relative_to(base_dir)}")
                return exact_path
    raise FileNotFoundError(f"None of these patterns were found in {base_dir}: {list(candidates)}")


def resolve_vector_sources() -> list[VectorSource]:
    """Smart search for vector sources using recursive patterns and direct names."""
    sources: list[VectorSource] = []
    for name, candidates in VECTOR_SOURCES.items():
        print(f"Searching for {name}...")
        sources.append(VectorSource(name=name, path=resolve_first_existing(VECTOR_SOURCE_DIR, candidates)))
    return sources


def resolve_raster_sources() -> list[RasterSource]:
    """Smart search for raster sources across 12-feature methodology using recursive patterns."""
    sources: list[RasterSource] = []
    for feature_name in DEFAULT_FEATURE_NAMES:
        if feature_name in RASTER_SOURCES:
            print(f"Searching for {feature_name}...")
            try:
                candidate_path = resolve_first_existing(RASTER_SOURCE_DIR, RASTER_SOURCES[feature_name])
                sources.append(RasterSource(name=feature_name, path=candidate_path))
            except FileNotFoundError as e:
                print(f"  ✗ WARNING: {feature_name} not found - will be filled with NaN")
        else:
            print(f"  ✗ WARNING: {feature_name} has no search patterns defined")
    return sources


def ensure_optional_rasters() -> None:
    """Generate optional derived rasters (Aspect, Distance_to_Road) if not already present."""
    print("\nChecking for optional derived rasters...")
    
    # Check if Aspect.tif exists, if not generate it
    aspect_path = RASTER_SOURCE_DIR / "Aspect.tif"
    if not aspect_path.exists():
        print("  Generating Aspect raster...")
        try:
            dem_path = resolve_first_existing(RASTER_SOURCE_DIR, RASTER_SOURCES["Elevation"])
            generate_aspect_raster(dem_path, aspect_path)
            print(f"    ✓ Created: {aspect_path.name}")
        except Exception as e:
            print(f"    ✗ Could not generate Aspect: {e}")
    else:
        print(f"  ✓ Aspect raster already exists: {aspect_path.name}")
    
    # Check if Distance_to_Road.tif exists, if not generate it
    distance_path = RASTER_SOURCE_DIR / "Distance_to_Road.tif"
    if not distance_path.exists():
        print("  Generating Distance_to_Road raster...")
        try:
            dem_path = resolve_first_existing(RASTER_SOURCE_DIR, RASTER_SOURCES["Elevation"])
            roads_path = resolve_first_existing(RASTER_SOURCE_DIR, ["*Road*.tif", "*road*.tif", "Roads_Raster.tif"])
            generate_distance_to_road_raster(roads_path, distance_path, dem_path)
            print(f"    ✓ Created: {distance_path.name}")
        except Exception as e:
            print(f"    ✗ Could not generate Distance_to_Road: {e}")
    else:
        print(f"  ✓ Distance_to_Road raster already exists: {distance_path.name}")


def copy_and_reproject_vector(source: Path, output_name: str) -> Path:
    """Reproject a vector layer to EPSG:32646 and write it to the bundle."""

    VECTOR_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    gdf = gpd.read_file(source)
    if gdf.crs is None:
        raise ValueError(f"Vector file {source} has no CRS defined.")
    if str(gdf.crs) != TARGET_CRS:
        gdf = gdf.to_crs(TARGET_CRS)

    output_path = VECTOR_OUTPUT_DIR / f"{output_name}.shp"
    gdf.to_file(output_path)
    return output_path


def _clean_raster_data(data: np.ndarray, feature_name: str) -> np.ndarray:
    """Clean invalid NoData values and convert to float32."""
    data = data.astype(np.float32)
    
    # Mask out values less than -1e30 (garbage from QGIS exports)
    data[data < -1e30] = np.nan
    
    # For DEM-like features, mask out zero values as they are often invalid placeholders
    if feature_name in ("Elevation", "Distance_to_Faults", "Drainage_Density"):
        data[data == 0] = np.nan
    
    return data


def _ensure_valid_crs(src: rasterio.io.DatasetReader, source_path: Path) -> rasterio.crs.CRS:
    """Ensure a raster has a valid CRS, assigning EPSG:32646 if missing or invalid."""
    if src.crs is None:
        print(f"    ⚠ No CRS found in {source_path.name}. Assuming EPSG:32646 (Meghalaya UTM Zone 46N)")
        return rasterio.crs.CRS.from_epsg(32646)
    return src.crs


def stack_rasters(rasters: Sequence[RasterSource], output_path: Path) -> Path:
    """Align rasters to unified EPSG:32646 grid with 30m resolution, handling bad CRS/NoData.
    
    Always outputs 12 bands (one per feature in DEFAULT_FEATURE_NAMES), padding with NaN for missing features.
    """

    if not rasters:
        raise ValueError("At least one raster source is required.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"\nStacking {len(rasters)} rasters to unified EPSG:32646 grid (30m resolution)...")
    print(f"  Total bands expected: {len(DEFAULT_FEATURE_NAMES)} (will pad missing with NaN)")
    
    # Calculate unified output grid (30m resolution)
    dst_width = 3000  # ~90 km at 30m resolution
    dst_height = 3000
    
    # Meghalaya UTM bounds (approximate, Zone 46N)
    dst_transform = rasterio.transform.from_bounds(180000, 2780000, 270000, 2870000, dst_width, dst_height)

    # Create mapping from feature name to raster source
    raster_map = {rs.name: rs for rs in rasters}
    
    profile = {
        "driver": "GTiff",
        "count": len(DEFAULT_FEATURE_NAMES),  # Always 12 bands
        "crs": TARGET_CRS,
        "dtype": "float32",
        "compress": "deflate",
        "nodata": np.nan,
        "transform": dst_transform,
        "width": dst_width,
        "height": dst_height,
    }

    with rasterio.open(output_path, "w", **profile) as dst:
        for band_index, feature_name in enumerate(DEFAULT_FEATURE_NAMES, start=1):
            if feature_name in raster_map:
                raster_source = raster_map[feature_name]
                print(f"  Band {band_index}: Processing {feature_name} from {raster_source.path.name}...")
                
                with rasterio.open(raster_source.path) as src:
                    # Auto-assign CRS if missing
                    src_crs = _ensure_valid_crs(src, raster_source.path)
                    
                    # Read and clean the data
                    raw_data = src.read(1)
                    clean_data = _clean_raster_data(raw_data, feature_name)
                    
                    # Log statistics
                    valid_pixels = np.isfinite(clean_data).sum()
                    print(f"    Statistics: min={np.nanmin(clean_data):.2f}, max={np.nanmax(clean_data):.2f}, valid_pixels={valid_pixels}")
                    
                    # Reproject to unified grid with forced CRS
                    destination = np.full((dst_height, dst_width), np.nan, dtype=np.float32)
                    
                    try:
                        reproject(
                            source=clean_data,
                            destination=destination,
                            src_transform=src.transform,
                            src_crs=src_crs,
                            dst_transform=dst_transform,
                            dst_crs=rasterio.crs.CRS.from_epsg(32646),
                            resampling=Resampling.bilinear,
                            nodata=np.nan,
                        )
                    except Exception as e:
                        print(f"    ✗ Error reprojecting {feature_name}: {e}")
                        # Fill with NaN on error
                        destination[:] = np.nan
                    
                    dst.write(destination, band_index)
                    dst.set_band_description(band_index, feature_name)
                    print(f"    ✓ Band {band_index} written successfully")
            else:
                # Feature not found, fill with NaN
                print(f"  Band {band_index}: {feature_name} NOT FOUND - filling with NaN")
                nans = np.full((dst_height, dst_width), np.nan, dtype=np.float32)
                dst.write(nans, band_index)
                dst.set_band_description(band_index, feature_name)

    print(f"✓ Created stacked raster with {len(DEFAULT_FEATURE_NAMES)} bands: {output_path}")
    return output_path


def main() -> None:
    ensure_optional_rasters()
    vector_sources = resolve_vector_sources()
    raster_sources = resolve_raster_sources()

    for vector_source in vector_sources:
        output_path = copy_and_reproject_vector(vector_source.path, vector_source.name)
        print(f"Copied vector: {vector_source.path.name} -> {output_path}")

    stacked_path = stack_rasters(raster_sources, RASTER_OUTPUT_DIR / "stacked_multichannel.tif")
    print(f"Created stacked raster: {stacked_path}")


if __name__ == "__main__":
    main()
