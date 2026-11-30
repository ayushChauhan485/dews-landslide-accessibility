"""Generate missing aspect and road-distance rasters for the DEWS workflow."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.merge import merge
from scipy.ndimage import distance_transform_edt

from project_paths import CORE_RASTER_ROOT, CORE_VECTOR_ROOT

SOURCE_DIR = CORE_RASTER_ROOT
DEM_CANDIDATES = [
    "DEM_Mosaic.tif",
    "Digital Elevation(SRTM)/n26_e090_1arc_v3.tif",
    "Digital Elevation(SRTM)/n25_e090_1arc_v3.tif",
    "Digital Elevation(SRTM)/n25_e089_1arc_v3.tif",
    "Meghalaya_DEM.tif",
    "WGH Complete.0.tif",
]
ROADS_VECTOR_CANDIDATES = ["Roads.shp", "Roads.gpkg", "Roads.geojson"]
ROADS_RASTER_CANDIDATES = ["Roads_Raster.tif", "Roads.tif"]


def resolve_first_existing(base_dir: Path, candidates: list[str]) -> Path:
    for candidate in candidates:
        candidate_path = base_dir / candidate
        if candidate_path.exists():
            return candidate_path
    raise FileNotFoundError(f"Missing source raster. Tried: {candidates}")


def _existing_paths(base_dir: Path, candidates: list[str]) -> list[Path]:
    return [base_dir / candidate for candidate in candidates if (base_dir / candidate).exists()]


def build_dem_mosaic(output_path: Path) -> Path:
    dem_sources = _existing_paths(SOURCE_DIR, DEM_CANDIDATES[1:])
    if not dem_sources:
        raise FileNotFoundError(f"Missing DEM sources. Tried: {DEM_CANDIDATES[1:]}")

    datasets = [rasterio.open(source_path) for source_path in dem_sources]
    try:
        mosaic, transform = merge(datasets)
        profile = datasets[0].profile.copy()
        profile.update(
            driver="GTiff",
            dtype="float32",
            count=1,
            crs=datasets[0].crs,
            transform=transform,
            width=mosaic.shape[2],
            height=mosaic.shape[1],
            nodata=np.nan,
            compress="deflate",
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(mosaic[0].astype(np.float32), 1)
    finally:
        for dataset in datasets:
            dataset.close()

    return output_path


def generate_aspect_raster(dem_path: Path, output_path: Path) -> Path:
    with rasterio.open(dem_path) as src:
        elevation = src.read(1, masked=True).astype(np.float32)
        elevation_values = np.asarray(elevation.filled(np.nan), dtype=np.float32)
        x, y = np.gradient(elevation_values, src.res[0], src.res[1])
        aspect = np.degrees(np.arctan2(-y, x))
        aspect = np.mod(90.0 - aspect, 360.0).astype(np.float32)

        profile = src.profile.copy()
        profile.update(dtype="float32", count=1, nodata=np.nan, compress="deflate")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(aspect, 1)
    return output_path


def generate_distance_to_road_raster(roads_path: Path, output_path: Path, template_path: Path) -> Path:
    with rasterio.open(template_path) as template:
        if roads_path.suffix.lower() in {".shp", ".gpkg", ".geojson", ".json"}:
            roads = gpd.read_file(roads_path)
            if roads.crs is None:
                raise ValueError(f"Road vector {roads_path} has no CRS defined.")
            if template.crs is not None and roads.crs != template.crs:
                roads = roads.to_crs(template.crs)

            road_mask = rasterize(
                ((geom, 1) for geom in roads.geometry if geom is not None and not geom.is_empty),
                out_shape=(template.height, template.width),
                transform=template.transform,
                fill=0,
                dtype="uint8",
                all_touched=True,
            ).astype(bool)
        else:
            with rasterio.open(roads_path) as src:
                roads = src.read(1, masked=True)
                road_mask = np.asarray(roads.filled(0) > 0, dtype=bool)
                if src.crs != template.crs or src.transform != template.transform or src.width != template.width or src.height != template.height:
                    road_mask = np.asarray(road_mask, dtype=np.uint8)
                    reprojected = np.zeros((template.height, template.width), dtype=np.uint8)
                    rasterio.warp.reproject(
                        source=road_mask,
                        destination=reprojected,
                        src_transform=src.transform,
                        src_crs=src.crs,
                        dst_transform=template.transform,
                        dst_crs=template.crs,
                        resampling=rasterio.enums.Resampling.nearest,
                    )
                    road_mask = reprojected.astype(bool)

        non_road_mask = ~road_mask
        distance = distance_transform_edt(non_road_mask, sampling=template.res)
        distance = distance.astype(np.float32)

        profile = template.profile.copy()
        profile.update(dtype="float32", count=1, nodata=np.nan, compress="deflate")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(distance, 1)
    return output_path


def main() -> None:
    dem_path = build_dem_mosaic(SOURCE_DIR / "DEM_Mosaic.tif")
    roads_path = resolve_first_existing(CORE_VECTOR_ROOT, ROADS_VECTOR_CANDIDATES)

    aspect_out = SOURCE_DIR / "Aspect.tif"
    distance_out = SOURCE_DIR / "Distance_to_Road.tif"

    print(f"Generating aspect raster from {dem_path.name}")
    generate_aspect_raster(dem_path, aspect_out)
    print(f"Saved {aspect_out}")

    print(f"Generating distance-to-road raster from {roads_path.name}")
    generate_distance_to_road_raster(roads_path, distance_out, dem_path)
    print(f"Saved {distance_out}")


if __name__ == "__main__":
    main()
