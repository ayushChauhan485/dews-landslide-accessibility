"""Shared project paths for the extraction bundle layout."""

from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
BUNDLE_ROOT = PROJECT_ROOT / "extraction_bundle"
CORE_INPUTS_ROOT = BUNDLE_ROOT / "core_inputs"
ENHANCEMENT_ROOT = BUNDLE_ROOT / "enhancement_layers"
DERIVED_ROOT = BUNDLE_ROOT / "derived_outputs"

CORE_RASTER_ROOT = CORE_INPUTS_ROOT / "rasters"
CORE_VECTOR_ROOT = CORE_INPUTS_ROOT / "vector"
CORE_TABULAR_ROOT = CORE_INPUTS_ROOT / "tabular"
GEOPACKAGE_ROOT = CORE_INPUTS_ROOT / "Geopackage"
GEOPACKAGE_PATH = GEOPACKAGE_ROOT / "WGH Final.gpkg"

SERVICE_POINT_ROOT = ENHANCEMENT_ROOT / "service_points"
ADMIN_CONTEXT_ROOT = ENHANCEMENT_ROOT / "admin_and_context"

MODEL_ARTIFACT_ROOT = DERIVED_ROOT / "model_artifacts"
REPORT_ROOT = DERIVED_ROOT / "reports"
MAP_ROOT = DERIVED_ROOT / "maps"

# Optional folder with original QGIS support files; override with the DEWS_SOURCE_SUPPORT_ROOT env var.
SOURCE_SUPPORT_ROOT = Path(os.environ.get("DEWS_SOURCE_SUPPORT_ROOT", str(PROJECT_ROOT / "support_files")))

MINIMUM_FIRST_TRAINING_OCCURRENCE = CORE_VECTOR_ROOT / "Training layer.shp"
MINIMUM_FIRST_TRAINING_BACKGROUND = CORE_VECTOR_ROOT / "Habitations.shp"
MINIMUM_FIRST_TRAINING_RASTERS = [
    CORE_RASTER_ROOT / "Slope_raster.tif",
    CORE_RASTER_ROOT / "Roads_Raster.tif",
    CORE_RASTER_ROOT / "WGH_LSZ_H.tif",
    CORE_RASTER_ROOT / "landslide-susceptibility-wgh.tif",
]

DEFAULT_ROADS_TABLE = CORE_TABULAR_ROOT / "Roads.csv"
DEFAULT_TRAINING_MATRIX = REPORT_ROOT / "training_matrix.geoparquet"
DEFAULT_CRAI_MATRIX = REPORT_ROOT / "crai_training_matrix.parquet"
DEFAULT_EDGE_VULNERABILITY = REPORT_ROOT / "edge_vulnerability.csv"
DEFAULT_ROC_PLOT = MAP_ROOT / "roc_curves.png"
DEFAULT_REGRESSION_PLOTS = MAP_ROOT / "crai_regression_plots.png"

def bundle_path(*parts: str) -> Path:
    return BUNDLE_ROOT.joinpath(*parts)


def source_support_path(*parts: str) -> Path:
    return SOURCE_SUPPORT_ROOT.joinpath(*parts)