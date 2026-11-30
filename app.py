"""
DEWS - Disaster Emergency Warning System
Infrastructure Accessibility & Resilience Analysis Platform

A research-grade civil engineering system for climate-resilient accessibility
assessment in disaster-prone regions.

Focus: Infrastructure vulnerability, accessibility analysis, and disaster resilience
Standard: IS 14496:2017 (Accessibility Code for Buildings), IEC 61025 (FMEA)
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from io import BytesIO
import json
import math
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import folium_static
import folium
from sklearn.neighbors import NearestNeighbors

from network_analysis import calculate_dynamic_crai, build_road_graph, edge_vulnerability
from project_paths import (
    CORE_RASTER_ROOT,
    CORE_VECTOR_ROOT,
    DERIVED_ROOT,
    DEFAULT_ROADS_TABLE,
    MAP_ROOT,
    MODEL_ARTIFACT_ROOT,
    REPORT_ROOT,
    DEFAULT_EDGE_VULNERABILITY,
    GEOPACKAGE_PATH,
)
from user_upload_pipeline import (
    UploadedFiles,
    run_custom_analysis,
    validate_dem_raster,
    validate_habitations_csv,
    validate_lsz_raster,
    validate_service_points_csv,
)

# ============================================================================
# PAGE CONFIGURATION - PROFESSIONAL RESEARCH STYLING
# ============================================================================

st.set_page_config(
    page_title="DEWS - Infrastructure Accessibility & Resilience Analysis",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Professional color palette (research-grade)
COLORS = {
    "primary": "#1a4d7a",        # Deep blue
    "secondary": "#2e5fa3",      # Medium blue
    "success": "#2e7d32",        # Professional green
    "warning": "#f57c00",        # Professional orange
    "danger": "#d32f2f",         # Professional red
    "info": "#0288d1",           # Information blue
    "light": "#eceff1",          # Light gray
    "dark": "#263238",           # Dark gray
    "border": "#b0bec5",         # Border gray
}

# Accessibility risk levels (engineering standards)
RISK_LEVELS = {
    "L1_Safe": {"color": COLORS["success"], "icon": "✓", "label": "L1: Safe", "crai": (0.50, 1.00)},
    "L2_Watch": {"color": COLORS["warning"], "icon": "⚠", "label": "L2: Watch", "crai": (0.30, 0.50)},
    "L3_Alert": {"color": "#ff6f00", "icon": "⛔", "label": "L3: Alert", "crai": (0.15, 0.30)},
    "L4_Critical": {"color": COLORS["danger"], "icon": "🚨", "label": "L4: Critical", "crai": (0.00, 0.15)},
}

# ============================================================================
# CUSTOM CSS FOR PROFESSIONAL STYLING
# ============================================================================

def load_custom_css():
    """Load professional research-grade styling."""
    st.markdown("""
    <style>
        /* Global Styling */
        :root {
            --primary: #1a4d7a;
            --secondary: #2e5fa3;
            --success: #2e7d32;
            --warning: #f57c00;
            --danger: #d32f2f;
        }
        
        /* Typography - use !important to override Streamlit defaults */
        .main h1, [data-testid="stAppViewContainer"] h1 {
            color: #1a4d7a !important;
            font-weight: 700;
            font-size: 2.2rem;
            margin-bottom: 0.5rem;
            letter-spacing: -0.5px;
        }
        
        .main h2, [data-testid="stAppViewContainer"] h2 {
            color: #1a4d7a !important;
            font-weight: 600;
            font-size: 1.6rem;
            margin-top: 2rem;
            margin-bottom: 1rem;
            border-bottom: 2px solid #e0e0e0;
            padding-bottom: 0.5rem;
        }
        
        .main h3, [data-testid="stAppViewContainer"] h3 {
            color: #2e5fa3 !important;
            font-weight: 600;
            font-size: 1.2rem;
            margin-top: 1.5rem;
        }
        
        /* Sidebar headings */
        [data-testid="stSidebar"] h3 {
            color: #1a4d7a !important;
            font-weight: 700;
            font-size: 1.05rem;
            margin-bottom: 0.5rem;
        }
        
        /* Metric Cards - correct selector for Streamlit 1.57+ */
        [data-testid="stMetric"] {
            background-color: #f8f9fa;
            border-left: 4px solid #1a4d7a;
            border-radius: 6px;
            padding: 0.8rem 1rem;
            box-shadow: 0 1px 3px rgba(0,0,0,0.06);
        }
        
        [data-testid="stMetricLabel"] {
            font-size: 0.85rem !important;
            font-weight: 600 !important;
            color: #37474f !important;
        }
        
        [data-testid="stMetricValue"] {
            color: #1a4d7a !important;
            font-weight: 700 !important;
        }
        
        /* Buttons */
        .stButton > button {
            background-color: #1a4d7a;
            color: white;
            font-weight: 600;
            border-radius: 4px;
            border: none;
            padding: 0.6rem 1.5rem;
        }
        
        .stButton > button:hover {
            background-color: #2e5fa3;
        }
        
        /* Sidebar */
        [data-testid="stSidebar"] {
            background-color: #f8f9fa;
            border-right: 1px solid #e0e0e0;
        }
        
        [data-testid="stSidebar"] p, [data-testid="stSidebar"] li {
            color: #37474f !important;
            font-size: 0.9rem;
        }
        
        /* Info/Warning boxes */
        .stInfo, .stWarning, .stError, .stSuccess {
            border-radius: 4px;
            font-size: 0.95rem;
        }
        
        /* Tables */
        table {
            font-size: 0.95rem;
            border-collapse: collapse;
        }
        
        /* Tabs */
        .stTabs [data-baseweb="tab-list"] button[aria-selected="true"] {
            border-bottom: 3px solid #1a4d7a;
            color: #1a4d7a;
        }
        
        /* Research standard citation */
        .research-citation {
            font-size: 0.85rem;
            color: #444;
            font-style: italic;
            margin-top: 1rem;
            padding: 0.75rem;
            border-left: 3px solid #0288d1;
            background-color: #e3f2fd;
            border-radius: 0 4px 4px 0;
        }
    </style>
    """, unsafe_allow_html=True)

load_custom_css()

# ============================================================================
# HELPER FUNCTIONS - CIVIL ENGINEERING METRICS
# ============================================================================

def calculate_accessibility_index(crai: float) -> dict:
    """Convert CRAI to engineering accessibility metrics."""
    return {
        "crai_score": float(crai),
        "accessibility_percent": int(crai * 100),
        "travel_time_impact": 1.0 / max(crai, 0.1),  # Multiplier on travel time
        "emergency_response_category": get_risk_category(crai),
    }

def get_risk_category(crai: float) -> str:
    """Get risk level based on CRAI score."""
    crai = max(0.0, min(1.0, float(crai)))
    if crai >= 0.50:
        return "L1_Safe"
    elif crai >= 0.30:
        return "L2_Watch"
    elif crai >= 0.15:
        return "L3_Alert"
    else:
        return "L4_Critical"

def format_engineering_metric(value: float, unit: str, decimals: int = 2) -> str:
    """Format value as engineering metric with unit."""
    return f"{value:.{decimals}f} {unit}"

def calculate_accumulated_rainfall(rainfall_72h: float, days: int = 3, decay_rate: float = 0.1) -> float:
    """Calculate antecedent rainfall with exponential decay (Gumbel model)."""
    total = rainfall_72h
    for day in range(4, days + 1):
        decayed = rainfall_72h * math.exp(-decay_rate * (day - 3))
        total += decayed
    return total


def _relative_name(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except Exception:
        return path.name


CUSTOM_RESULTS_PATH = REPORT_ROOT / "custom_upload_results.parquet"
CUSTOM_ROADS_PATH = REPORT_ROOT / "custom_upload_roads.csv"
CUSTOM_LAYER_MANIFEST = REPORT_ROOT / "custom_upload_layers.json"
CUSTOM_UPLOAD_ROOT = REPORT_ROOT / "custom_uploads"


def load_custom_layer_manifest() -> dict:
    """Load the last custom upload layer manifest from disk."""
    if not CUSTOM_LAYER_MANIFEST.exists():
        return {}
    try:
        return json.loads(CUSTOM_LAYER_MANIFEST.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_custom_layer_manifest(manifest: dict) -> None:
    """Persist the custom upload layer manifest to disk."""
    CUSTOM_LAYER_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    CUSTOM_LAYER_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def get_custom_layer_manifest() -> dict:
    """Return custom layer manifest from session state or disk."""
    manifest = st.session_state.get("custom_layer_manifest")
    if not manifest:
        manifest = load_custom_layer_manifest()
        if manifest:
            st.session_state["custom_layer_manifest"] = manifest
    return manifest or {}


def persist_uploaded_bytes(file_bytes: BytesIO, dest_path: Path) -> Path:
    """Save uploaded bytes to a persistent file for visualization."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_bytes(file_bytes.getvalue())
    return dest_path


def persist_dataframe_csv(df: pd.DataFrame, dest_path: Path) -> Path:
    """Save dataframe to CSV for later map display."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest_path, index=False)
    return dest_path


def discover_baseline_rasters() -> list[Path]:
    """Discover baseline raster inputs in the bundle."""
    if not CORE_RASTER_ROOT.exists():
        return []
    rasters = [p for p in CORE_RASTER_ROOT.rglob("*") if p.suffix.lower() in {".tif", ".tiff"}]
    return sorted(rasters, key=lambda p: str(p).lower())


def discover_baseline_vectors() -> list[dict]:
    """Discover baseline vector inputs (shp/gpkg/geojson)."""
    vector_paths = []
    if CORE_VECTOR_ROOT.exists():
        vector_paths.extend(
            [p for p in CORE_VECTOR_ROOT.rglob("*") if p.suffix.lower() in {".shp", ".gpkg", ".geojson", ".json"}]
        )
    if GEOPACKAGE_PATH.exists():
        vector_paths.append(GEOPACKAGE_PATH)

    catalog: list[dict] = []
    for path in sorted(vector_paths, key=lambda p: str(p).lower()):
        if path.suffix.lower() == ".gpkg":
            try:
                import fiona
                for layer_name in fiona.listlayers(path):
                    catalog.append({"label": f"{path.name}:{layer_name}", "path": path, "layer": layer_name})
            except Exception:
                catalog.append({"label": path.name, "path": path, "layer": None})
        else:
            catalog.append({"label": path.name, "path": path, "layer": None})
    return catalog


def _normalize_raster_band(band: np.ndarray) -> np.ndarray:
    band = band.astype("float32")
    if not np.isfinite(band).any():
        return np.zeros(band.shape, dtype=np.uint8)
    finite = band[np.isfinite(band)]
    vmin, vmax = np.nanpercentile(finite, [2, 98])
    if vmin == vmax:
        vmin = float(np.nanmin(finite))
        vmax = float(np.nanmax(finite))
        if vmin == vmax:
            vmax = vmin + 1.0
    scaled = (band - vmin) / (vmax - vmin)
    scaled = np.clip(scaled, 0.0, 1.0)
    return (scaled * 255).astype(np.uint8)


@st.cache_data(ttl=24 * 60 * 60)
def load_raster_preview(path_str: str, max_size: int = 512) -> tuple[np.ndarray, list[list[float]]] | None:
    """Load a raster preview and bounds in WGS84 for map overlay."""
    path = Path(path_str)
    if not path.exists():
        return None
    try:
        import rasterio
        from rasterio.enums import Resampling
        from rasterio.transform import array_bounds
        from rasterio.warp import calculate_default_transform, reproject

        with rasterio.open(path) as src:
            src_crs = src.crs or rasterio.crs.CRS.from_epsg(4326)
            dst_crs = rasterio.crs.CRS.from_epsg(4326)
            dst_transform, dst_width, dst_height = calculate_default_transform(
                src_crs, dst_crs, src.width, src.height, *src.bounds
            )
            orig_width, orig_height = dst_width, dst_height
            scale = min(max_size / dst_width, max_size / dst_height, 1.0)
            if scale < 1.0:
                dst_width = max(1, int(dst_width * scale))
                dst_height = max(1, int(dst_height * scale))
                scale_x = orig_width / dst_width
                scale_y = orig_height / dst_height
                dst_transform = dst_transform * rasterio.Affine.scale(scale_x, scale_y)

            band_count = min(src.count, 3) if src.count > 0 else 1
            dst = np.zeros((band_count, dst_height, dst_width), dtype=np.float32)

            for i in range(band_count):
                reproject(
                    source=rasterio.band(src, i + 1),
                    destination=dst[i],
                    src_transform=src.transform,
                    src_crs=src_crs,
                    dst_transform=dst_transform,
                    dst_crs=dst_crs,
                    resampling=Resampling.bilinear,
                )

            if src.nodata is not None:
                dst = np.where(dst == src.nodata, np.nan, dst)

            if band_count == 1:
                band = dst[0]
                rgb = np.dstack([_normalize_raster_band(band)] * 3)
            else:
                rgb_bands = [_normalize_raster_band(dst[i]) for i in range(band_count)]
                if len(rgb_bands) < 3:
                    rgb_bands += [rgb_bands[-1]] * (3 - len(rgb_bands))
                rgb = np.dstack(rgb_bands[:3])

            bounds = array_bounds(dst_height, dst_width, dst_transform)
            leaflet_bounds = bounds_to_leaflet([bounds[0], bounds[1], bounds[2], bounds[3]])
            return rgb, leaflet_bounds
    except Exception:
        return None


@st.cache_data(ttl=24 * 60 * 60)
def load_vector_preview(
    path_str: str,
    layer: str | None = None,
    force_epsg: int | None = None,
    max_features: int | None = None,
) -> tuple[dict, list[float], list[str]] | None:
    """Load vector data and return GeoJSON + bounds in WGS84."""
    path = Path(path_str)
    if not path.exists():
        return None
    try:
        import geopandas as gpd

        gdf = gpd.read_file(path_str, layer=layer)
        if gdf.empty:
            return None
        if force_epsg is not None:
            gdf = gdf.set_crs(f"EPSG:{force_epsg}", allow_override=True)
        elif gdf.crs is None:
            bounds = gdf.total_bounds.tolist()
            if not bounds_look_wgs84(bounds):
                gdf = gdf.set_crs("EPSG:32646", allow_override=True)
            else:
                gdf = gdf.set_crs("EPSG:4326")
        elif gdf.crs.to_epsg() == 4326:
            bounds = gdf.total_bounds.tolist()
            if not bounds_look_wgs84(bounds):
                gdf = gdf.set_crs("EPSG:32646", allow_override=True)
        if gdf.crs.to_epsg() != 4326:
            gdf = gdf.to_crs("EPSG:4326")
        if max_features is not None and len(gdf) > max_features:
            gdf = gdf.sample(max_features, random_state=42)
        bounds = gdf.total_bounds.tolist()
        geom_types = sorted({str(g) for g in gdf.geom_type.unique()})
        return json.loads(gdf.to_json()), bounds, geom_types
    except Exception:
        return None


def csv_points_to_geojson(df: pd.DataFrame) -> tuple[dict, list[float]] | None:
    """Convert a CSV dataframe with lat/lon columns into GeoJSON and bounds."""
    if df is None or df.empty:
        return None
    cols = {c.lower(): c for c in df.columns}
    lat_col = cols.get("latitude") or cols.get("lat") or cols.get("y")
    lon_col = cols.get("longitude") or cols.get("lon") or cols.get("lng") or cols.get("x")
    if not lat_col or not lon_col:
        return None
    try:
        import geopandas as gpd
        gdf = gpd.GeoDataFrame(
            df.copy(),
            geometry=gpd.points_from_xy(df[lon_col], df[lat_col]),
            crs="EPSG:4326",
        )
        bounds = gdf.total_bounds.tolist()
        return json.loads(gdf.to_json()), bounds
    except Exception:
        return None


def bounds_look_wgs84(bounds: list[float]) -> bool:
    try:
        minx, miny, maxx, maxy = [float(v) for v in bounds]
    except Exception:
        return False
    if not np.isfinite([minx, miny, maxx, maxy]).all():
        return False
    return (
        -180 <= minx <= 180
        and -180 <= maxx <= 180
        and -90 <= miny <= 90
        and -90 <= maxy <= 90
    )


def bounds_to_leaflet(bounds: list[float]) -> list[list[float]]:
    """Convert bounds [minx, miny, maxx, maxy] to Leaflet bounds."""
    return [[bounds[1], bounds[0]], [bounds[3], bounds[2]]]


def merge_leaflet_bounds(bounds_list: list[list[list[float]]]) -> list[list[float]]:
    """Merge Leaflet bounds into a single bounding box."""
    min_lat = min(b[0][0] for b in bounds_list)
    min_lon = min(b[0][1] for b in bounds_list)
    max_lat = max(b[1][0] for b in bounds_list)
    max_lon = max(b[1][1] for b in bounds_list)
    return [[min_lat, min_lon], [max_lat, max_lon]]


def build_edge_geojson(roads_df: pd.DataFrame, nodes_df: pd.DataFrame) -> dict | None:
    """Build line GeoJSON from edge list and node coordinates."""
    if roads_df is None or nodes_df is None or roads_df.empty or nodes_df.empty:
        return None
    if "source" not in roads_df.columns or "target" not in roads_df.columns:
        return None

    nodes = nodes_df.copy()
    if "Habitation" not in nodes.columns and "habitation" in nodes.columns:
        nodes["Habitation"] = nodes["habitation"]
    if "latitude" not in nodes.columns or "longitude" not in nodes.columns:
        return None

    coords = nodes.set_index("Habitation")[["latitude", "longitude"]].to_dict("index")
    lines = []
    for _, row in roads_df.iterrows():
        src = coords.get(str(row["source"]))
        tgt = coords.get(str(row["target"]))
        if not src or not tgt:
            continue
        lines.append(
            {
                "source": row["source"],
                "target": row["target"],
                "geometry": [(src["longitude"], src["latitude"]), (tgt["longitude"], tgt["latitude"])],
            }
        )

    if not lines:
        return None
    try:
        import geopandas as gpd
        from shapely.geometry import LineString

        gdf = gpd.GeoDataFrame(
            lines,
            geometry=[LineString(item["geometry"]) for item in lines],
            crs="EPSG:4326",
        )
        return json.loads(gdf.to_json())
    except Exception:
        return None


def normalize_custom_results(results_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize custom upload results to dashboard baseline schema."""
    df = results_df.copy()

    if "Habitation" not in df.columns and "habitation" in df.columns:
        df["Habitation"] = df["habitation"]

    df["predicted_crai"] = pd.to_numeric(df.get("predicted_crai"), errors="coerce").fillna(0.0)
    df["predicted_crai"] = df["predicted_crai"].clip(0.0, 1.0)
    df["hazard_probability"] = 1.0 - df["predicted_crai"]
    df["accessibility_category"] = df["predicted_crai"].apply(get_risk_category)
    return df


def load_custom_cached_results() -> pd.DataFrame | None:
    """Load last custom results from disk when session state is empty."""
    if not CUSTOM_RESULTS_PATH.exists():
        return None
    try:
        return pd.read_parquet(CUSTOM_RESULTS_PATH)
    except Exception:
        return None


def generate_synthetic_road_network(points_df: pd.DataFrame, neighbors: int = 3) -> pd.DataFrame | None:
    """Generate a simple road network using KNN links between points."""
    if points_df is None or points_df.empty:
        return None
    if "latitude" not in points_df.columns or "longitude" not in points_df.columns:
        return None

    coords = points_df[["latitude", "longitude"]].to_numpy(dtype=float)
    if len(coords) < 2:
        return None

    names = points_df.get("Habitation")
    if names is None:
        names = points_df.get("habitation")
    if names is None:
        names = pd.Series([f"Node_{idx:04d}" for idx in range(len(coords))])

    k = min(neighbors + 1, len(coords))
    nn = NearestNeighbors(n_neighbors=k, metric="haversine")
    nn.fit(np.radians(coords))
    distances, indices = nn.kneighbors(np.radians(coords))

    edges = []
    for i, (dist_list, idx_list) in enumerate(zip(distances, indices)):
        for dist, j in zip(dist_list[1:], idx_list[1:]):
            edges.append(
                {
                    "source": str(names.iloc[i]),
                    "target": str(names.iloc[j]),
                    "weight": float(dist * 6371.0),
                }
            )

    if not edges:
        return None

    edge_df = pd.DataFrame(edges)
    edge_df["edge_key"] = edge_df.apply(
        lambda row: "||".join(sorted([row["source"], row["target"]])), axis=1
    )
    edge_df = edge_df.drop_duplicates(subset=["edge_key"]).drop(columns=["edge_key"])
    return edge_df


def get_active_dataset() -> tuple[pd.DataFrame | None, str]:
    """Return the active dataset and source label."""
    source = st.session_state.get("data_source", "West Garo Hills (baseline)")
    if source == "Custom upload":
        custom_df = st.session_state.get("custom_normalized_df")
        if custom_df is None:
            cached = load_custom_cached_results()
            if cached is not None:
                st.session_state["custom_normalized_df"] = cached
                return cached.copy(), source
            return None, source
        return custom_df.copy(), source
    return load_web_baseline(), source


def get_active_road_network(source: str, baseline_df: pd.DataFrame | None = None) -> pd.DataFrame | None:
    """Return road network for active dataset (custom or default)."""
    if source == "Custom upload":
        custom_roads = st.session_state.get("custom_roads_df")
        if custom_roads is None and CUSTOM_ROADS_PATH.exists():
            try:
                custom_roads = pd.read_csv(CUSTOM_ROADS_PATH)
                st.session_state["custom_roads_df"] = custom_roads
            except Exception:
                custom_roads = None

        if custom_roads is None and baseline_df is not None:
            synthetic = generate_synthetic_road_network(baseline_df)
            if synthetic is not None:
                st.session_state["custom_roads_df"] = synthetic
                st.session_state["custom_roads_generated"] = True
                return synthetic

        if custom_roads is None or custom_roads.empty:
            return None
        return custom_roads.copy()
    return load_road_network()


@st.cache_data(ttl=24 * 60 * 60)
def load_web_baseline() -> pd.DataFrame | None:
    """Load production baseline and normalize schema for dashboard use."""
    baseline_candidates = [
        DERIVED_ROOT / "web_baseline_crai.parquet",
        DERIVED_ROOT / "web_baseline_risk.geoparquet",
    ]

    baseline_path = next((p for p in baseline_candidates if p.exists()), None)
    if baseline_path is None:
        return None

    try:
        df = pd.read_parquet(baseline_path)
    except Exception as exc:
        st.error(f"Unable to read baseline file: {exc}")
        return None

    if "predicted_crai" not in df.columns:
        if "hazard_probability" in df.columns:
            df["predicted_crai"] = 1.0 - df["hazard_probability"].astype(float)
        else:
            st.error("Baseline file must contain either 'predicted_crai' or 'hazard_probability'.")
            return None

    df["predicted_crai"] = df["predicted_crai"].astype(float).clip(0.0, 1.0)
    df["hazard_probability"] = 1.0 - df["predicted_crai"]
    df["accessibility_category"] = df["predicted_crai"].apply(get_risk_category)

    if "Habitation" not in df.columns and "habitation" in df.columns:
        df["Habitation"] = df["habitation"]
    if "Block" not in df.columns and "block" in df.columns:
        df["Block"] = df["block"]

    return df


@st.cache_data(ttl=24 * 60 * 60)
def load_road_network() -> pd.DataFrame | None:
    """Load road network from default engineering edge table."""
    if not DEFAULT_ROADS_TABLE.exists():
        return None
    try:
        roads_df = pd.read_csv(DEFAULT_ROADS_TABLE)
    except Exception as exc:
        st.error(f"Unable to read road network table: {exc}")
        return None

    required_cols = {"source", "target"}
    missing = required_cols - set(roads_df.columns)
    if missing:
        st.error(f"Road network is missing required columns: {sorted(missing)}")
        return None

    if "weight" not in roads_df.columns:
        roads_df["weight"] = 1.0

    return roads_df


@st.cache_data(ttl=24 * 60 * 60)
def load_edge_vulnerability_table() -> pd.DataFrame | None:
    """Load precomputed edge vulnerability when available."""
    if not DEFAULT_EDGE_VULNERABILITY.exists():
        return None
    try:
        return pd.read_csv(DEFAULT_EDGE_VULNERABILITY)
    except Exception:
        return None


def to_percent(part: int, total: int) -> str:
    """Render share as a percentage string."""
    if total <= 0:
        return "0.0%"
    return f"{(part / total) * 100:.1f}%"

# ============================================================================
# PAGE HEADER - PROFESSIONAL RESEARCH BRANDING
# ============================================================================

def render_header():
    """Render professional research header."""
    st.markdown("""
    <div style="text-align: center; padding: 1rem 0 0.5rem 0;">
        <h1 style="margin-bottom: 0.2rem; font-size: 2.4rem;">DEWS</h1>
        <p style="font-size: 1.05rem; color: #555; margin: 0;">
            Disaster Emergency Warning System &mdash; Infrastructure Accessibility & Climate Resilience Analysis
        </p>
    </div>
    """, unsafe_allow_html=True)
    st.divider()

# ============================================================================
# MAIN APPLICATION
# ============================================================================

def main():
    render_header()
    
    # Sidebar: Research metadata
    with st.sidebar:
        st.markdown("### 📋 Study Area")
        st.write("**Region:** West Garo Hills, Meghalaya, India")
        st.write("**Coverage:** 1,169 habitations")
        st.write("**Hazard:** Monsoon-triggered landslides + extreme rainfall")

        st.divider()

        st.markdown("### 🧭 Engineering Operating Mode")
        st.caption("Use this platform as a decision-support console for road access resilience.")
        design_return_period = st.selectbox(
            "Design Return Period",
            options=["10-year event", "25-year event", "50-year event", "100-year event"],
            index=1,
            help="Controls interpretation of design conservatism in intervention planning.",
        )
        st.session_state["design_return_period"] = design_return_period
        
        st.divider()
        
        st.markdown("### 🔍 Research Standards")
        st.write("- **Accessibility:** IS 14496:2017 (Indian Accessibility Code)")
        st.write("- **Risk Analysis:** IEC 61025 (FMEA)")
        st.write("- **CV Method:** Spatial 5-fold (prevent autocorrelation)")
        
        st.divider()
        
        st.markdown("### 📚 Citation")
        st.markdown("""
        Climate-Resilient Accessibility Index (CRAI) for rural habitations.
        Predicts emergency accessibility under monsoon conditions.
        """)

        st.divider()

        st.markdown("### 🗂️ Data Source")
        data_options = ["West Garo Hills (baseline)", "Custom upload"]
        default_source = "Custom upload" if "custom_normalized_df" in st.session_state else "West Garo Hills (baseline)"
        selected_source = st.radio(
            "Analysis Data Source",
            options=data_options,
            index=data_options.index(default_source),
            help="Choose which dataset feeds all dashboard tabs.",
        )
        st.session_state["data_source"] = selected_source
    
    # Tab structure reorganized for civil engineering workflow
    tabs = st.tabs([
        "🏗️ Infrastructure Serviceability",
        "🧩 Custom Area Analysis",
        "🗺️ Input Layers",
        "⚠️ Design Storm Scenarios", 
        "🛣️ Network Criticality",
        "🔧 Intervention Portfolio",
        "📊 Research Validation",
        "📖 Engineering Methodology"
    ])
    
    with tabs[0]:
        render_infrastructure_assessment()
    
    with tabs[1]:
        render_custom_area_analysis()

    with tabs[2]:
        render_input_layers_viewer()
    
    with tabs[3]:
        render_hazard_analysis()
    
    with tabs[4]:
        render_road_network_design()
    
    with tabs[5]:
        render_infrastructure_planning()
    
    with tabs[6]:
        render_research_validation()

    with tabs[7]:
        render_methodology()


# ============================================================================
# TAB 1: INFRASTRUCTURE ASSESSMENT
# ============================================================================

def render_infrastructure_assessment():
    """Primary tab: Accessibility assessment and community resilience."""
    st.markdown("## Infrastructure Serviceability Dashboard")
    st.write("Civil engineering view of access service levels, emergency isolation exposure, and maintenance urgency.")

    baseline_df, source = get_active_dataset()
    if baseline_df is None or baseline_df.empty:
        if source == "Custom upload":
            st.error("No custom dataset loaded. Run Custom Area Analysis first.")
        else:
            st.error("No accessibility baseline available. Run ml_crai_engine.py first.")
        return

    st.caption(f"Data source: {source}")

    total_assets = len(baseline_df)
    metrics = {
        "L1_Safe": int((baseline_df["accessibility_category"] == "L1_Safe").sum()),
        "L2_Watch": int((baseline_df["accessibility_category"] == "L2_Watch").sum()),
        "L3_Alert": int((baseline_df["accessibility_category"] == "L3_Alert").sum()),
        "L4_Critical": int((baseline_df["accessibility_category"] == "L4_Critical").sum()),
    }

    serviceability_index = baseline_df["predicted_crai"].mean() * 100
    isolation_exposure = metrics["L4_Critical"] + metrics["L3_Alert"]

    st.markdown("### Executive KPIs")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Network Serviceability Index", f"{serviceability_index:.1f}%")
    with col2:
        st.metric("L4 Critical Communities", metrics["L4_Critical"], delta=to_percent(metrics["L4_Critical"], total_assets))
    with col3:
        st.metric("L3+L4 Isolation Exposure", isolation_exposure, delta=to_percent(isolation_exposure, total_assets), delta_color="inverse")
    with col4:
        st.metric("Mean Travel-Time Multiplier", f"{(1.0 / max(baseline_df['predicted_crai'].mean(), 0.1)):.2f}x")

    st.markdown("### Serviceability Level Distribution")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("✓ L1 Safe", metrics["L1_Safe"], delta=to_percent(metrics["L1_Safe"], total_assets), delta_color="off")
    with c2:
        st.metric("⚠ L2 Watch", metrics["L2_Watch"], delta=to_percent(metrics["L2_Watch"], total_assets), delta_color="off")
    with c3:
        st.metric("⛔ L3 Alert", metrics["L3_Alert"], delta=to_percent(metrics["L3_Alert"], total_assets), delta_color="off")
    with c4:
        st.metric("🚨 L4 Critical", metrics["L4_Critical"], delta=to_percent(metrics["L4_Critical"], total_assets), delta_color="inverse")

    # Visual chart of distribution
    dist_chart_df = pd.DataFrame({
        "Level": ["L1 Safe", "L2 Watch", "L3 Alert", "L4 Critical"],
        "Count": [metrics["L1_Safe"], metrics["L2_Watch"], metrics["L3_Alert"], metrics["L4_Critical"]],
    })
    st.bar_chart(dist_chart_df, x="Level", y="Count", color="#1a4d7a", height=250)

    st.markdown(
        """
    <div class="research-citation">
    <b>Decision Rule:</b> Prioritize capital and maintenance on L4 first, then L3 corridors that feed healthcare and evacuation routes.
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown("### Spatial Serviceability Map")
    if "latitude" in baseline_df.columns and "longitude" in baseline_df.columns:
        center_lat = baseline_df["latitude"].median()
        center_lon = baseline_df["longitude"].median()
    else:
        center_lat = baseline_df["y_coord"].median() if "y_coord" in baseline_df.columns else 25.6
        center_lon = baseline_df["x_coord"].median() if "x_coord" in baseline_df.columns else 90.2

    m = folium.Map(location=[center_lat, center_lon], zoom_start=10, tiles="CartoDB positron")
    for _, row in baseline_df.iterrows():
        lat = row.get("latitude", row.get("y_coord"))
        lon = row.get("longitude", row.get("x_coord"))
        if pd.isna(lat) or pd.isna(lon):
            continue

        category = row["accessibility_category"]
        risk_info = RISK_LEVELS[category]
        popup_text = (
            f"<b>{row.get('Habitation', 'Unknown')}</b><br>"
            f"Block: {row.get('Block', 'N/A')}<br>"
            f"CRAI: {row['predicted_crai']:.3f}<br>"
            f"Serviceability: {risk_info['label']}"
        )

        folium.CircleMarker(
            location=[lat, lon],
            radius=7 if category == "L4_Critical" else 5,
            color=risk_info["color"],
            fill=True,
            fill_color=risk_info["color"],
            fill_opacity=0.85,
            weight=2,
            popup=popup_text,
        ).add_to(m)

    # Add map legend
    legend_html = """
    <div style="position: fixed; bottom: 30px; left: 30px; z-index: 1000;
                background: white; padding: 10px 14px; border-radius: 6px;
                border: 2px solid #999; font-size: 13px; line-height: 1.8;">
        <b>Serviceability Level</b><br>
        <i style="background:#2e7d32; width:12px; height:12px; display:inline-block; border-radius:50%; margin-right:6px;"></i> L1: Safe (CRAI &ge; 0.50)<br>
        <i style="background:#f57c00; width:12px; height:12px; display:inline-block; border-radius:50%; margin-right:6px;"></i> L2: Watch (0.30&ndash;0.50)<br>
        <i style="background:#ff6f00; width:12px; height:12px; display:inline-block; border-radius:50%; margin-right:6px;"></i> L3: Alert (0.15&ndash;0.30)<br>
        <i style="background:#d32f2f; width:12px; height:12px; display:inline-block; border-radius:50%; margin-right:6px;"></i> L4: Critical (&lt; 0.15)
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    folium_static(m, width=1200, height=520)

    st.markdown("### Priority Register (Top 20 for Field Validation)")
    register_cols = ["Habitation", "Block", "predicted_crai", "accessibility_category"]
    register_cols = [c for c in register_cols if c in baseline_df.columns]
    priority_register = baseline_df.sort_values("predicted_crai", ascending=True).head(20)[register_cols].copy()
    priority_register = priority_register.rename(
        columns={
            "predicted_crai": "CRAI Score",
            "accessibility_category": "Serviceability Level",
        }
    )
    st.dataframe(priority_register, use_container_width=True, hide_index=True)

    csv_data = priority_register.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Priority Register (CSV)",
        data=csv_data,
        file_name=f"serviceability_priority_register_{datetime.now(timezone.utc).date()}.csv",
        mime="text/csv",
    )


# ============================================================================
# TAB 2: CUSTOM AREA ANALYSIS
# ============================================================================

def render_custom_area_analysis():
    """Run CRAI predictions on user-uploaded data."""

    st.markdown("## Custom Area Analysis")
    st.write("Upload your habitation data to generate CRAI outputs similar to the WGH baseline.")

    with st.form("custom_area_form"):
        habitations_file = st.file_uploader(
            "Habitations CSV (required)",
            type=["csv"],
            help="Required columns: latitude, longitude, population. Optional: habitation/name.",
        )
        dem_file = st.file_uploader(
            "DEM GeoTIFF (optional)",
            type=["tif", "tiff"],
            help="Improves terrain accuracy for slope/aspect estimation.",
        )
        lsz_file = st.file_uploader(
            "Landslide Susceptibility Raster (optional)",
            type=["tif", "tiff"],
            help="Optional LSZ layer (values 1-5 or normalized).",
        )
        service_points_file = st.file_uploader(
            "Service Points CSV (optional)",
            type=["csv"],
            help="Columns: type, latitude, longitude (e.g., hospital, school, market).",
        )
        roads_file = st.file_uploader(
            "Road Network CSV (optional)",
            type=["csv"],
            help="Columns: source, target, weight (optional). Enables road network tab for custom data.",
        )
        submitted = st.form_submit_button("Run Custom Analysis")

    if not submitted:
        return

    if habitations_file is None:
        st.error("Please upload a habitations CSV to continue.")
        return

    try:
        habitations_df = pd.read_csv(BytesIO(habitations_file.getvalue()))
    except Exception as exc:
        st.error(f"Could not read habitations CSV: {exc}")
        return

    validation = validate_habitations_csv(habitations_df)
    if not validation.is_valid:
        for err in validation.errors:
            st.error(err)
        return

    if validation.summary:
        st.success(f"Habitations loaded: {validation.summary}")
    for warn in validation.warnings:
        st.warning(warn)

    service_df = None
    if service_points_file is not None:
        try:
            service_df = pd.read_csv(BytesIO(service_points_file.getvalue()))
        except Exception as exc:
            st.error(f"Could not read service points CSV: {exc}")
            return

        svc_validation = validate_service_points_csv(service_df)
        if not svc_validation.is_valid:
            for err in svc_validation.errors:
                st.error(err)
            return
        for warn in svc_validation.warnings:
            st.warning(warn)
        if svc_validation.summary:
            st.info(f"Service points: {svc_validation.summary}")

    layer_manifest = {"rasters": {}, "vectors": {}}
    habitations_path = persist_dataframe_csv(
        habitations_df,
        CUSTOM_UPLOAD_ROOT / "custom_habitations.csv",
    )
    layer_manifest["vectors"]["Habitations CSV"] = str(habitations_path)

    if service_df is not None:
        service_path = persist_dataframe_csv(
            service_df,
            CUSTOM_UPLOAD_ROOT / "custom_service_points.csv",
        )
        layer_manifest["vectors"]["Service Points CSV"] = str(service_path)

    if roads_file is not None:
        try:
            roads_df = pd.read_csv(BytesIO(roads_file.getvalue()))
        except Exception as exc:
            st.error(f"Could not read roads CSV: {exc}")
            return

        required_cols = {"source", "target"}
        missing_cols = required_cols - set(roads_df.columns)
        if missing_cols:
            st.error(f"Roads CSV missing columns: {sorted(missing_cols)}")
            return

        if "weight" not in roads_df.columns:
            roads_df["weight"] = 1.0
        st.session_state["custom_roads_df"] = roads_df
        st.session_state["custom_roads_generated"] = False
        CUSTOM_ROADS_PATH.parent.mkdir(parents=True, exist_ok=True)
        roads_df.to_csv(CUSTOM_ROADS_PATH, index=False)
        layer_manifest["roads_csv"] = str(CUSTOM_ROADS_PATH)

    dem_path = None
    lsz_path = None
    if dem_file is not None:
        dem_validation = validate_dem_raster(BytesIO(dem_file.getvalue()))
        if not dem_validation.is_valid:
            for err in dem_validation.errors:
                st.error(err)
            return
        for warn in dem_validation.warnings:
            st.warning(warn)
        if dem_validation.summary:
            st.info(f"DEM: {dem_validation.summary}")
        dem_suffix = Path(dem_file.name).suffix or ".tif"
        dem_path = persist_uploaded_bytes(
            BytesIO(dem_file.getvalue()),
            CUSTOM_UPLOAD_ROOT / f"custom_dem{dem_suffix}",
        )
        layer_manifest["rasters"]["DEM"] = str(dem_path)

    if lsz_file is not None:
        lsz_validation = validate_lsz_raster(BytesIO(lsz_file.getvalue()))
        if not lsz_validation.is_valid:
            for err in lsz_validation.errors:
                st.error(err)
            return
        for warn in lsz_validation.warnings:
            st.warning(warn)
        if lsz_validation.summary:
            st.info(f"LSZ: {lsz_validation.summary}")
        lsz_suffix = Path(lsz_file.name).suffix or ".tif"
        lsz_path = persist_uploaded_bytes(
            BytesIO(lsz_file.getvalue()),
            CUSTOM_UPLOAD_ROOT / f"custom_lsz{lsz_suffix}",
        )
        layer_manifest["rasters"]["LSZ"] = str(lsz_path)

    try:
        uploaded = UploadedFiles(
            habitations_df=habitations_df,
            dem_path=dem_path,
            lsz_path=lsz_path,
            service_points_df=service_df,
        )
        with st.spinner("Running CRAI predictions on your data..."):
            result = run_custom_analysis(uploaded)
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.info("Run `python ml_crai_engine.py` first to generate model artifacts.")
        return
    except Exception as exc:
        st.error(f"Custom analysis failed: {exc}")
        return

    st.session_state["custom_layer_manifest"] = layer_manifest
    save_custom_layer_manifest(layer_manifest)

    results_df = result.predictions_df.copy()
    normalized_df = normalize_custom_results(results_df)
    st.session_state["custom_normalized_df"] = normalized_df
    st.session_state["data_source"] = "Custom upload"
    CUSTOM_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    normalized_df.to_parquet(CUSTOM_RESULTS_PATH, index=False)
    st.success(result.diagnostics.get("summary", "Custom analysis completed."))

    risk_order = ["Safe", "Watch", "Alert", "Red Alert"]
    risk_counts = results_df["risk_level"].value_counts().reindex(risk_order, fill_value=0)

    st.markdown("### Custom Area Risk Summary")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Safe", int(risk_counts.get("Safe", 0)))
    k2.metric("Watch", int(risk_counts.get("Watch", 0)))
    k3.metric("Alert", int(risk_counts.get("Alert", 0)))
    k4.metric("Red Alert", int(risk_counts.get("Red Alert", 0)))

    st.markdown("### Custom Area Map")
    if results_df["latitude"].notna().any() and results_df["longitude"].notna().any():
        center_lat = results_df["latitude"].median()
        center_lon = results_df["longitude"].median()
    else:
        center_lat, center_lon = 25.6, 90.2

    risk_colors = {
        "Safe": COLORS["success"],
        "Watch": COLORS["warning"],
        "Alert": "#ff6f00",
        "Red Alert": COLORS["danger"],
    }

    custom_map = folium.Map(location=[center_lat, center_lon], zoom_start=10, tiles="CartoDB positron")
    for _, row in results_df.iterrows():
        lat = row.get("latitude")
        lon = row.get("longitude")
        if pd.isna(lat) or pd.isna(lon):
            continue

        risk_level = row.get("risk_level", "Safe")
        color = risk_colors.get(risk_level, "#616161")
        popup_text = (
            f"<b>{row.get('Habitation', 'Unknown')}</b><br>"
            f"CRAI: {row.get('predicted_crai', 0):.3f}<br>"
            f"Risk: {risk_level}"
        )

        folium.CircleMarker(
            location=[lat, lon],
            radius=7 if risk_level == "Red Alert" else 5,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.85,
            weight=2,
            popup=popup_text,
        ).add_to(custom_map)

    folium_static(custom_map, width=1200, height=520)

    st.markdown("### Custom Area Results")
    display_cols = ["Habitation", "predicted_crai", "risk_level", "latitude", "longitude"]
    display_cols = [c for c in display_cols if c in results_df.columns]
    st.dataframe(results_df[display_cols], use_container_width=True, hide_index=True)

    csv_data = results_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Custom Results (CSV)",
        data=csv_data,
        file_name=f"custom_crai_results_{datetime.now(timezone.utc).date()}.csv",
        mime="text/csv",
    )


# ============================================================================
# TAB 3: INPUT LAYER VIEWER
# ============================================================================

def render_input_layers_viewer():
    """Visualize baseline and custom input layers on a map."""
    st.markdown("## Input Layer Viewer")
    st.write("Toggle technical input rasters and vectors to preview them on the map.")
    st.caption("Large rasters are downsampled for quick preview.")

    baseline_rasters = discover_baseline_rasters()
    baseline_vectors = discover_baseline_vectors()
    custom_manifest = get_custom_layer_manifest()

    baseline_raster_options = {
        _relative_name(path, CORE_RASTER_ROOT): path
        for path in baseline_rasters
    }
    baseline_vector_options = {entry["label"]: entry for entry in baseline_vectors}

    custom_raster_options = {
        name: Path(path)
        for name, path in custom_manifest.get("rasters", {}).items()
    }
    custom_vector_options = {
        name: Path(path)
        for name, path in custom_manifest.get("vectors", {}).items()
    }

    roads_df = st.session_state.get("custom_roads_df")
    nodes_df = st.session_state.get("custom_normalized_df")
    has_roads_edges = (
        (roads_df is not None or CUSTOM_ROADS_PATH.exists())
        and (nodes_df is not None or CUSTOM_RESULTS_PATH.exists())
    )

    st.markdown("### Layer Selection")
    selection_state = st.session_state.get("input_layer_selection", {})
    default_baseline_rasters = selection_state.get("baseline_rasters", [])
    default_baseline_vectors = selection_state.get("baseline_vectors", [])
    default_custom_rasters = selection_state.get("custom_rasters", [])
    default_custom_vectors = selection_state.get("custom_vectors", [])
    default_show_all = selection_state.get("show_all_baseline", False)
    default_auto_zoom = selection_state.get("auto_zoom", True)
    default_expand_panel = selection_state.get("expand_layer_panel", False)
    default_fullscreen = selection_state.get("fullscreen_map", True)
    default_opacity = selection_state.get("raster_opacity", 0.6)
    default_preview_size = selection_state.get("preview_size", 384)
    default_force_epsg = selection_state.get("force_epsg", False)

    with st.form("input_layer_selection_form"):
        show_all_baseline = st.checkbox(
            "Show all West Garo Hills inputs",
            value=default_show_all,
            help="Loads all baseline rasters and vectors. This may take time.",
        )
        auto_zoom = st.checkbox("Auto-zoom to selected layers", value=default_auto_zoom)
        expand_layer_panel = st.checkbox("Keep layer panel expanded", value=default_expand_panel)
        fullscreen_map = st.checkbox("Enable fullscreen map", value=default_fullscreen)
        raster_opacity = st.slider("Raster opacity", 0.2, 1.0, float(default_opacity), 0.1)
        preview_size = st.slider("Raster preview size (px)", 256, 1024, int(default_preview_size), 64)
        force_epsg = st.checkbox(
            "Assume EPSG:32646 for baseline vectors",
            value=default_force_epsg,
            help="Use this if vector layers look misplaced or inaccurate.",
        )

        left, right = st.columns(2)
        with left:
            selected_base_rasters = st.multiselect(
                "Baseline rasters",
                options=list(baseline_raster_options.keys()),
                default=default_baseline_rasters,
            )
            selected_base_vectors = st.multiselect(
                "Baseline vectors",
                options=list(baseline_vector_options.keys()),
                default=default_baseline_vectors,
            )
        with right:
            selected_custom_rasters = st.multiselect(
                "Custom rasters",
                options=list(custom_raster_options.keys()),
                default=default_custom_rasters,
            )
            custom_vector_labels = list(custom_vector_options.keys())
            if has_roads_edges:
                custom_vector_labels.append("Custom Roads (edges)")
            selected_custom_vectors = st.multiselect(
                "Custom vectors",
                options=custom_vector_labels,
                default=default_custom_vectors,
            )

        applied = st.form_submit_button("Apply layers")

    if applied:
        if show_all_baseline:
            selected_base_rasters = list(baseline_raster_options.keys())
            selected_base_vectors = list(baseline_vector_options.keys())
        st.session_state["input_layer_selection"] = {
            "baseline_rasters": selected_base_rasters,
            "baseline_vectors": selected_base_vectors,
            "custom_rasters": selected_custom_rasters,
            "custom_vectors": selected_custom_vectors,
            "show_all_baseline": show_all_baseline,
            "auto_zoom": auto_zoom,
            "expand_layer_panel": expand_layer_panel,
            "fullscreen_map": fullscreen_map,
            "raster_opacity": raster_opacity,
            "preview_size": preview_size,
            "force_epsg": force_epsg,
        }
    else:
        selected_base_rasters = default_baseline_rasters
        selected_base_vectors = default_baseline_vectors
        selected_custom_rasters = default_custom_rasters
        selected_custom_vectors = default_custom_vectors
        show_all_baseline = default_show_all
        auto_zoom = default_auto_zoom
        expand_layer_panel = default_expand_panel
        fullscreen_map = default_fullscreen
        raster_opacity = float(default_opacity)
        preview_size = int(default_preview_size)
        force_epsg = default_force_epsg

    if not st.session_state.get("input_layer_selection"):
        st.info("Use the selections above and click 'Apply layers' to render the map.")

    custom_layers_selected = bool(selected_custom_rasters or selected_custom_vectors)
    custom_edges_selected = "Custom Roads (edges)" in selected_custom_vectors

    if custom_layers_selected and nodes_df is None and CUSTOM_RESULTS_PATH.exists():
        nodes_df = load_custom_cached_results()
        if nodes_df is not None:
            st.session_state["custom_normalized_df"] = nodes_df

    if custom_edges_selected and roads_df is None and CUSTOM_ROADS_PATH.exists():
        try:
            roads_df = pd.read_csv(CUSTOM_ROADS_PATH)
            st.session_state["custom_roads_df"] = roads_df
        except Exception:
            roads_df = None

    def center_from_frame(frame: pd.DataFrame | None, lat_col: str, lon_col: str) -> tuple[float, float] | None:
        if frame is None or frame.empty:
            return None
        if lat_col not in frame.columns or lon_col not in frame.columns:
            return None
        lat = pd.to_numeric(frame[lat_col], errors="coerce")
        lon = pd.to_numeric(frame[lon_col], errors="coerce")
        valid = lat.between(-90, 90) & lon.between(-180, 180)
        if not valid.any():
            return None
        return float(lat[valid].median()), float(lon[valid].median())

    center_lat, center_lon = 25.6, 90.2
    custom_center = None
    if custom_layers_selected:
        custom_center = center_from_frame(nodes_df, "latitude", "longitude")

    baseline_center = None
    if custom_center is None:
        baseline_df = load_web_baseline()
        if baseline_df is not None and not baseline_df.empty:
            baseline_center = center_from_frame(baseline_df, "latitude", "longitude")
            if baseline_center is None:
                baseline_center = center_from_frame(baseline_df, "y_coord", "x_coord")

    if custom_center is not None:
        center_lat, center_lon = custom_center
    elif baseline_center is not None:
        center_lat, center_lon = baseline_center

    input_map = folium.Map(location=[center_lat, center_lon], zoom_start=9, tiles="CartoDB positron")
    has_layers = False
    layer_errors = []
    layer_bounds: list[list[list[float]]] = []

    if fullscreen_map:
        from folium.plugins import Fullscreen

        Fullscreen(position="topleft", force_separate_button=True).add_to(input_map)

    def vector_style(geom_types: list[str], color: str) -> dict:
        if any("LineString" in gt for gt in geom_types):
            return {"color": color, "weight": 2, "fillOpacity": 0.0}
        if any("Polygon" in gt for gt in geom_types):
            return {"color": color, "weight": 2, "fillOpacity": 0.15}
        return {"color": color, "weight": 2, "fillOpacity": 0.0}

    for label in selected_base_rasters:
        path = baseline_raster_options[label]
        preview = load_raster_preview(str(path), max_size=preview_size)
        if preview is None:
            layer_errors.append(f"Could not load raster preview: {label}")
            continue
        folium.raster_layers.ImageOverlay(
            image=preview[0],
            bounds=preview[1],
            name=f"Baseline: {label}",
            opacity=raster_opacity,
        ).add_to(input_map)
        has_layers = True
        layer_bounds.append(preview[1])

    for label in selected_custom_rasters:
        path = custom_raster_options[label]
        preview = load_raster_preview(str(path), max_size=preview_size)
        if preview is None:
            layer_errors.append(f"Could not load raster preview: {label}")
            continue
        folium.raster_layers.ImageOverlay(
            image=preview[0],
            bounds=preview[1],
            name=f"Custom: {label}",
            opacity=raster_opacity,
        ).add_to(input_map)
        has_layers = True
        layer_bounds.append(preview[1])

    for label in selected_base_vectors:
        entry = baseline_vector_options[label]
        preview = load_vector_preview(
            str(entry["path"]),
            entry.get("layer"),
            force_epsg=32646 if force_epsg else None,
        )
        if preview is None:
            layer_errors.append(f"Could not load vector layer: {label}")
            continue
        geojson, bounds, geom_types = preview
        if not bounds_look_wgs84(bounds):
            layer_errors.append(f"{label}: bounds look non-WGS84; try EPSG:32646 override.")
            continue
        marker = None
        if any("Point" in gt for gt in geom_types):
            marker = folium.CircleMarker(radius=4, color="#1a4d7a", fill=True, fill_opacity=0.7)
        folium.GeoJson(
            geojson,
            name=f"Baseline: {label}",
            style_function=lambda _: vector_style(geom_types, "#1a4d7a"),
            marker=marker,
        ).add_to(input_map)
        has_layers = True
        layer_bounds.append(bounds_to_leaflet(bounds))

    for label in selected_custom_vectors:
        if label == "Custom Roads (edges)":
            if roads_df is None or nodes_df is None:
                layer_errors.append("Custom roads overlay requires both roads and habitation coordinates.")
                continue
            geojson = build_edge_geojson(roads_df, nodes_df)
            if geojson is None:
                layer_errors.append("Could not build custom road edges overlay.")
                continue
            folium.GeoJson(
                geojson,
                name="Custom: Roads (edges)",
                style_function=lambda _: {"color": "#e65100", "weight": 2, "fillOpacity": 0.0},
            ).add_to(input_map)
            has_layers = True
            if nodes_df is not None and "latitude" in nodes_df.columns and "longitude" in nodes_df.columns:
                min_lat = float(nodes_df["latitude"].min())
                min_lon = float(nodes_df["longitude"].min())
                max_lat = float(nodes_df["latitude"].max())
                max_lon = float(nodes_df["longitude"].max())
                layer_bounds.append([[min_lat, min_lon], [max_lat, max_lon]])
            continue

        path = custom_vector_options[label]
        try:
            df = pd.read_csv(path)
        except Exception:
            layer_errors.append(f"Could not read custom vector CSV: {label}")
            continue
        preview = csv_points_to_geojson(df)
        if preview is None:
            layer_errors.append(f"Custom vector lacks lat/lon columns: {label}")
            continue
        geojson, bounds = preview
        folium.GeoJson(
            geojson,
            name=f"Custom: {label}",
            marker=folium.CircleMarker(radius=4, color="#2e7d32", fill=True, fill_opacity=0.7),
        ).add_to(input_map)
        has_layers = True
        if bounds_look_wgs84(bounds):
            layer_bounds.append(bounds_to_leaflet(bounds))

    if has_layers:
        if auto_zoom and layer_bounds:
            input_map.fit_bounds(merge_leaflet_bounds(layer_bounds))
        folium.LayerControl(collapsed=not expand_layer_panel).add_to(input_map)
    else:
        st.info("Select one or more layers to preview them on the map.")

    map_height = 800 if fullscreen_map else 520
    folium_static(input_map, width=1200, height=map_height)

    if layer_errors:
        st.warning("Some layers could not be rendered:")
        for msg in layer_errors:
            st.write(f"- {msg}")


# ============================================================================
# TAB 2: HAZARD ANALYSIS
# ============================================================================

def render_hazard_analysis():
    """Hazard analysis with rainfall scenarios."""
    st.markdown("## Design Storm Scenarios & Serviceability Degradation")
    st.write("Run design storm checks to quantify infrastructure service loss and emergency-access deterioration.")

    baseline_df, source = get_active_dataset()
    if baseline_df is None or baseline_df.empty:
        if source == "Custom upload":
            st.error("No custom dataset loaded. Run Custom Area Analysis first.")
        else:
            st.error("Baseline data not available.")
        return

    st.caption(f"Data source: {source}")

    storm_profiles = {
        "Minor Monsoon Event": (120, 3),
        "Moderate Design Storm": (220, 5),
        "Severe Design Storm": (320, 7),
        "Extreme Event": (420, 10),
    }

    st.markdown("### Storm Scenario Configuration")
    c1, c2, c3 = st.columns(3)
    with c1:
        profile = st.selectbox("Storm Profile", list(storm_profiles.keys()), index=1)
    with c2:
        rainfall_72h = st.slider("72-hour Rainfall (mm)", 0, 500, storm_profiles[profile][0], 10)
    with c3:
        event_duration = st.slider("Event Duration (days)", 1, 15, storm_profiles[profile][1], 1)

    decay_rate = st.slider(
        "Antecedent Decay Rate (% per day)",
        min_value=5,
        max_value=25,
        value=10,
        help="Controls persistence of prior rainfall influence on slope instability.",
    )

    accumulated_rainfall = calculate_accumulated_rainfall(rainfall_72h, event_duration, decay_rate / 100.0)
    st.info(f"Design storm cumulative load: {accumulated_rainfall:.1f} mm equivalent rainfall")

    with st.spinner("Computing stressed accessibility under design storm..."):
        hazard_data = baseline_df.copy()
        stressed_crai = []
        for _, row in hazard_data.iterrows():
            base_crai = float(row["predicted_crai"])
            hazard_prob = float(row.get("hazard_probability", max(0.0, 1.0 - base_crai)))
            stressed = calculate_dynamic_crai(
                static_crai=base_crai * 100.0,
                hazard_probability=hazard_prob,
                rainfall_mm=accumulated_rainfall,
                rainfall_sensitivity=0.003,
            )
            stressed_crai.append(stressed / 100.0)

        hazard_data["stressed_crai"] = np.clip(stressed_crai, 0.0, 1.0)
        hazard_data["stressed_category"] = hazard_data["stressed_crai"].apply(get_risk_category)

    baseline_cats = baseline_df["accessibility_category"].value_counts()
    stressed_cats = hazard_data["stressed_category"].value_counts()

    st.markdown("### Serviceability Shift Under Design Storm")
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("L1 Safe (Baseline)", baseline_cats.get("L1_Safe", 0))
    with k2:
        st.metric(
            "L1 Safe (Storm)",
            stressed_cats.get("L1_Safe", 0),
            delta=stressed_cats.get("L1_Safe", 0) - baseline_cats.get("L1_Safe", 0),
        )
    with k3:
        st.metric("L4 Critical (Baseline)", baseline_cats.get("L4_Critical", 0))
    with k4:
        st.metric(
            "L4 Critical (Storm)",
            stressed_cats.get("L4_Critical", 0),
            delta=stressed_cats.get("L4_Critical", 0) - baseline_cats.get("L4_Critical", 0),
            delta_color="inverse",
        )

    risk_columns = ["L1_Safe", "L2_Watch", "L3_Alert", "L4_Critical"]
    comparison_df = pd.DataFrame(
        {
            "Serviceability Level": ["L1 Safe", "L2 Watch", "L3 Alert", "L4 Critical"],
            "Baseline": [baseline_cats.get(cat, 0) for cat in risk_columns],
            "Storm Condition": [stressed_cats.get(cat, 0) for cat in risk_columns],
        }
    )
    comparison_df["Change"] = comparison_df["Storm Condition"] - comparison_df["Baseline"]
    st.dataframe(comparison_df, use_container_width=True, hide_index=True)

    # Visual comparison chart
    chart_df = comparison_df[["Serviceability Level", "Baseline", "Storm Condition"]].melt(
        id_vars="Serviceability Level", var_name="Condition", value_name="Count"
    )
    st.bar_chart(chart_df, x="Serviceability Level", y="Count", color="Condition", height=280)

    st.markdown("### Critical Communities for Pre-Positioned Response")
    critical = hazard_data[hazard_data["stressed_category"] == "L4_Critical"].sort_values("stressed_crai", ascending=True)
    if len(critical) == 0:
        st.success("No communities enter L4 under this storm profile.")
        return

    st.warning(f"{len(critical)} communities enter or remain in L4 during the selected design storm.")
    critical_display = critical[[c for c in ["Habitation", "Block", "predicted_crai", "stressed_crai"] if c in critical.columns]].head(25).copy()
    critical_display = critical_display.rename(
        columns={
            "predicted_crai": "Baseline CRAI",
            "stressed_crai": "Storm CRAI",
        }
    )
    st.dataframe(critical_display, use_container_width=True, hide_index=True)


# ============================================================================
# TAB 3: ROAD NETWORK DESIGN
# ============================================================================

def render_road_network_design():
    """Road network analysis from civil engineering perspective."""
    
    st.markdown("## Road Network Criticality & Infrastructure Design")
    st.write("Analyze road network importance for emergency access and plan infrastructure improvements.")

    baseline_df, source = get_active_dataset()
    roads_df = get_active_road_network(source, baseline_df)
    if roads_df is None or roads_df.empty:
        if source == "Custom upload":
            st.error("Custom road network not available. Upload a roads CSV in Custom Area Analysis.")
        else:
            st.error("Road network data not available.")
        return

    if source == "Custom upload" and st.session_state.get("custom_roads_generated"):
        st.info("Using a synthetic road network generated from habitation coordinates.")
    
    # Build graph and analyze
    try:
        graph = build_road_graph(roads_df)
        precomputed = load_edge_vulnerability_table()
        vuln_df = precomputed if precomputed is not None and not precomputed.empty else edge_vulnerability(graph)
    except Exception as e:
        st.error(f"Could not analyze network: {e}")
        return

    if "betweenness" in vuln_df.columns and "betweenness_centrality" not in vuln_df.columns:
        vuln_df["betweenness_centrality"] = vuln_df["betweenness"]
    
    # Network summary metrics
    st.markdown("### 📊 Network Topology & Resilience Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Road Segments", len(vuln_df))
    
    with col2:
        critical_segments = len(vuln_df[vuln_df["betweenness_centrality"] > vuln_df["betweenness_centrality"].quantile(0.75)])
        st.metric("Critical Segments (Top 25%)", critical_segments)
    
    with col3:
        if "is_cut_edge" in vuln_df.columns:
            cut_edges = len(vuln_df[vuln_df["is_cut_edge"] == True])
            st.metric("Bridges (Cut-Edges)", cut_edges)
        else:
            st.metric("Bridges (Cut-Edges)", "N/A")
    
    with col4:
        n_nodes = graph.number_of_nodes()
        n_edges = graph.number_of_edges()
        max_edges = n_nodes * (n_nodes - 1) / 2 if n_nodes > 1 else 1
        density = n_edges / max_edges
        st.metric("Network Density", f"{density:.4f}")
    
    st.markdown("""
    <div class="research-citation">
    🔍 <b>Network Metrics Definition:</b>
    • <b>Betweenness Centrality:</b> Proportion of shortest paths passing through segment (0-1)
    • <b>Cut-Edge (Bridge):</b> Removal causes network disconnection
    • <b>Network Density:</b> Connectivity relative to maximum possible
    </div>
    """, unsafe_allow_html=True)
    
    # Critical infrastructure table
    st.markdown("### 🏗️ Critical Road Segments Requiring Maintenance Priority")
    
    critical_roads = vuln_df.nlargest(15, "betweenness_centrality")
    
    display_cols = ["source", "target", "betweenness_centrality", "is_cut_edge"]
    display_cols = [c for c in display_cols if c in critical_roads.columns]
    
    if display_cols:
        critical_display = critical_roads[display_cols].copy()
        critical_display.columns = ["From Node", "To Node", "Centrality (0-1)", "Is Bridge?"]
        critical_display["Centrality (0-1)"] = critical_display["Centrality (0-1)"].apply(lambda x: f"{x:.3f}")
        critical_display["Maintenance Class"] = np.where(
            critical_roads["betweenness_centrality"].to_numpy() >= 0.10,
            "Class A - Immediate",
            np.where(
                critical_roads["betweenness_centrality"].to_numpy() >= 0.04,
                "Class B - Scheduled",
                "Class C - Routine",
            ),
        )
        
        st.dataframe(critical_display, use_container_width=True, hide_index=True)

        st.download_button(
            "Download Road Maintenance Priority (CSV)",
            data=critical_display.to_csv(index=False).encode("utf-8"),
            file_name=f"road_maintenance_priority_{datetime.now(timezone.utc).date()}.csv",
            mime="text/csv",
        )
    
    # Infrastructure recommendations
    st.markdown("### 💡 Infrastructure Design Recommendations")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **Maintenance Priority (High Risk):**
        - Strengthen cut-edges (bridges) to prevent isolation
        - Upgrade segments with centrality > 0.6
        - Consider redundant routes for critical segments
        """)
    
    with col2:
        st.markdown("""
        **Resilience Enhancement:**
        - Identify alternative routes to cut-edges
        - Improve road condition on high-centrality segments
        - Plan emergency access routes for L4 communities
        """)


# ============================================================================
# TAB 4: INFRASTRUCTURE PLANNING
# ============================================================================

def render_infrastructure_planning():
    """Infrastructure design and intervention planning."""
    
    st.markdown("## Infrastructure Intervention Portfolio")
    st.write("Prepare a phased civil-engineering intervention program with expected accessibility gains and indicative CAPEX.")
    
    st.markdown("### 🔧 Design Interventions")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        baseline_crai = st.slider("Baseline Accessibility (0-100)", 0, 100, 50)
    
    with col2:
        hazard_prob = st.slider("Hazard Probability (0-1)", 0.0, 1.0, 0.5, 0.1)
    
    with col3:
        rainfall = st.slider("Design Rainfall (mm)", 0, 500, 250)
    
    st.divider()
    
    # Intervention options
    st.markdown("### 🛠️ Select Design Interventions")
    
    col1, col2, col3 = st.columns(3)
    
    interventions = {}
    
    with col1:
        if st.checkbox("💧 Drainage System Upgrade", value=False):
            interventions["drainage"] = st.slider("Drainage effectiveness", 0, 30, 15, key="drainage_slider")
        else:
            interventions["drainage"] = 0
    
    with col2:
        if st.checkbox("🛣️ Road Network Upgrade", value=False):
            interventions["roads"] = st.slider("Road improvement impact", 0, 35, 20, key="roads_slider")
        else:
            interventions["roads"] = 0
    
    with col3:
        if st.checkbox("🏥 Emergency Services Proximity", value=False):
            interventions["services"] = st.slider("Service accessibility gain", 0, 20, 10, key="services_slider")
        else:
            interventions["services"] = 0
    
    st.divider()
    
    # Unit costs are indicative planning values for prefeasibility screening.
    unit_cost_lakh = {
        "drainage": 18.0,
        "roads": 30.0,
        "services": 22.0,
    }

    # Calculate impacts
    baseline_dyn = calculate_dynamic_crai(baseline_crai, hazard_prob, rainfall)
    
    improved_crai = baseline_crai + sum(interventions.values())
    improved_crai = min(100, max(0, improved_crai))
    
    hazard_reduction = min(0.3, sum(interventions.values()) / 100.0)
    improved_hazard = max(0.0, hazard_prob * (1.0 - hazard_reduction))
    
    improved_dyn = calculate_dynamic_crai(improved_crai, improved_hazard, rainfall)

    capex_lakh = (
        interventions["drainage"] * unit_cost_lakh["drainage"] / 10.0
        + interventions["roads"] * unit_cost_lakh["roads"] / 10.0
        + interventions["services"] * unit_cost_lakh["services"] / 10.0
    )
    
    # Results
    st.markdown("### 📊 Intervention Impact Assessment")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Baseline Accessibility", f"{baseline_dyn/100:.2f}", help="Before interventions")
    
    with col2:
        st.metric("Improved Accessibility", f"{improved_dyn/100:.2f}", help="After interventions")
    
    with col3:
        gain = improved_dyn - baseline_dyn
        st.metric("Absolute Gain", f"{gain/100:+.2f}")
    
    with col4:
        if baseline_dyn > 0:
            pct_gain = (gain / baseline_dyn) * 100
            st.metric("Percent Improvement", f"{pct_gain:+.1f}%")

    col5, col6 = st.columns(2)
    with col5:
        st.metric("Indicative CAPEX", f"₹ {capex_lakh:.1f} Lakh")
    with col6:
        benefit_cost = (pct_gain / max(capex_lakh, 1e-6)) if baseline_dyn > 0 else 0.0
        st.metric("Resilience Gain / CAPEX", f"{benefit_cost:.2f} % per Lakh")
    
    # Risk category shift
    baseline_cat = get_risk_category(baseline_dyn / 100.0)
    improved_cat = get_risk_category(improved_dyn / 100.0)
    
    st.markdown("""
    **Risk Category Shift:**
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write(f"Before: {RISK_LEVELS[baseline_cat]['label']}")
    
    with col2:
        st.write(f"After: {RISK_LEVELS[improved_cat]['label']}")
    
    if baseline_cat != improved_cat:
        st.success(f"✓ Infrastructure improves resilience from {baseline_cat} to {improved_cat}")

    st.markdown("### Recommended Implementation Sequence")
    sequence_rows = []
    if interventions["drainage"] > 0:
        sequence_rows.append({"Phase": "Phase 1 (0-6 months)", "Intervention": "Drainage Upgrade", "Expected Effect": f"+{interventions['drainage']} points"})
    if interventions["roads"] > 0:
        sequence_rows.append({"Phase": "Phase 2 (6-18 months)", "Intervention": "Road Upgrade", "Expected Effect": f"+{interventions['roads']} points"})
    if interventions["services"] > 0:
        sequence_rows.append({"Phase": "Phase 3 (18-30 months)", "Intervention": "Service Access Enhancement", "Expected Effect": f"+{interventions['services']} points"})

    if sequence_rows:
        sequence_df = pd.DataFrame(sequence_rows)
        st.dataframe(sequence_df, use_container_width=True, hide_index=True)
    else:
        st.info("Select interventions to generate an implementation sequence.")


# ============================================================================
# TAB 5: RESEARCH & VALIDATION
# ============================================================================

def render_research_validation():
    """Model validation and research metrics."""
    
    st.markdown("## Research Validation for Engineering Decisions")
    st.write("Use evidence quality checks to support infrastructure design confidence and publication-grade reporting.")
    
    metadata = _load_model_metadata()
    if metadata is None:
        st.error("Model metadata not available.")
        return

    _, source = get_active_dataset()
    st.caption(f"Model validation source: {source}")
    
    st.markdown("### Evidence Quality Summary")
    st.info(
        "Spatial cross-validation is used to avoid inflated performance from geographic autocorrelation. "
        "This is appropriate for engineering transferability across neighboring blocks."
    )

    # Model performance
    st.markdown("### 📊 Predictive Reliability (Spatial 5-Fold CV)")
    
    xgb_metrics = metadata.get("metrics", {}).get("xgboost", {})
    rf_metrics = metadata.get("metrics", {}).get("random_forest", {})
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**XGBoost Regressor (Production Model)**")
        st.metric("R² Score", f"{xgb_metrics.get('r2', 0):.4f}", help="Variance explained")
        st.metric("MAE", f"{xgb_metrics.get('mae', 0):.4f}", help="Mean absolute error")
        st.metric("RMSE", f"{xgb_metrics.get('rmse', 0):.4f}", help="Root mean square error")
    
    with col2:
        st.markdown("**Random Forest Regressor (Baseline)**")
        st.metric("R² Score", f"{rf_metrics.get('r2', 0):.4f}")
        st.metric("MAE", f"{rf_metrics.get('mae', 0):.4f}")
        st.metric("RMSE", f"{rf_metrics.get('rmse', 0):.4f}")
    
    st.markdown("""
    <div class="research-citation">
    <b>Validation Method:</b> Spatial k-fold cross-validation prevents spatial autocorrelation bias.
    Habitations grouped into geographic blocks; each fold holds out contiguous spatial region.
    </div>
    """, unsafe_allow_html=True)
    
    # Feature importance
    with st.expander("🔍 Model Interpretation (Secondary - for research users)"):
        st.info("""
        Feature importance determines which factors most influence accessibility predictions:
        - **Distance to Services:** Travel time to healthcare, education, markets
        - **Terrain Properties:** Elevation, slope, aspect for hazard susceptibility
        - **Geological Factors:** Landslide susceptibility zones
        - **Rainfall Impact:** Antecedent moisture triggering landslides
        """)
    
    # Diagnostics plots
    st.markdown("### 📈 Regression Diagnostics")
    
    regression_plot = MAP_ROOT / "crai_regression_plots.png"
    if regression_plot.exists():
        st.image(str(regression_plot), use_container_width=True, caption="Predicted vs Actual, Residuals, Feature Importance")
    
    shap_plot = MAP_ROOT / "crai_shap_summary.png"
    if shap_plot.exists():
        st.image(str(shap_plot), use_container_width=True, caption="SHAP Global Feature Importance")


@st.cache_data(ttl=24 * 60 * 60)
def _load_model_metadata() -> dict | None:
    """Load model metadata."""
    meta_path = MODEL_ARTIFACT_ROOT / "model_metadata.json"
    if not meta_path.exists():
        return None
    with open(meta_path) as f:
        return json.load(f)


# ============================================================================
# TAB 6: METHODOLOGY & STANDARDS
# ============================================================================

def render_methodology():
    """Research methodology and standards documentation."""
    
    st.markdown("## Research Methodology & Engineering Standards")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 📐 Accessibility Measurement
        
        **CRAI (Climate-Resilient Accessibility Index)**
        - **Scale:** 0 (no access) to 1 (full access)
        - **Components:**
          - Service distances (weighted AHP)
          - Terrain barriers (slope, elevation)
          - Climate hazards (rainfall, landslides)
          - Emergency connectivity
        
        **Standards Referenced:**
        - IS 14496:2017 - Accessibility code for buildings
        - IS 13830:1993 - Code of practice for road design
        """)
    
    with col2:
        st.markdown("""
        ### 📊 Risk Stratification
        
        **4-Level Engineering Categories:**
        - **L1 (0.50-1.00):** Safe - Normal operations
        - **L2 (0.30-0.50):** Watch - Preparation phase
        - **L3 (0.15-0.30):** Alert - Limited access
        - **L4 (0.00-0.15):** Critical - Isolation risk
        
        **Decision Support:**
        - L4: Immediate emergency response
        - L3: Contingency activation
        - L2: Enhanced monitoring
        - L1: Routine operations
        """)
    
    st.divider()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 🔬 Analytical Hierarchy Process (AHP)
        
        **Service Weights (Pairwise Comparison):**
        - Healthcare: 38%
        - Education: 32%
        - Economic/Markets: 30%
        
        **Consistency Check:**
        - CR = 0.033 (< 0.10 ✓ Valid)
        
        **Reference:** Saaty, T.L. (1980). The Analytic Hierarchy Process
        """)
    
    with col2:
        st.markdown(r"""
        ### 🌧️ Rainfall-Hazard Model
        
        **Antecedent Rainfall Accumulation:**
        - Exponential decay: $R(t) = R_0 \cdot e^{-\lambda t}$
        - Triggering threshold: > 150mm in 72h
        - Hazard-rainfall interaction captured in CRAI
        
        **Reference:** Gumbel distribution for extreme rainfall
        """)
    
    st.divider()
    
    st.markdown("""
    ### 📚 Complete References
    
    1. Saaty, T. L. (1980). The Analytic Hierarchy Process. McGraw-Hill.
    2. IS 14496:2017. Indian Standard Code for Accessibility of Buildings.
    3. IS 13830:1993. Code of Practice for Road Design.
    4. IEC 61025. Failure Mode and Effects Analysis (FMEA).
    5. Gumbel, E. J. (1958). Statistics of Extremes. Columbia University Press.
    """)


# ============================================================================
# RUN APPLICATION
# ============================================================================

if __name__ == "__main__":
    main()
