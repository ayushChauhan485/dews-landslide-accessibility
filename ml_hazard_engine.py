"""Probabilistic landslide hazard engine training and evaluation."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib
from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, auc, roc_curve
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from project_paths import DEFAULT_ROC_PLOT, DEFAULT_TRAINING_MATRIX, MAP_ROOT, DERIVED_ROOT
from data_pipeline import DEFAULT_FEATURE_NAMES

try:
    import shap
except ImportError:
    shap = None


# 12-feature Midsem methodology (imported from data_pipeline)
FEATURE_COLUMNS = DEFAULT_FEATURE_NAMES

@dataclass(frozen=True)
class ModelArtifacts:
    random_forest: Pipeline
    xgboost: Pipeline
    feature_columns: list[str]


def _build_preprocessor(feature_frame: pd.DataFrame) -> ColumnTransformer:
    categorical_columns = [
        column
        for column in feature_frame.columns
        if feature_frame[column].dtype == "object" or str(feature_frame[column].dtype).startswith("category")
    ]
    numeric_columns = [column for column in feature_frame.columns if column not in categorical_columns]

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline([("imputer", SimpleImputer(strategy="median"))]),
                numeric_columns,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_columns,
            ),
        ],
        remainder="drop",
    )


def _ensure_spatial_features(matrix: pd.DataFrame) -> pd.DataFrame:
    frame = matrix.copy()
    if "geometry" in frame.columns:
        try:
            frame["x_coord"] = frame["geometry"].apply(lambda geom: geom.x if geom is not None else np.nan)
            frame["y_coord"] = frame["geometry"].apply(lambda geom: geom.y if geom is not None else np.nan)
        except AttributeError:
            if hasattr(frame["geometry"], "x"):
                frame["x_coord"] = frame["geometry"].x
                frame["y_coord"] = frame["geometry"].y
        frame = frame.drop(columns=["geometry"])
    return frame


def spatial_kfold_splits(
    features: pd.DataFrame,
    n_splits: int = 5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create spatial folds using coordinate blocks to reduce leakage."""

    if "x_coord" not in features.columns or "y_coord" not in features.columns:
        raise KeyError("Spatial CV requires x_coord and y_coord feature columns.")

    x_bins = pd.qcut(features["x_coord"], q=n_splits, labels=False, duplicates="drop")
    y_bins = pd.qcut(features["y_coord"], q=n_splits, labels=False, duplicates="drop")
    spatial_block = x_bins.astype(str) + "_" + y_bins.astype(str)

    blocks = pd.Series(spatial_block).fillna("0_0")
    unique_blocks = sorted(blocks.unique())
    fold_assignment = {block: idx % n_splits for idx, block in enumerate(unique_blocks)}
    fold_ids = blocks.map(fold_assignment).to_numpy()

    indices = np.arange(len(features))
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for fold_idx in range(n_splits):
        test_idx = indices[fold_ids == fold_idx]
        train_idx = indices[fold_ids != fold_idx]
        if len(test_idx) == 0 or len(train_idx) == 0:
            continue
        splits.append((train_idx, test_idx))

    if not splits:
        raise ValueError("Unable to create non-empty spatial CV splits.")
    return splits


def build_cnn_stub(input_channels: int = 5, window_size: int = 32) -> object:
    """Return a stub CNN architecture for raster-window experiments."""

    torch_spec = importlib.util.find_spec("torch")
    if torch_spec is None:
        return {
            "framework": "pytorch",
            "status": "not_available",
            "message": "Install torch to instantiate HazardCNN.",
            "input_channels": input_channels,
            "window_size": window_size,
        }

    try:
        torch_module = importlib.import_module("torch")
        nn_module = importlib.import_module("torch.nn")
    except Exception:
        return {
            "framework": "pytorch",
            "status": "not_available",
            "message": "Install torch to instantiate HazardCNN.",
            "input_channels": input_channels,
            "window_size": window_size,
        }

    class HazardCNN(nn_module.Module):
        def __init__(self, channels: int) -> None:
            super().__init__()
            self.features = nn_module.Sequential(
                nn_module.Conv2d(channels, 32, kernel_size=3, padding=1),
                nn_module.ReLU(),
                nn_module.MaxPool2d(2),
                nn_module.Conv2d(32, 64, kernel_size=3, padding=1),
                nn_module.ReLU(),
                nn_module.MaxPool2d(2),
                nn_module.Conv2d(64, 128, kernel_size=3, padding=1),
                nn_module.ReLU(),
                nn_module.AdaptiveAvgPool2d((1, 1)),
            )
            self.classifier = nn_module.Sequential(
                nn_module.Flatten(),
                nn_module.Linear(128, 64),
                nn_module.ReLU(),
                nn_module.Dropout(0.25),
                nn_module.Linear(64, 1),
                nn_module.Sigmoid(),
            )

        def forward(self, x: Any) -> Any:
            return self.classifier(self.features(x))

    return HazardCNN(input_channels)


def build_models(feature_frame: pd.DataFrame) -> tuple[Pipeline, Pipeline]:
    preprocessor = _build_preprocessor(feature_frame)

    random_forest = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=400,
                    random_state=42,
                    class_weight="balanced",
                    n_jobs=-1,
                ),
            ),
        ]
    )

    xgboost = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                XGBClassifier(
                    n_estimators=500,
                    max_depth=5,
                    learning_rate=0.05,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    objective="binary:logistic",
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    return random_forest, xgboost


def train_hazard_engine(matrix: pd.DataFrame, target_column: str = "target") -> ModelArtifacts:
    if target_column not in matrix.columns:
        raise KeyError(f"Expected target column '{target_column}' in training matrix.")

    missing_features = [column for column in FEATURE_COLUMNS if column not in matrix.columns]
    if missing_features:
        raise KeyError(f"Missing required feature columns: {missing_features}")

    features = matrix[list(FEATURE_COLUMNS)].copy()
    target = matrix[target_column].astype(int)

    random_forest, xgboost = build_models(features)

    random_forest.fit(features, target)
    xgboost.fit(features, target)

    return ModelArtifacts(random_forest=random_forest, xgboost=xgboost, feature_columns=list(FEATURE_COLUMNS))


def evaluate_with_kfold(
    matrix: pd.DataFrame,
    artifacts: ModelArtifacts,
    target_column: str = "target",
    n_splits: int = 5,
) -> dict[str, dict[str, float]]:
    spatial_frame = _ensure_spatial_features(matrix)
    features = matrix[artifacts.feature_columns]
    target = matrix[target_column].astype(int)

    splitter = spatial_kfold_splits(spatial_frame, n_splits=n_splits)

    results: dict[str, dict[str, float]] = {}
    for model_name, pipeline in {
        "random_forest": artifacts.random_forest,
        "xgboost": artifacts.xgboost,
    }.items():
        predicted = cross_val_predict(pipeline, features, target, cv=splitter, method="predict_proba")[:, 1]
        binary_predictions = (predicted >= 0.5).astype(int)
        false_positive_rate, true_positive_rate, _ = roc_curve(target, predicted)
        results[model_name] = {
            "auc": float(auc(false_positive_rate, true_positive_rate)),
            "accuracy": float(accuracy_score(target, binary_predictions)),
        }

    return results


def plot_roc_curves(
    matrix: pd.DataFrame,
    artifacts: ModelArtifacts,
    target_column: str = "target",
    output_path: str | Path | None = None,
) -> Path | None:
    features = matrix[artifacts.feature_columns]
    target = matrix[target_column].astype(int)

    plt.figure(figsize=(8, 6))
    for label, pipeline in (("Random Forest", artifacts.random_forest), ("XGBoost", artifacts.xgboost)):
        probabilities = pipeline.predict_proba(features)[:, 1]
        false_positive_rate, true_positive_rate, _ = roc_curve(target, probabilities)
        score = auc(false_positive_rate, true_positive_rate)
        plt.plot(false_positive_rate, true_positive_rate, label=f"{label} (AUC = {score:.3f})")

    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves for ML-Hazard Engine")
    plt.legend(loc="lower right")
    plt.tight_layout()

    if output_path is None:
        plt.show()
        return None

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    return output_path


def predict_hazard_probability(artifacts: ModelArtifacts, feature_rows: pd.DataFrame) -> pd.Series:
    probabilities = artifacts.xgboost.predict_proba(feature_rows[artifacts.feature_columns])[:, 1]
    return pd.Series(probabilities, index=feature_rows.index, name="hazard_probability")


def generate_xgboost_shap_summary(
    artifacts: ModelArtifacts,
    matrix: pd.DataFrame,
    *,
    target_column: str = "target",
    output_path: str | Path | None = None,
) -> Path:
    """Calculate SHAP feature effects for the trained XGBoost model."""

    if shap is None:
        raise ImportError("SHAP is required for explainability. Install shap from requirements.txt")

    features = matrix[artifacts.feature_columns]

    xgb_pipeline = artifacts.xgboost
    preprocessor = xgb_pipeline.named_steps["preprocessor"]
    model = xgb_pipeline.named_steps["model"]

    transformed = np.asarray(preprocessor.transform(features))
    display_names = list(FEATURE_COLUMNS)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(transformed)

    out_path = Path(output_path) if output_path else (MAP_ROOT / "xgboost_shap_summary.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, transformed, feature_names=display_names, show=False)
    plt.title("XGBoost SHAP Summary")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    return out_path


def export_web_baseline(artifacts: ModelArtifacts, sample_matrix: pd.DataFrame, output_path: str | Path | None = None) -> Path:
    """Export lightweight pre-computed baseline hazard predictions for web dashboard.
    
    This function generates a GeoParquet file containing only essential columns needed by
    the Streamlit app: geometry/coordinates, habitation name, block, and hazard probability.
    This decouples heavy ML training from the web app, enabling Streamlit Cloud deployment.
    """
    
    if output_path is None:
        output_path = DERIVED_ROOT / "web_baseline_risk.geoparquet"
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    matrix = sample_matrix.copy()
    
    # Get feature columns for prediction
    features = matrix[artifacts.feature_columns]
    
    # Predict baseline hazard probabilities using XGBoost
    hazard_probabilities = artifacts.xgboost.predict_proba(features)[:, 1]
    
    # Build lightweight export dataframe with essential columns
    export_data = {
        "hazard_probability": hazard_probabilities,
    }
    
    # Include habitation name if available
    if "Habitation" in sample_matrix.columns:
        export_data["Habitation"] = sample_matrix["Habitation"].values
    elif "habitation" in sample_matrix.columns:
        export_data["Habitation"] = sample_matrix["habitation"].values
    
    # Include block/region if available
    if "Block" in sample_matrix.columns:
        export_data["Block"] = sample_matrix["Block"].values
    elif "block" in sample_matrix.columns:
        export_data["Block"] = sample_matrix["block"].values
    
    # Include coordinates
    if "x_coord" in matrix.columns and "y_coord" in matrix.columns:
        export_data["x_coord"] = matrix["x_coord"].values
        export_data["y_coord"] = matrix["y_coord"].values
    
    # Include geometry if available (from original matrix)
    if "geometry" in sample_matrix.columns:
        export_data["geometry"] = sample_matrix["geometry"].values
        web_baseline = pd.DataFrame(export_data)
        # Convert to GeoDataFrame and save as GeoParquet
        try:
            import geopandas as gpd
            web_baseline = gpd.GeoDataFrame(web_baseline, geometry="geometry", crs="EPSG:32646")
        except ImportError:
            print("Warning: geopandas not available; saving as regular Parquet")
    else:
        web_baseline = pd.DataFrame(export_data)
    
    # Save as Parquet (GeoParquet if geometry available)
    web_baseline.to_parquet(output_path, index=False)
    print(f"Exported web baseline risk predictions to {output_path}")
    print(f"  - Records: {len(web_baseline)}")
    print(f"  - Columns: {list(web_baseline.columns)}")
    
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train ML models and export lightweight baseline predictions for Streamlit Cloud."
    )
    parser.add_argument(
        "--input-matrix",
        type=Path,
        default=DEFAULT_TRAINING_MATRIX,
        help="Path to training matrix (CSV or Parquet). Default: DEFAULT_TRAINING_MATRIX from project_paths.",
    )
    parser.add_argument(
        "--output-baseline",
        type=Path,
        default=DERIVED_ROOT / "web_baseline_risk.geoparquet",
        help="Path to save web baseline predictions (GeoParquet). Default: DERIVED_ROOT / web_baseline_risk.geoparquet",
    )
    parser.add_argument(
        "--roc-plot",
        type=Path,
        default=DEFAULT_ROC_PLOT,
        help="Path to save ROC curves plot. Default: DEFAULT_ROC_PLOT from project_paths.",
    )
    args = parser.parse_args()
    
    # Validate input matrix exists
    if not args.input_matrix.exists():
        raise FileNotFoundError(
            f"Training matrix not found at {args.input_matrix}\n"
            f"Provide a valid path via --input-matrix or ensure DEFAULT_TRAINING_MATRIX is configured in project_paths.py"
        )
    
    # Load training matrix
    print(f"Loading training matrix from {args.input_matrix}...")
    if args.input_matrix.suffix.lower() in {".parquet", ".geoparquet"}:
        try:
            sample_matrix = gpd.read_parquet(args.input_matrix)
        except Exception:
            sample_matrix = pd.read_parquet(args.input_matrix)
    else:
        sample_matrix = pd.read_csv(args.input_matrix)
    print(f"Loaded {len(sample_matrix)} training samples")
    
    # Train models
    print("\nTraining models...")
    artifacts = train_hazard_engine(sample_matrix)
    _cnn_stub = build_cnn_stub(input_channels=5, window_size=32)
    
    # Evaluate with spatial k-fold
    print("Evaluating with spatial k-fold CV...")
    metrics = evaluate_with_kfold(sample_matrix, artifacts)
    print(f"Results: {metrics}")
    
    # Plot ROC curves
    print(f"Generating ROC curves...")
    plot_roc_curves(sample_matrix, artifacts, output_path=args.roc_plot)
    print(f"✓ ROC curves saved to {args.roc_plot}")
    
    # Generate SHAP explanability (optional)
    try:
        shap_path = generate_xgboost_shap_summary(artifacts, sample_matrix)
        print(f"✓ Saved SHAP summary to {shap_path}")
    except Exception as exc:
        print(f"⚠️  Skipping SHAP summary: {exc}")
    
    # Export lightweight baseline predictions for web dashboard
    print(f"\nExporting web baseline predictions to {args.output_baseline}...")
    try:
        web_baseline_path = export_web_baseline(artifacts, sample_matrix, output_path=args.output_baseline)
        print(f"✓ Web baseline exported successfully: {web_baseline_path}")
    except Exception as exc:
        print(f"❌ Failed to export web baseline: {exc}")
        raise