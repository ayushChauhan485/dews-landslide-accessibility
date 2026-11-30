"""CRAI Regression Engine: predict Climate-Resilient Accessibility Index.

Replaces the binary landslide classifier with a regression pipeline that:
- Trains on 1,169 habitation points (not landslide occurrence)
- Predicts CRAI (continuous, 0-1) from terrain/distance/hazard features
- Uses RandomForest + XGBoost regressors with spatial k-fold CV
- Provides SHAP explainability for feature importance
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import randint, uniform
from xgboost import XGBRegressor

from project_paths import (
    DEFAULT_CRAI_MATRIX,
    DEFAULT_REGRESSION_PLOTS,
    DERIVED_ROOT,
    MAP_ROOT,
    MODEL_ARTIFACT_ROOT,
    REPORT_ROOT,
)
from crai_feature_extraction import FEATURE_COLUMNS, TARGET_COLUMN

try:
    import shap
except ImportError:
    shap = None


@dataclass(frozen=True)
class CRAIModelArtifacts:
    random_forest: Pipeline
    xgboost: Pipeline
    feature_columns: list[str]
    metrics: dict[str, dict[str, float]]


def _build_preprocessor(feature_frame: pd.DataFrame) -> ColumnTransformer:
    numeric_columns = [
        c for c in feature_frame.columns
        if feature_frame[c].dtype in ("float64", "float32", "int64", "int32")
    ]
    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                numeric_columns,
            ),
        ],
        remainder="drop",
    )


def spatial_kfold_splits(
    coords: pd.DataFrame,
    n_splits: int = 5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Spatial block CV using lat/lon coordinate bins."""
    lat_col = "latitude" if "latitude" in coords.columns else "y_coord"
    lon_col = "longitude" if "longitude" in coords.columns else "x_coord"

    if lat_col not in coords.columns or lon_col not in coords.columns:
        raise KeyError(f"Need {lat_col} and {lon_col} for spatial CV.")

    x_bins = pd.qcut(coords[lon_col], q=n_splits, labels=False, duplicates="drop")
    y_bins = pd.qcut(coords[lat_col], q=n_splits, labels=False, duplicates="drop")
    spatial_block = x_bins.astype(str) + "_" + y_bins.astype(str)

    blocks = pd.Series(spatial_block).fillna("0_0")
    unique_blocks = sorted(blocks.unique())
    fold_map = {block: idx % n_splits for idx, block in enumerate(unique_blocks)}
    fold_ids = blocks.map(fold_map).to_numpy()

    indices = np.arange(len(coords))
    splits = []
    for fold_idx in range(n_splits):
        test_idx = indices[fold_ids == fold_idx]
        train_idx = indices[fold_ids != fold_idx]
        if len(test_idx) > 0 and len(train_idx) > 0:
            splits.append((train_idx, test_idx))

    if not splits:
        raise ValueError("Unable to create non-empty spatial CV splits.")
    return splits


def build_models(feature_frame: pd.DataFrame) -> tuple[Pipeline, Pipeline]:
    preprocessor = _build_preprocessor(feature_frame)

    rf_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=500,
            max_depth=None,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
        )),
    ])

    xgb_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", XGBRegressor(
            n_estimators=600,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
        )),
    ])

    return rf_pipeline, xgb_pipeline


def tune_xgboost(
    features: pd.DataFrame,
    target: pd.Series,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    n_iter: int = 50,
) -> Pipeline:
    """Hyperparameter tuning for XGBoost via RandomizedSearchCV."""
    preprocessor = _build_preprocessor(features)

    param_dist = {
        "model__n_estimators": randint(200, 1000),
        "model__max_depth": randint(3, 10),
        "model__learning_rate": uniform(0.01, 0.15),
        "model__subsample": uniform(0.7, 0.3),
        "model__colsample_bytree": uniform(0.6, 0.4),
        "model__reg_alpha": uniform(0, 1.0),
        "model__reg_lambda": uniform(0.5, 2.0),
        "model__min_child_weight": randint(1, 10),
    }

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", XGBRegressor(
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
        )),
    ])

    search = RandomizedSearchCV(
        pipeline,
        param_distributions=param_dist,
        n_iter=n_iter,
        cv=cv_splits,
        scoring="neg_mean_absolute_error",
        random_state=42,
        n_jobs=-1,
        verbose=1,
    )
    search.fit(features, target)
    print(f"  Best MAE: {-search.best_score_:.4f}")
    print(f"  Best params: {search.best_params_}")
    return search.best_estimator_


def train_crai_engine(
    matrix: pd.DataFrame,
    tune: bool = False,
) -> CRAIModelArtifacts:
    """Train RF + XGBoost regressors for CRAI prediction."""

    available_features = [c for c in FEATURE_COLUMNS if c in matrix.columns]
    if len(available_features) < 5:
        raise ValueError(
            f"Only {len(available_features)} features found. "
            f"Need at least 5. Available: {available_features}"
        )

    if TARGET_COLUMN not in matrix.columns:
        raise KeyError(f"Target column '{TARGET_COLUMN}' not found in matrix.")

    features = matrix[available_features].copy()
    target = matrix[TARGET_COLUMN].copy()

    valid_mask = target.notna() & (target >= 0) & (target <= 1)
    features = features[valid_mask].reset_index(drop=True)
    target = target[valid_mask].reset_index(drop=True)
    matrix_valid = matrix[valid_mask].reset_index(drop=True)

    print(f"  Training samples: {len(features)}")
    print(f"  Features used: {available_features}")
    print(f"  Target range: [{target.min():.4f}, {target.max():.4f}]")

    cv_splits = spatial_kfold_splits(matrix_valid, n_splits=5)
    print(f"  Spatial CV folds: {len(cv_splits)}")

    rf_pipeline, xgb_pipeline = build_models(features)

    print("  Training Random Forest...")
    rf_pipeline.fit(features, target)

    if tune:
        print("  Tuning XGBoost hyperparameters...")
        xgb_pipeline = tune_xgboost(features, target, cv_splits, n_iter=50)
    else:
        print("  Training XGBoost (default params)...")
        xgb_pipeline.fit(features, target)

    # Evaluate via spatial CV
    print("  Evaluating with spatial k-fold CV...")
    metrics = {}
    for name, pipeline in [("random_forest", rf_pipeline), ("xgboost", xgb_pipeline)]:
        preds = cross_val_predict(pipeline, features, target, cv=cv_splits)
        preds = np.clip(preds, 0, 1)
        metrics[name] = {
            "r2": float(r2_score(target, preds)),
            "mae": float(mean_absolute_error(target, preds)),
            "rmse": float(np.sqrt(mean_squared_error(target, preds))),
        }
        print(f"    {name}: R²={metrics[name]['r2']:.4f}, MAE={metrics[name]['mae']:.4f}, RMSE={metrics[name]['rmse']:.4f}")

    return CRAIModelArtifacts(
        random_forest=rf_pipeline,
        xgboost=xgb_pipeline,
        feature_columns=available_features,
        metrics=metrics,
    )


def predict_crai(artifacts: CRAIModelArtifacts, features: pd.DataFrame) -> pd.Series:
    """Predict CRAI for new habitation feature rows."""
    available = [c for c in artifacts.feature_columns if c in features.columns]
    preds = artifacts.xgboost.predict(features[available])
    return pd.Series(np.clip(preds, 0, 1), index=features.index, name="predicted_crai")


def plot_regression_diagnostics(
    matrix: pd.DataFrame,
    artifacts: CRAIModelArtifacts,
    output_path: Path | None = None,
) -> Path:
    """Generate diagnostic plots: predicted vs actual, residuals, feature importance."""
    features = matrix[artifacts.feature_columns]
    target = matrix[TARGET_COLUMN]

    rf_preds = np.clip(artifacts.random_forest.predict(features), 0, 1)
    xgb_preds = np.clip(artifacts.xgboost.predict(features), 0, 1)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # Predicted vs Actual
    for ax, preds, name in [
        (axes[0, 0], rf_preds, "Random Forest"),
        (axes[0, 1], xgb_preds, "XGBoost"),
    ]:
        ax.scatter(target, preds, alpha=0.4, s=10, c="steelblue")
        ax.plot([0, 1], [0, 1], "r--", lw=1.5)
        ax.set_xlabel("Actual CRAI")
        ax.set_ylabel("Predicted CRAI")
        ax.set_title(f"{name}: Predicted vs Actual")
        r2 = r2_score(target, preds)
        ax.text(0.05, 0.90, f"R²={r2:.3f}", transform=ax.transAxes, fontsize=11)

    # Residual distribution (XGBoost)
    residuals = target - xgb_preds
    axes[0, 2].hist(residuals, bins=40, color="steelblue", edgecolor="white", alpha=0.7)
    axes[0, 2].axvline(0, color="red", linestyle="--")
    axes[0, 2].set_xlabel("Residual (Actual - Predicted)")
    axes[0, 2].set_ylabel("Count")
    axes[0, 2].set_title("XGBoost Residual Distribution")

    # Feature importance (XGBoost)
    xgb_model = artifacts.xgboost.named_steps["model"]
    importances = xgb_model.feature_importances_
    feat_names = artifacts.feature_columns
    sorted_idx = np.argsort(importances)[-15:]
    axes[1, 0].barh(
        [feat_names[i] for i in sorted_idx],
        importances[sorted_idx],
        color="steelblue",
    )
    axes[1, 0].set_xlabel("Importance")
    axes[1, 0].set_title("XGBoost Feature Importance (Top 15)")

    # Residuals vs predicted
    axes[1, 1].scatter(xgb_preds, residuals, alpha=0.4, s=10, c="steelblue")
    axes[1, 1].axhline(0, color="red", linestyle="--")
    axes[1, 1].set_xlabel("Predicted CRAI")
    axes[1, 1].set_ylabel("Residual")
    axes[1, 1].set_title("Residuals vs Predicted")

    # CRAI distribution comparison
    axes[1, 2].hist(target, bins=30, alpha=0.5, label="Actual", color="steelblue")
    axes[1, 2].hist(xgb_preds, bins=30, alpha=0.5, label="Predicted", color="coral")
    axes[1, 2].set_xlabel("CRAI")
    axes[1, 2].set_ylabel("Count")
    axes[1, 2].set_title("CRAI Distribution: Actual vs Predicted")
    axes[1, 2].legend()

    plt.tight_layout()

    if output_path is None:
        output_path = DEFAULT_REGRESSION_PLOTS
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    return output_path


def generate_shap_analysis(
    artifacts: CRAIModelArtifacts,
    matrix: pd.DataFrame,
    output_path: Path | None = None,
) -> Path:
    """SHAP feature importance analysis for the XGBoost regressor."""
    if shap is None:
        raise ImportError("Install shap for explainability analysis.")

    features = matrix[artifacts.feature_columns]
    preprocessor = artifacts.xgboost.named_steps["preprocessor"]
    model = artifacts.xgboost.named_steps["model"]

    transformed = np.asarray(preprocessor.transform(features))

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(transformed)

    out_path = Path(output_path) if output_path else (MAP_ROOT / "crai_shap_summary.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_values, transformed,
        feature_names=artifacts.feature_columns,
        show=False,
    )
    plt.title("CRAI Prediction — SHAP Feature Importance")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    return out_path


def export_web_baseline(
    artifacts: CRAIModelArtifacts,
    matrix: pd.DataFrame,
    output_path: Path | None = None,
) -> Path:
    """Export predictions for Streamlit dashboard consumption."""
    if output_path is None:
        output_path = DERIVED_ROOT / "web_baseline_crai.parquet"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    features = matrix[artifacts.feature_columns]
    predicted_crai = np.clip(artifacts.xgboost.predict(features), 0, 1)

    export_df = pd.DataFrame({
        "predicted_crai": predicted_crai,
        "actual_crai": matrix[TARGET_COLUMN].values,
    })

    for col in ["fid", "Habitation", "Block", "latitude", "longitude", "population",
                "dist_to_road_m", "lsz_class", "phase1_score_5km"]:
        if col in matrix.columns:
            export_df[col] = matrix[col].values

    # Risk classification
    export_df["risk_level"] = pd.cut(
        predicted_crai,
        bins=[0, 0.15, 0.30, 0.50, 1.0],
        labels=["Red Alert", "Alert", "Watch", "Safe"],
    )

    export_df.to_parquet(output_path, index=False)
    print(f"[OK] Web baseline exported: {output_path}")
    print(f"  Records: {len(export_df)}")
    print(f"  Risk distribution:")
    print(export_df["risk_level"].value_counts().to_string())
    return output_path


def save_model_artifacts(
    artifacts: CRAIModelArtifacts,
    training_medians: dict[str, float],
    output_dir: Path | None = None,
) -> Path:
    """Persist trained model pipelines and metadata for reuse."""
    if output_dir is None:
        output_dir = MODEL_ARTIFACT_ROOT
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(artifacts.xgboost, output_dir / "xgboost_pipeline.joblib")
    joblib.dump(artifacts.random_forest, output_dir / "random_forest_pipeline.joblib")

    metadata = {
        "feature_columns": artifacts.feature_columns,
        "metrics": artifacts.metrics,
        "training_medians": training_medians,
        "created_at": datetime.utcnow().isoformat() + "Z",
        "model_version": "1.0",
    }
    with open(output_dir / "model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    return output_dir


def load_model_artifacts(input_dir: Path | None = None) -> CRAIModelArtifacts:
    """Load previously saved model artifacts."""
    if input_dir is None:
        input_dir = MODEL_ARTIFACT_ROOT
    input_dir = Path(input_dir)

    xgb_path = input_dir / "xgboost_pipeline.joblib"
    rf_path = input_dir / "random_forest_pipeline.joblib"
    meta_path = input_dir / "model_metadata.json"

    if not xgb_path.exists():
        raise FileNotFoundError(
            f"Model artifacts not found at {input_dir}.\n"
            f"Run 'python ml_crai_engine.py' to train and save the model."
        )

    with open(meta_path) as f:
        metadata = json.load(f)

    return CRAIModelArtifacts(
        random_forest=joblib.load(rf_path),
        xgboost=joblib.load(xgb_path),
        feature_columns=metadata["feature_columns"],
        metrics=metadata["metrics"],
    )


def get_training_medians(input_dir: Path | None = None) -> dict[str, float]:
    """Load training median values for feature fallbacks."""
    if input_dir is None:
        input_dir = MODEL_ARTIFACT_ROOT
    meta_path = Path(input_dir) / "model_metadata.json"

    if not meta_path.exists():
        raise FileNotFoundError(
            f"Model metadata not found at {meta_path}.\n"
            f"Run 'python ml_crai_engine.py' to train and save the model."
        )

    with open(meta_path) as f:
        metadata = json.load(f)
    return metadata["training_medians"]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train CRAI regression models on habitation features."
    )
    parser.add_argument(
        "--input-matrix", type=Path, default=DEFAULT_CRAI_MATRIX,
        help="Training matrix with features + crai_target column.",
    )
    parser.add_argument(
        "--output-baseline", type=Path, default=None,
        help="Path for web baseline predictions (Parquet).",
    )
    parser.add_argument(
        "--plots", type=Path, default=DEFAULT_REGRESSION_PLOTS,
        help="Path to save diagnostic plots.",
    )
    parser.add_argument(
        "--tune", action="store_true",
        help="Run RandomizedSearchCV for hyperparameter tuning.",
    )
    args = parser.parse_args()

    if not args.input_matrix.exists():
        raise FileNotFoundError(
            f"Training matrix not found at {args.input_matrix}\n"
            f"Run crai_feature_extraction.py first to build it."
        )

    print(f"Loading training matrix from {args.input_matrix}...")
    matrix = pd.read_parquet(args.input_matrix)
    print(f"  Shape: {matrix.shape}")

    print("\nTraining CRAI regression models...")
    artifacts = train_crai_engine(matrix, tune=args.tune)

    # Compute training medians for use as feature fallbacks in custom analysis
    training_medians = {}
    for col in FEATURE_COLUMNS:
        if col in matrix.columns:
            training_medians[col] = float(matrix[col].median())

    print(f"\nSaving model artifacts...")
    artifact_dir = save_model_artifacts(artifacts, training_medians)
    print(f"[OK] Model artifacts saved to {artifact_dir}")

    print(f"\nGenerating diagnostic plots...")
    plot_path = plot_regression_diagnostics(matrix, artifacts, args.plots)
    print(f"[OK] Diagnostic plots saved to {plot_path}")

    try:
        shap_path = generate_shap_analysis(artifacts, matrix)
        print(f"[OK] SHAP analysis saved to {shap_path}")
    except Exception as e:
        print(f"[WARN] SHAP analysis skipped: {e}")

    print(f"\nExporting web baseline predictions...")
    baseline_path = export_web_baseline(artifacts, matrix, args.output_baseline)

    print("\n" + "=" * 60)
    print("CRAI Regression Pipeline Complete")
    print("=" * 60)
    print(f"  Model performance (spatial CV):")
    for name, m in artifacts.metrics.items():
        print(f"    {name}: R²={m['r2']:.4f}, MAE={m['mae']:.4f}, RMSE={m['rmse']:.4f}")
    print(f"  Plots: {plot_path}")
    print(f"  Baseline: {baseline_path}")
