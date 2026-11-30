"""Regression pipeline for surrogate modeling of climate-resilient accessibility.

This script trains and evaluates ensemble regressors to predict `Climate_Final`
from geospatial and infrastructure predictors, with residual diagnostics,
SHAP explainability, and CLI-driven experiment control.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from project_paths import CORE_TABULAR_ROOT, MAP_ROOT, MODEL_ARTIFACT_ROOT, REPORT_ROOT, source_support_path

try:
    from xgboost import XGBRegressor
except ImportError as exc:
    raise ImportError(
        "xgboost is required for this pipeline. Install dependencies from requirements.txt"
    ) from exc

try:
    import shap
except ImportError:
    shap = None


RANDOM_STATE = 42
TARGET_COLUMN = "Climate_Final"
FEATURE_COLUMNS = [
    "H_final",
    "T_final",
    "I_norm",
    "Population",
    "Distance Score",
    "Time Score",
    "Rainfall_Intensity",
]


@dataclass(frozen=True)
class TrainingArtifacts:
    model_name: str
    best_estimator: Pipeline
    best_params: dict[str, Any]
    metrics: dict[str, float]


def default_dataset_path() -> Path:
    bundle_candidate = CORE_TABULAR_ROOT / "Climate_Score.csv"
    if bundle_candidate.exists():
        return bundle_candidate
    return source_support_path("Climate_Score.csv")


def load_and_validate_data(csv_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    required = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    return df[required].copy()


def build_preprocessor(feature_columns: list[str]) -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    return ColumnTransformer(
        transformers=[("numeric", numeric_pipeline, feature_columns)],
        remainder="drop",
    )


def build_model_spaces(preprocessor: ColumnTransformer) -> dict[str, tuple[Pipeline, dict[str, list[Any]]]]:
    rf_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestRegressor(
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_space = {
        "model__n_estimators": [300, 500, 800],
        "model__max_depth": [None, 8, 12, 20],
        "model__min_samples_split": [2, 4, 8],
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": ["sqrt", "log2", 0.8],
    }

    xgb_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                XGBRegressor(
                    objective="reg:squarederror",
                    random_state=RANDOM_STATE,
                    n_estimators=500,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    xgb_space = {
        "model__n_estimators": [300, 500, 800],
        "model__max_depth": [3, 5, 7],
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__subsample": [0.7, 0.85, 1.0],
        "model__colsample_bytree": [0.7, 0.85, 1.0],
        "model__reg_lambda": [1.0, 2.0, 5.0],
    }

    return {
        "RandomForestRegressor": (rf_pipeline, rf_space),
        "XGBRegressor": (xgb_pipeline, xgb_space),
    }


def regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {"rmse": float(rmse), "mae": float(mae), "r2": float(r2)}


def tune_and_select_best_model(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    cv_folds: int = 5,
    n_iter: int = 20,
) -> tuple[TrainingArtifacts, list[TrainingArtifacts]]:
    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    preprocessor = build_preprocessor(FEATURE_COLUMNS)
    model_spaces = build_model_spaces(preprocessor)

    evaluated: list[TrainingArtifacts] = []

    for model_name, (pipeline, search_space) in model_spaces.items():
        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=search_space,
            n_iter=n_iter,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1,
            cv=cv,
            random_state=RANDOM_STATE,
            refit=True,
            verbose=0,
        )
        search.fit(x_train, y_train)

        y_pred = search.best_estimator_.predict(x_test)
        test_metrics = regression_metrics(y_test, y_pred)
        test_metrics["cv_best_rmse"] = float(-search.best_score_)

        evaluated.append(
            TrainingArtifacts(
                model_name=model_name,
                best_estimator=search.best_estimator_,
                best_params=dict(search.best_params_),
                metrics=test_metrics,
            )
        )

    best = sorted(evaluated, key=lambda item: item.metrics["rmse"])[0]
    return best, evaluated


def extract_feature_importance(trained_pipeline: Pipeline, feature_names: list[str]) -> pd.DataFrame:
    model = trained_pipeline.named_steps["model"]
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        raise AttributeError("Selected model does not expose feature_importances_.")

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": importances,
        }
    ).sort_values("importance", ascending=False)
    return importance_df.reset_index(drop=True)


def plot_feature_importance(importance_df: pd.DataFrame, output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 6))
    plt.barh(importance_df["feature"], importance_df["importance"], color="#3b82f6")
    plt.gca().invert_yaxis()
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.title("Feature Importance Matrix - Climate Accessibility Regression")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    return output_path


def plot_residual_diagnostics(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    output_dir: str | Path = MAP_ROOT,
) -> dict[str, Path]:
    """Generate residual diagnostic plots: predicted vs observed and error distribution."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    residuals = y_true - y_pred
    output_paths = {}

    # Predicted vs Observed
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(y_true, y_pred, alpha=0.6, s=30, color="#3b82f6")
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], "r--", lw=2, label="Perfect Prediction")
    ax.set_xlabel("Observed (Climate_Final)")
    ax.set_ylabel("Predicted (Climate_Final)")
    ax.set_title("Predicted vs Observed - Climate Accessibility")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    pred_vs_obs_path = output_dir / "predicted_vs_observed.png"
    fig.savefig(pred_vs_obs_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    output_paths["predicted_vs_observed"] = pred_vs_obs_path

    # Residuals vs Predicted
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(y_pred, residuals, alpha=0.6, s=30, color="#10b981")
    ax.axhline(y=0, color="r", linestyle="--", lw=2)
    ax.set_xlabel("Predicted (Climate_Final)")
    ax.set_ylabel("Residuals")
    ax.set_title("Residuals vs Predicted - Climate Accessibility")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    residuals_vs_pred_path = output_dir / "residuals_vs_predicted.png"
    fig.savefig(residuals_vs_pred_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    output_paths["residuals_vs_predicted"] = residuals_vs_pred_path

    # Error Distribution
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(residuals, bins=30, color="#8b5cf6", alpha=0.7, edgecolor="black")
    ax.set_xlabel("Residual Error")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Prediction Errors - Climate Accessibility")
    ax.axvline(x=0, color="r", linestyle="--", lw=2, label="Zero Error")
    ax.legend()
    plt.tight_layout()
    error_dist_path = output_dir / "error_distribution.png"
    fig.savefig(error_dist_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    output_paths["error_distribution"] = error_dist_path

    return output_paths


def generate_shap_explainability(
    trained_pipeline: Pipeline,
    x_test: pd.DataFrame,
    feature_names: list[str],
    output_dir: str | Path = MAP_ROOT,
) -> dict[str, Path]:
    """Generate SHAP-based feature explainability plots (global and local effects)."""
    if shap is None:
        print("SHAP not installed. Skipping SHAP explainability.")
        return {}

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_paths = {}

    # Preprocess test data using the pipeline's preprocessor
    preprocessor = trained_pipeline.named_steps["preprocessor"]
    x_test_transformed = preprocessor.transform(x_test)
    x_test_transformed_df = pd.DataFrame(
        x_test_transformed,
        columns=feature_names,
    )

    # Extract the base model
    model = trained_pipeline.named_steps["model"]

    # Create SHAP explainer and compute SHAP values
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(x_test_transformed_df)

    # Global summary plot (bar chart of feature importance)
    fig, ax = plt.subplots(figsize=(10, 6))
    shap.summary_plot(
        shap_values,
        x_test_transformed_df,
        plot_type="bar",
        show=False,
    )
    plt.title("SHAP Feature Importance (Global Impact)")
    plt.tight_layout()
    shap_global_path = output_dir / "shap_global_importance.png"
    plt.savefig(shap_global_path, dpi=300, bbox_inches="tight")
    plt.close()
    output_paths["shap_global_importance"] = shap_global_path

    # Beeswarm plot (feature values vs SHAP contribution)
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.summary_plot(
        shap_values,
        x_test_transformed_df,
        plot_type="violin",
        show=False,
    )
    plt.title("SHAP Feature Effects (Feature Value vs Impact)")
    plt.tight_layout()
    shap_effects_path = output_dir / "shap_feature_effects.png"
    plt.savefig(shap_effects_path, dpi=300, bbox_inches="tight")
    plt.close()
    output_paths["shap_feature_effects"] = shap_effects_path

    # Local explanation for first test sample (force plot)
    if len(x_test_transformed_df) > 0:
        force_plot = shap.force_plot(
            explainer.expected_value,
            shap_values[0],
            x_test_transformed_df.iloc[0],
            matplotlib=True,
        )
        plt.tight_layout()
        shap_force_path = output_dir / "shap_force_plot_sample0.png"
        plt.savefig(shap_force_path, dpi=300, bbox_inches="tight")
        plt.close()
        output_paths["shap_force_plot_sample0"] = shap_force_path

    return output_paths


def save_training_outputs(
    best_artifact: TrainingArtifacts,
    all_artifacts: list[TrainingArtifacts],
    importance_df: pd.DataFrame,
    y_test: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    x_test: pd.DataFrame,
) -> None:
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    MODEL_ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
    MAP_ROOT.mkdir(parents=True, exist_ok=True)

    metrics_frame = pd.DataFrame(
        [
            {
                "model": artifact.model_name,
                **artifact.metrics,
            }
            for artifact in all_artifacts
        ]
    ).sort_values("rmse", ascending=True)
    metrics_frame.to_csv(REPORT_ROOT / "regression_model_metrics.csv", index=False)

    with (REPORT_ROOT / "best_model_params.json").open("w", encoding="utf-8") as f:
        json.dump(best_artifact.best_params, f, indent=2)

    importance_df.to_csv(REPORT_ROOT / "feature_importance_matrix.csv", index=False)
    plot_feature_importance(importance_df, MAP_ROOT / "feature_importance_matrix.png")

    # Residual diagnostics
    residual_paths = plot_residual_diagnostics(y_test, y_pred, MAP_ROOT)

    # SHAP explainability
    shap_paths = generate_shap_explainability(
        best_artifact.best_estimator,
        x_test,
        FEATURE_COLUMNS,
        MAP_ROOT,
    )

    # Keep a lightweight text report for quick review.
    with (REPORT_ROOT / "regression_summary.txt").open("w", encoding="utf-8") as f:
        f.write(f"Best Model: {best_artifact.model_name}\n")
        for key, value in best_artifact.metrics.items():
            f.write(f"{key}: {value:.6f}\n")
        f.write(f"\nDiagnostic Plots Generated:\n")
        for name, path in residual_paths.items():
            f.write(f"  - {name}: {path}\n")
        if shap_paths:
            f.write(f"\nSHAP Explainability Plots Generated:\n")
            for name, path in shap_paths.items():
                f.write(f"  - {name}: {path}\n")


def run_pipeline(
    csv_path: str | Path | None = None,
    cv_folds: int = 5,
    n_iter: int = 20,
) -> None:
    data_path = Path(csv_path) if csv_path else default_dataset_path()
    if not data_path.exists():
        raise FileNotFoundError(
            f"Could not find dataset at {data_path}. Place Climate_Score.csv in core_inputs/tabular/."
        )

    df = load_and_validate_data(data_path)
    x = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.30,
        random_state=RANDOM_STATE,
    )

    best, evaluated = tune_and_select_best_model(
        x_train,
        y_train,
        x_test,
        y_test,
        cv_folds=cv_folds,
        n_iter=n_iter,
    )
    y_pred = best.best_estimator.predict(x_test)
    importance_df = extract_feature_importance(best.best_estimator, FEATURE_COLUMNS)
    save_training_outputs(best, evaluated, importance_df, y_test, y_pred, x_test)

    print("\n" + "="*60)
    print("Model training complete")
    print(f"Best model: {best.model_name}")
    print(f"Test RMSE: {best.metrics['rmse']:.6f}")
    print(f"Test MAE: {best.metrics['mae']:.6f}")
    print(f"Test R²: {best.metrics['r2']:.6f}")
    print(f"\nOutputs saved to:")
    print(f"  Reports: {REPORT_ROOT}")
    print(f"  Maps & Plots: {MAP_ROOT}")
    print("="*60)


def main() -> None:
    """CLI entry point for the regression pipeline."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate ensemble regressors for climate-resilient accessibility."
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to input CSV file (defaults to core_inputs/tabular/Climate_Score.csv or support folder).",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="Number of k-fold cross-validation splits (default: 5).",
    )
    parser.add_argument(
        "--n-iter",
        type=int,
        default=20,
        help="Number of hyperparameter iterations in RandomizedSearchCV (default: 20).",
    )

    args = parser.parse_args()
    run_pipeline(
        csv_path=args.input,
        cv_folds=args.cv_folds,
        n_iter=args.n_iter,
    )


if __name__ == "__main__":
    main()