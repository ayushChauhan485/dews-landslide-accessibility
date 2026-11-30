#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PATH="$PROJECT_ROOT/.venv"
PYTHON_BIN="$VENV_PATH/bin/python"
STREAMLIT_BIN="$VENV_PATH/bin/streamlit"
STACKED_RASTER="$PROJECT_ROOT/extraction_bundle/core_inputs/rasters/stacked_multichannel.tif"
SOURCE_SUPPORT_ROOT="${DEWS_SOURCE_SUPPORT_ROOT:-$PROJECT_ROOT/support_files}"

if [[ -z "${VIRTUAL_ENV:-}" ]]; then
  if [[ -f "$VENV_PATH/bin/activate" ]]; then
    # shellcheck disable=SC1090
    source "$VENV_PATH/bin/activate"
  else
    echo "Virtual environment not found at $VENV_PATH"
    exit 1
  fi
fi

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python executable not found at $PYTHON_BIN"
  exit 1
fi

echo "Step 0: Running DEWS setup"
"$PYTHON_BIN" "$PROJECT_ROOT/setup_dews_data.py"

echo "Step 1: Running Spatial Data Pipeline"
"$PYTHON_BIN" "$PROJECT_ROOT/data_pipeline.py"

echo "Step 2: Training ML Hazard Engine & Generating SHAP"
"$PYTHON_BIN" "$PROJECT_ROOT/ml_hazard_engine.py"

echo "Step 3: Launching DEWS Dashboard"
"$STREAMLIT_BIN" run "$PROJECT_ROOT/app.py"
