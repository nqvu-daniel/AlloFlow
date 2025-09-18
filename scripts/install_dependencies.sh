#!/usr/bin/env bash

# Automated dependency bootstrap for AlloFlow-Lite + vendored DeepAllo
#
# Usage:
#   ./scripts/install_dependencies.sh             # default Python (python3) and .venv folder
#   PYTHON_BIN=python3.11 ./scripts/install_dependencies.sh
#   VENV_DIR=/path/to/env ./scripts/install_dependencies.sh
#
# The script:
#   - Creates/updates a Python virtual environment
#   - Installs requirements-lite-gpu.txt (which pulls in vendor/deepallo-main/requirements.txt)
#   - Reminds you to install ProDy 2.4.1 from conda-forge (pip wheels require numpy<1.24)
#   - Installs the fpocket binary via conda-forge (only; other package managers removed)

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. && pwd)"
PY_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-$PROJECT_ROOT/.venv}"\

echo "[AlloFlow-Lite] Using python interpreter: $PY_BIN"
echo "[AlloFlow-Lite] Virtualenv location:   $VENV_DIR"

if [ ! -d "$VENV_DIR" ]; then
  echo "[AlloFlow-Lite] Creating virtual environment..."
  "$PY_BIN" -m venv "$VENV_DIR"
fi

# shellcheck disable=SC1090
source "$VENV_DIR/bin/activate"

echo "[AlloFlow-Lite] Upgrading pip..."
pip install --upgrade pip

echo "[AlloFlow-Lite] Installing Python requirements (includes DeepAllo pins)..."
pip install -r "$PROJECT_ROOT/requirements-lite-gpu.txt"

if python -c "import prody" >/dev/null 2>&1; then
  echo "[AlloFlow-Lite] ProDy already available (Lite NMA features ready)."
elif command -v conda >/dev/null 2>&1; then
  echo "[AlloFlow-Lite] Reminder: install ProDy via conda-forge for NumPy 1.26.x compatibility:"
  echo "  conda install -c conda-forge prody=2.4.1"
else
  echo "[AlloFlow-Lite] WARNING: ProDy not installed. PyPI wheels <2.5 require numpy<1.24; use the conda-forge build or compile from source."
fi

if command -v fpocket >/dev/null 2>&1; then
  echo "[AlloFlow-Lite] fpocket already present on PATH (skipping binary install)."
else
  if command -v conda >/dev/null 2>&1; then
    echo "[AlloFlow-Lite] Installing fpocket via conda-forge..."
    if conda install -y -c conda-forge fpocket; then
      echo "[AlloFlow-Lite] fpocket installed via conda."
    else
      echo "[AlloFlow-Lite] WARNING: conda fpocket install failed."
    fi
  else
    echo "[AlloFlow-Lite] conda not found; please install fpocket manually via conda-forge:\n  conda install -c conda-forge fpocket"
  fi
fi

echo "[AlloFlow-Lite] Done. Activate with: source $VENV_DIR/bin/activate"
