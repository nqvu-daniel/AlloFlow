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
#   - Installs the fpocket binary via conda if available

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

if command -v conda >/dev/null 2>&1; then
  echo "[AlloFlow-Lite] Installing fpocket via conda-forge..."
  conda install -y -c conda-forge fpocket
else
  cat <<'MSG'
[AlloFlow-Lite] WARNING: conda not found. fpocket binary is required for DeepAllo.
Please install it manually, e.g.:
  conda install -c conda-forge fpocket
or build from https://github.com/Discngine/fpocket
MSG
fi

echo "[AlloFlow-Lite] Done. Activate with: source $VENV_DIR/bin/activate"
