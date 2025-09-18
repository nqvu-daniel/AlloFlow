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
#   - Installs the fpocket binary via the best available package manager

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
  elif command -v brew >/dev/null 2>&1; then
    echo "[AlloFlow-Lite] Installing fpocket via Homebrew..."
    if brew install fpocket; then
      echo "[AlloFlow-Lite] fpocket installed via Homebrew."
    else
      echo "[AlloFlow-Lite] WARNING: Homebrew fpocket install failed."
    fi
  elif command -v apt-get >/dev/null 2>&1; then
    echo "[AlloFlow-Lite] Attempting fpocket install via apt-get (requires sudo)."
    if sudo apt-get update && sudo apt-get install -y fpocket; then
      echo "[AlloFlow-Lite] fpocket installed via apt-get."
    else
      echo "[AlloFlow-Lite] WARNING: apt-get fpocket install failed."
    fi
  else
    cat <<'MSG'
[AlloFlow-Lite] WARNING: could not find conda, Homebrew, or apt-get to install fpocket automatically.
Please install the fpocket CLI manually. Options include:
  - conda install -c conda-forge fpocket
  - brew install fpocket
  - build from https://github.com/Discngine/fpocket
Make sure the fpocket executable is on your PATH before running DeepAllo.
MSG
  fi
fi

echo "[AlloFlow-Lite] Done. Activate with: source $VENV_DIR/bin/activate"
