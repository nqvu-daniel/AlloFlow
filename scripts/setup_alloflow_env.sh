#!/usr/bin/env bash
set -euo pipefail

# AlloFlow-Lite environment bootstrapper (conda + pip + native deps)
# Hard-coded to Python 3.11 and env name 'alloflow'.
# Modes:
#   bash scripts/setup_alloflow_env.sh            # create+install (default)
#   bash scripts/setup_alloflow_env.sh create     # create env only
#   bash scripts/setup_alloflow_env.sh install    # install deps into existing env
#   bash scripts/setup_alloflow_env.sh verify     # verify tools are available

ENV_NAME=${ENV_NAME:-alloflow}
ACTION=${1:-all}

log() { echo "[AlloFlow][setup] $*"; }
die() { echo "[AlloFlow][setup][ERROR] $*" >&2; exit 2; }

# Ensure conda shell functions are available
_init_conda() {
  if command -v conda >/dev/null 2>&1; then
    # shellcheck disable=SC1090
    eval "$(conda shell.bash hook)" 2>/dev/null || source "$(conda info --base)/etc/profile.d/conda.sh"
    return 0
  fi
  # Try common locations
  if [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
    # shellcheck disable=SC1090
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
  elif [[ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]]; then
    # shellcheck disable=SC1090
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
  else
    die "conda not found in PATH. Install Miniconda/Anaconda and retry."
  fi
}

_env_exists() {
  conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"
}

_create_env() {
  if _env_exists; then
    log "Conda env '${ENV_NAME}' already exists; skipping create."
  else
    log "Creating conda env '${ENV_NAME}' (python=3.11)"
    conda create -y -n "${ENV_NAME}" python=3.11
  fi
}

_install_deps() {
  log "Upgrading pip tooling (inside '${ENV_NAME}')"
  conda run -n "${ENV_NAME}" python -m pip install --upgrade pip setuptools wheel

  log "Installing native deps (ProDy, fpocket) into '${ENV_NAME}'"
  conda install -y -n "${ENV_NAME}" -c conda-forge prody=2.6.1 fpocket

  log "Installing Python requirements (Lite stack; CUDA wheels index included by default)"
  conda run -n "${ENV_NAME}" python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements-lite-gpu.txt

  log "Ensuring Biopython present"
  conda run -n "${ENV_NAME}" python - <<'PY'
import importlib, sys, subprocess
try:
    importlib.import_module('Bio')
except Exception:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'biopython'])
PY
}

_verify() {
  log "Verifying fpocket and ProDy in '${ENV_NAME}'"
  conda run -n "${ENV_NAME}" fpocket -V || die "fpocket missing in env '${ENV_NAME}'"
  conda run -n "${ENV_NAME}" python - <<'PY'
import prody; print('[AlloFlow][setup] ProDy', prody.__version__)
PY
}

_init_conda

case "${ACTION}" in
  create)
    _create_env
    ;;
  install)
    _create_env
    _install_deps
    _verify
    ;;
  verify)
    _verify
    ;;
  all|*)
    _create_env
    # Activate right away for interactive shells (no-op for non-interactive callers)
    conda activate "${ENV_NAME}" || true
    _install_deps
    _verify
    ;;
esac

log "Done. Activate with: conda activate ${ENV_NAME}"
