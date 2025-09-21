#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: run_deepallo_baseline.sh [options]

Options:
  --skip-preprocess    Skip preprocessing steps (0-init.py through 5-LM_featurize.py).
  --help               Show this help message and exit.

Run from anywhere after activating the desired Python environment.
USAGE
}

SKIP_PREPROCESS=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-preprocess)
      SKIP_PREPROCESS=1
      shift
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage
      exit 1
      ;;
  esac
done

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
DEEPALLO_DIR="${PROJECT_ROOT}/vendor/deepallo-main"
LOG_ROOT="${PROJECT_ROOT}/test_results/baseline"

mkdir -p "${LOG_ROOT}"
LOG_TS=$(date '+%Y%m%d-%H%M%S')
LOG_DIR="${LOG_ROOT}/${LOG_TS}"
mkdir -p "${LOG_DIR}"

log_run() {
  local label="$1"
  shift
  echo "[INFO] Running ${label} -> $*" | tee -a "${LOG_DIR}/baseline.log"
  (cd "${DEEPALLO_DIR}" && "$@") 2>&1 | tee -a "${LOG_DIR}/${label}.log" | tee -a "${LOG_DIR}/baseline.log"
  echo "[INFO] Completed ${label}" | tee -a "${LOG_DIR}/baseline.log"
}

require_dir() {
  local dir="$1"
  if [[ ! -d "${dir}" ]]; then
    echo "[ERROR] Required directory missing: ${dir}" | tee -a "${LOG_DIR}/baseline.log"
    exit 1
  fi
}

require_file() {
  local file="$1"
  if [[ ! -f "${file}" ]]; then
    echo "[ERROR] Required file missing: ${file}" | tee -a "${LOG_DIR}/baseline.log"
    exit 1
  fi
}

# sanity checks
require_dir "${DEEPALLO_DIR}"
require_dir "${DEEPALLO_DIR}/source_data"
require_file "${DEEPALLO_DIR}/source_data/ASD_Release_201909_AS.txt"
require_dir "${DEEPALLO_DIR}/prot_bert_mtl"
require_dir "${DEEPALLO_DIR}/prot_bert_base"
require_dir "${DEEPALLO_DIR}/data"

if [[ ${SKIP_PREPROCESS} -eq 0 ]]; then
  for step in 0-init.py 1-collect_pdbs.py 2-filter_by_distance.py 3-filter_by_identity.py 4-featurize.py 5-LM_featurize.py; do
    log_run "${step%.py}" python "${step}"
  done
else
  echo "[INFO] Skipping preprocessing as requested" | tee -a "${LOG_DIR}/baseline.log"
fi

log_run "6-xgboost" python 6-xgboost.py
log_run "7-autoML" python 7-autoML.py

# capture environment details
( python -m pip freeze || true ) > "${LOG_DIR}/pip-freeze.txt"
conda info > "${LOG_DIR}/conda-info.txt" 2>/dev/null || true
conda list > "${LOG_DIR}/conda-list.txt" 2>/dev/null || true

cat <<EOF2 | tee -a "${LOG_DIR}/baseline.log"
[INFO] Baseline run complete.
Logs: ${LOG_DIR}
Key outputs:
  - ${LOG_DIR}/6-xgboost.log
  - ${LOG_DIR}/7-autoML.log
  - ${LOG_DIR}/pip-freeze.txt
EOF2
