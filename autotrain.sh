#!/usr/bin/env bash
set -euo pipefail

# AlloFlow-Lite autotrain driver
# 1) Set up/activate conda env and install dependencies
# 2) Run Phase-0 (mode) → train AutoML head
# 3) Run Phase-0 (mode+PH) → train AutoML head
# 4) Evaluate with trained heads (mode, mode+PH) and write separate JSONs

ENV_NAME="alloflow"   # hard-coded
CPU=0
LOCAL=0
TARGETS=()
TIME_LIMIT=900
METRIC="roc_auc"
PRESET=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --env) echo "[WARN] --env ignored; using '${ENV_NAME}'"; shift 2;;
    --gpu) echo "[WARN] --gpu ignored; setup script installs with CUDA index by default"; shift;;
    --cpu) CPU=1; shift;;
    --local) LOCAL=1; shift;;
    --preset) PRESET="$2"; shift 2;;
    --targets) shift; while [[ $# -gt 0 && "$1" != --* ]]; do TARGETS+=("$1"); shift; done;;
    --time-limit) TIME_LIMIT="$2"; shift 2;;
    --metric) METRIC="$2"; shift 2;;
    *) echo "[WARN] Unknown arg: $1"; shift;;
  esac
done

REPO_ROOT=$(cd "$(dirname "$0")" && pwd)
cd "${REPO_ROOT}"

if [[ ${CPU} -eq 1 ]]; then
  export ALLOFLOW_LITE_TORCH_VARIANT=cpu
fi

echo "[autotrain] Step 1/8: Bootstrap conda env '${ENV_NAME}' (Python 3.11)"
bash scripts/setup_alloflow_env.sh install
unset ALLOFLOW_LITE_TORCH_VARIANT

echo "[autotrain] Activating conda env '${ENV_NAME}'"
# shellcheck disable=SC1091
if ! source "$(conda info --base)/etc/profile.d/conda.sh" 2>/dev/null; then
  # Try common locations as fallback
  if [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
    # shellcheck disable=SC1090
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
  elif [[ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]]; then
    # shellcheck disable=SC1090
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
  else
    echo "[autotrain][ERROR] conda not found. Please install Miniconda/Anaconda." >&2
    exit 2
  fi
fi
conda activate "${ENV_NAME}"

export PYTHONPATH=${PYTHONPATH:-${REPO_ROOT}}
LOG_DIR=${REPO_ROOT}/test_results/logs
mkdir -p "${LOG_DIR}"
CPU_FLAG=
# Auto-detect GPU if --cpu not explicitly requested
GPU_AVAIL=0
if [[ ${CPU} -eq 0 ]]; then
  GPU_AVAIL=$(python - <<'PY'
try:
    import torch
    print('1' if torch.cuda.is_available() else '0')
except Exception:
    print('0')
PY
  )
  if [[ "${GPU_AVAIL}" == "1" ]]; then
    echo "[autotrain] GPU detected; running with GPU."
  else
    echo "[autotrain] No GPU detected; falling back to CPU."
    CPU_FLAG="--cpu"
  fi
else
  CPU_FLAG="--cpu"
fi
LOCAL_FLAG=
[[ ${LOCAL} -eq 1 ]] && LOCAL_FLAG="--local"
TARGETS_FLAG=()
if [[ ${#TARGETS[@]} -gt 0 ]]; then
  TARGETS_FLAG=(--targets "${TARGETS[@]}")
fi
WORKERS_FLAG=()
if [[ -n "${ALLOFLOW_LITE_WORKERS:-}" ]]; then
  WORKERS_FLAG=(--workers "${ALLOFLOW_LITE_WORKERS}")
fi
NCONF_FLAG=()
if [[ -n "${NCONF:-}" ]]; then
  NCONF_FLAG=(--n-conformers "${NCONF}")
fi

TRAIN_GPU_ARGS=()
if [[ ${CPU} -eq 0 && "${GPU_AVAIL}" == "1" ]]; then
  TRAIN_GPU_ARGS=(--num-gpus 1)
fi

TRAIN_COMMON_ARGS=(--num-bag-folds 5 --exclude-nn)

# fpocket note and preset handling
CORES=$(getconf _NPROCESSORS_ONLN 2>/dev/null || nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo "unknown")
echo "[autotrain] CPU logical cores: ${CORES}"
echo "[autotrain] Note: fpocket is single-threaded; parallelize with --workers or ALLOFLOW_LITE_WORKERS."

# Apply preset defaults (overridable)
NCONF=""
if [[ -n "${PRESET}" ]]; then
  if [[ "${PRESET}" == "quick" ]]; then
    NCONF=12
    if [[ -z "${ALLOFLOW_LITE_WORKERS:-}" ]]; then export ALLOFLOW_LITE_WORKERS=4; fi
    echo "[autotrain] Preset=quick → n_conformers=${NCONF}, workers=${ALLOFLOW_LITE_WORKERS}"
  elif [[ "${PRESET}" == "full" ]]; then
    NCONF=60
    if [[ -z "${ALLOFLOW_LITE_WORKERS:-}" ]]; then
      if [[ "${CORES}" =~ ^[0-9]+$ && ${CORES} -ge 2 ]]; then
        HALF=$(( CORES / 2 ))
        if [[ ${HALF} -lt 1 ]]; then HALF=1; fi
        if [[ ${HALF} -gt 8 ]]; then HALF=8; fi
        export ALLOFLOW_LITE_WORKERS=${HALF}
      else
        export ALLOFLOW_LITE_WORKERS=1
      fi
    fi
    echo "[autotrain] Preset=full → n_conformers=${NCONF}, workers=${ALLOFLOW_LITE_WORKERS}"
  else
    echo "[autotrain][warn] Unknown preset '${PRESET}' (use quick|full)."
  fi
fi

# Ensure vendor assets are available locally to avoid network during runs
echo "[autotrain] Step 2/8: Ensure vendor assets present (download if missing)"
BASE_DIR="${REPO_ROOT}/vendor/deepallo-main/prot_bert_base"
MTL_FILE="${REPO_ROOT}/vendor/deepallo-main/prot_bert_mtl/prot_bert_mtl.bin"
# Find any predictor.pkl under models/autogluon
AUTOML_PRED=$(ls -1 "${REPO_ROOT}"/models/autogluon/*/predictor.pkl 2>/dev/null | head -n 1 || true)

NEED_FETCH=0
if [[ ! -d "${BASE_DIR}" ]] || [[ -z $(ls -A "${BASE_DIR}" 2>/dev/null) ]]; then
  NEED_FETCH=1
fi
if [[ ! -f "${MTL_FILE}" ]]; then
  NEED_FETCH=1
fi
if [[ -z "${AUTOML_PRED}" ]]; then
  NEED_FETCH=1
fi

if [[ ${NEED_FETCH} -eq 1 ]]; then
  python scripts/fetch_deepallo_assets.py --skip-dataset 2>&1 | tee -a "${LOG_DIR}/fetch_assets.log"
else
  echo "[autotrain] Vendor assets already present; skipping fetch."
fi

echo "[autotrain] Step 3/8: Vendor baseline (DeepAllo only)"
export ALLOFLOW_LITE_GEOM_REDUCER=mode
export ALLOFLOW_LITE_CENTER_DIST=${ALLOFLOW_LITE_CENTER_DIST:-6.0}
python scripts/run_phase0_autoeval.py ${CPU_FLAG} ${LOCAL_FLAG} "${TARGETS_FLAG[@]}" \
  --vendor-only --out-baseline test_results/phase0_eval_deepallo.json --baseline-only \
  2>&1 | tee -a "${LOG_DIR}/phase0_mode.log"

echo "[autotrain] Step 4/8: Phase-0 run (AlloFlow mode; sequential targets; eval skipped)"
export ALLOFLOW_LITE_GEOM_REDUCER=mode
python scripts/run_phase0_autoeval.py ${CPU_FLAG} ${LOCAL_FLAG} "${TARGETS_FLAG[@]}" "${NCONF_FLAG[@]}" \
  --skip-truth --skip-eval --workers 1 \
  2>&1 | tee -a "${LOG_DIR}/phase0_mode_poc.log"

echo "[autotrain] Step 5/8: Train AutoML head (mode)"
python scripts/train_automl_head.py \
  --poc-root test_results/POC_alloflow \
  --truth-root test_results/ground_truth \
  --out-dir models/autogluon/alloflow_mode \
  --jaccard 0.4 --metric "${METRIC}" --time-limit "${TIME_LIMIT}" \
  "${TRAIN_COMMON_ARGS[@]}" "${TRAIN_GPU_ARGS[@]}" \
  2>&1 | tee -a "${LOG_DIR}/train_mode.log"

echo "[autotrain] Step 6/8: Phase-0 run (AlloFlow mode+PH, eval skipped; ranker=probability)"
export ALLOFLOW_LITE_GEOM_REDUCER=ph_ripser_pi
export ALLOFLOW_LITE_PH_SCALE=${ALLOFLOW_LITE_PH_SCALE:-robust}
export ALLOFLOW_LITE_PH_PIXELS=${ALLOFLOW_LITE_PH_PIXELS:-16x16}
export ALLOFLOW_LITE_PH_SPREAD=${ALLOFLOW_LITE_PH_SPREAD:-0.08}
export ALLOFLOW_LITE_PH_MIN_MEMBERS=${ALLOFLOW_LITE_PH_MIN_MEMBERS:-3}
export ALLOFLOW_LITE_PH_TOPK=${ALLOFLOW_LITE_PH_TOPK:-0}
export ALLOFLOW_LITE_PH_NORM=${ALLOFLOW_LITE_PH_NORM:-l2}
export ALLOFLOW_LITE_PH_ALPHA=${ALLOFLOW_LITE_PH_ALPHA:-0.3}
# Avoid AutoML dim-mismatch before PH head exists
export ALLOFLOW_LITE_RANKER=probability
python scripts/run_phase0_autoeval.py ${CPU_FLAG} ${LOCAL_FLAG} "${TARGETS_FLAG[@]}" "${NCONF_FLAG[@]}" \
  --skip-truth --skip-eval \
  --out test_results/phase0_eval_ph.json \
  --out-aggregate test_results/phase0_eval_ph_only.json \
  2>&1 | tee -a "${LOG_DIR}/phase0_ph.log"
unset ALLOFLOW_LITE_RANKER

echo "[autotrain] Step 7/8: Train AutoML head (mode+PH)"
python scripts/train_automl_head.py \
  --poc-root test_results/POC_alloflow \
  --truth-root test_results/ground_truth \
  --out-dir models/autogluon/alloflow_ph16 \
  --jaccard 0.4 --metric "${METRIC}" --time-limit "${TIME_LIMIT}" \
  "${TRAIN_COMMON_ARGS[@]}" "${TRAIN_GPU_ARGS[@]}" \
  2>&1 | tee -a "${LOG_DIR}/train_ph.log"

echo "[autotrain] Step 8/8: Evaluate with trained heads"

echo "[autotrain] 8a: AlloFlow mode (trained head)"
export ALLOFLOW_LITE_AUTOML_DIR=${REPO_ROOT}/models/autogluon/alloflow_mode
export ALLOFLOW_LITE_GEOM_REDUCER=mode
python scripts/run_phase0_autoeval.py ${CPU_FLAG} ${LOCAL_FLAG} "${TARGETS_FLAG[@]}" "${WORKERS_FLAG[@]}" "${NCONF_FLAG[@]}" \
  --skip-truth \
  --out test_results/phase0_eval_mode_trained.json \
  --out-aggregate test_results/phase0_eval_mode_trained_only.json \
  2>&1 | tee -a "${LOG_DIR}/eval_mode_trained.log"
unset ALLOFLOW_LITE_AUTOML_DIR

echo "[autotrain] 8b: AlloFlow mode+PH (trained head)"
export ALLOFLOW_LITE_AUTOML_DIR=${REPO_ROOT}/models/autogluon/alloflow_ph16
export ALLOFLOW_LITE_GEOM_REDUCER=ph_ripser_pi
export ALLOFLOW_LITE_PH_SCALE=${ALLOFLOW_LITE_PH_SCALE:-robust}
export ALLOFLOW_LITE_PH_PIXELS=${ALLOFLOW_LITE_PH_PIXELS:-16x16}
export ALLOFLOW_LITE_PH_SPREAD=${ALLOFLOW_LITE_PH_SPREAD:-0.08}
export ALLOFLOW_LITE_PH_MIN_MEMBERS=${ALLOFLOW_LITE_PH_MIN_MEMBERS:-3}
export ALLOFLOW_LITE_PH_TOPK=${ALLOFLOW_LITE_PH_TOPK:-0}
export ALLOFLOW_LITE_PH_NORM=${ALLOFLOW_LITE_PH_NORM:-l2}
export ALLOFLOW_LITE_PH_ALPHA=${ALLOFLOW_LITE_PH_ALPHA:-0.3}
python scripts/run_phase0_autoeval.py ${CPU_FLAG} ${LOCAL_FLAG} "${TARGETS_FLAG[@]}" "${WORKERS_FLAG[@]}" "${NCONF_FLAG[@]}" \
  --skip-truth \
  --out test_results/phase0_eval_ph_trained.json \
  --out-aggregate test_results/phase0_eval_ph_trained_only.json \
  2>&1 | tee -a "${LOG_DIR}/eval_ph_trained.log"
unset ALLOFLOW_LITE_AUTOML_DIR

DEFAULT_LGBM_MODEL=${REPO_ROOT}/models/rankers/lgbm_phase0.txt
REQUESTED_LGBM=${ALLOFLOW_LITE_LGBM_PATH:-}
if [[ -z "${REQUESTED_LGBM}" ]]; then
  LGBM_MODEL_PATH="${DEFAULT_LGBM_MODEL}"
else
  LGBM_MODEL_PATH="${REQUESTED_LGBM}"
fi

if [[ ! -f "${LGBM_MODEL_PATH}" && -f "${REPO_ROOT}/${LGBM_MODEL_PATH}" ]]; then
  LGBM_MODEL_PATH="${REPO_ROOT}/${LGBM_MODEL_PATH}"
fi

if [[ -f "${LGBM_MODEL_PATH}" ]]; then
  echo "[autotrain] 8c: AlloFlow mode (LightGBM ranker)"
  export ALLOFLOW_LITE_RANKER=lightgbm
  export ALLOFLOW_LITE_LGBM_PATH="${LGBM_MODEL_PATH}"
  export ALLOFLOW_LITE_GEOM_REDUCER=mode
  python scripts/run_phase0_autoeval.py ${CPU_FLAG} ${LOCAL_FLAG} "${TARGETS_FLAG[@]}" \
    "${WORKERS_FLAG[@]}" "${NCONF_FLAG[@]}" \
    --skip-truth \
    --out test_results/phase0_eval_lgbm.json \
    --out-aggregate test_results/phase0_eval_lgbm_only.json \
    2>&1 | tee -a "${LOG_DIR}/eval_lgbm.log"
  unset ALLOFLOW_LITE_RANKER
  unset ALLOFLOW_LITE_LGBM_PATH
else
  echo "[autotrain] 6c: LightGBM ranker skipped (model not found at '${LGBM_MODEL_PATH}')."
fi

echo "[autotrain] Completed. Key outputs:"
echo "  - Vendor baseline (combined):        test_results/phase0_eval_mode.json (baseline section)"
echo "  - DeepAllo-only baseline:            test_results/phase0_eval_deepallo.json"
echo "  - AlloFlow mode (vendor head):       test_results/phase0_eval_mode_only.json"
echo "  - AlloFlow mode+PH (vendor head):    test_results/phase0_eval_ph_only.json"
echo "  - AlloFlow mode (trained head):      test_results/phase0_eval_mode_trained_only.json"
echo "  - AlloFlow mode+PH (trained head):   test_results/phase0_eval_ph_trained_only.json"
if [[ -f "${LGBM_MODEL_PATH}" ]]; then
  echo "  - AlloFlow mode (LightGBM ranker):   test_results/phase0_eval_lgbm_only.json"
fi
