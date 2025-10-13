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
TARGETS_FILE="data/deepallo_train_ids_chains.txt"
TIME_LIMIT=900
METRIC="roc_auc"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --env) echo "[WARN] --env ignored; using '${ENV_NAME}'"; shift 2;;
    --gpu) echo "[WARN] --gpu ignored; setup script installs with CUDA index by default"; shift;;
    --cpu) CPU=1; shift;;
    --local) LOCAL=1; shift;;
    --targets) TARGETS_FILE=""; shift; while [[ $# -gt 0 && "$1" != --* ]]; do TARGETS+=("$1"); shift; done;;
    --targets-file) TARGETS_FILE="$2"; shift 2;;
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

echo "[autotrain] Step 1/6: Bootstrap conda env '${ENV_NAME}' (Python 3.11)"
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
TARGETS_FILE_FLAG=()
if [[ -n "${TARGETS_FILE}" && ${#TARGETS[@]} -eq 0 ]]; then
  TARGETS_FILE_FLAG=(--targets-file "${TARGETS_FILE}")
fi
AUTOCHAIN_FLAG=(--no-auto-chain)

TRAIN_GPU_ARGS=()
if [[ ${CPU} -eq 0 && "${GPU_AVAIL}" == "1" ]]; then
  TRAIN_GPU_ARGS=(--num-gpus 1)
fi

TRAIN_COMMON_ARGS=(--num-bag-folds 5 --exclude-nn)

echo "[autotrain] Step 2/6: Phase-0 run (AlloFlow mode + vendor baseline)"
export ALLOFLOW_LITE_GEOM_REDUCER=mode
export ALLOFLOW_LITE_CENTER_DIST=${ALLOFLOW_LITE_CENTER_DIST:-6.0}
python scripts/run_phase0_autoeval.py ${CPU_FLAG} ${LOCAL_FLAG} "${TARGETS_FLAG[@]}" "${TARGETS_FILE_FLAG[@]}" "${AUTOCHAIN_FLAG[@]}" \
  --out test_results/phase0_eval_mode.json \
  --out-baseline test_results/phase0_eval_deepallo.json \
  --out-aggregate test_results/phase0_eval_mode_only.json \
  2>&1 | tee -a "${LOG_DIR}/phase0_mode.log"

echo "[autotrain] Step 3/6: Train AutoML head (mode)"
python scripts/train_automl_head.py \
  --poc-root test_results/POC_alloflow \
  --truth-root test_results/ground_truth \
  --out-dir models/autogluon/alloflow_mode \
  --jaccard 0.4 --metric "${METRIC}" --time-limit "${TIME_LIMIT}" \
  "${TRAIN_COMMON_ARGS[@]}" "${TRAIN_GPU_ARGS[@]}" \
  2>&1 | tee -a "${LOG_DIR}/train_mode.log"

echo "[autotrain] Step 4/6: Phase-0 run (AlloFlow mode+PH, eval skipped)"
export ALLOFLOW_LITE_GEOM_REDUCER=ph_ripser_pi
export ALLOFLOW_LITE_PH_SCALE=${ALLOFLOW_LITE_PH_SCALE:-robust}
export ALLOFLOW_LITE_PH_PIXELS=${ALLOFLOW_LITE_PH_PIXELS:-16x16}
export ALLOFLOW_LITE_PH_SPREAD=${ALLOFLOW_LITE_PH_SPREAD:-0.08}
export ALLOFLOW_LITE_PH_MIN_MEMBERS=${ALLOFLOW_LITE_PH_MIN_MEMBERS:-3}
export ALLOFLOW_LITE_PH_TOPK=${ALLOFLOW_LITE_PH_TOPK:-0}
export ALLOFLOW_LITE_PH_NORM=${ALLOFLOW_LITE_PH_NORM:-l2}
export ALLOFLOW_LITE_PH_ALPHA=${ALLOFLOW_LITE_PH_ALPHA:-0.3}
python scripts/run_phase0_autoeval.py ${CPU_FLAG} ${LOCAL_FLAG} "${TARGETS_FLAG[@]}" "${TARGETS_FILE_FLAG[@]}" "${AUTOCHAIN_FLAG[@]}" \
  --skip-truth --skip-eval \
  --out test_results/phase0_eval_ph.json \
  --out-aggregate test_results/phase0_eval_ph_only.json \
  2>&1 | tee -a "${LOG_DIR}/phase0_ph.log"

echo "[autotrain] Step 5/6: Train AutoML head (mode+PH)"
python scripts/train_automl_head.py \
  --poc-root test_results/POC_alloflow \
  --truth-root test_results/ground_truth \
  --out-dir models/autogluon/alloflow_ph16 \
  --jaccard 0.4 --metric "${METRIC}" --time-limit "${TIME_LIMIT}" \
  "${TRAIN_COMMON_ARGS[@]}" "${TRAIN_GPU_ARGS[@]}" \
  2>&1 | tee -a "${LOG_DIR}/train_ph.log"

echo "[autotrain] Step 6/6: Evaluate with trained heads (train cohort)"

echo "[autotrain] 6a: AlloFlow mode (trained head)"
export ALLOFLOW_LITE_AUTOML_DIR=${REPO_ROOT}/models/autogluon/alloflow_mode
export ALLOFLOW_LITE_GEOM_REDUCER=mode
python scripts/run_phase0_autoeval.py ${CPU_FLAG} ${LOCAL_FLAG} "${TARGETS_FLAG[@]}" "${TARGETS_FILE_FLAG[@]}" "${AUTOCHAIN_FLAG[@]}" \
  --skip-truth \
  --out test_results/phase0_eval_mode_trained.json \
  --out-aggregate test_results/phase0_eval_mode_trained_only.json \
  2>&1 | tee -a "${LOG_DIR}/eval_mode_trained.log"
unset ALLOFLOW_LITE_AUTOML_DIR

echo "[autotrain] 6b: AlloFlow mode+PH (trained head)"
export ALLOFLOW_LITE_AUTOML_DIR=${REPO_ROOT}/models/autogluon/alloflow_ph16
export ALLOFLOW_LITE_GEOM_REDUCER=ph_ripser_pi
export ALLOFLOW_LITE_PH_SCALE=${ALLOFLOW_LITE_PH_SCALE:-robust}
export ALLOFLOW_LITE_PH_PIXELS=${ALLOFLOW_LITE_PH_PIXELS:-16x16}
export ALLOFLOW_LITE_PH_SPREAD=${ALLOFLOW_LITE_PH_SPREAD:-0.08}
export ALLOFLOW_LITE_PH_MIN_MEMBERS=${ALLOFLOW_LITE_PH_MIN_MEMBERS:-3}
export ALLOFLOW_LITE_PH_TOPK=${ALLOFLOW_LITE_PH_TOPK:-0}
export ALLOFLOW_LITE_PH_NORM=${ALLOFLOW_LITE_PH_NORM:-l2}
export ALLOFLOW_LITE_PH_ALPHA=${ALLOFLOW_LITE_PH_ALPHA:-0.3}
python scripts/run_phase0_autoeval.py ${CPU_FLAG} ${LOCAL_FLAG} "${TARGETS_FLAG[@]}" "${TARGETS_FILE_FLAG[@]}" "${AUTOCHAIN_FLAG[@]}" \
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
  echo "[autotrain] 6c: AlloFlow mode (LightGBM ranker)"
  export ALLOFLOW_LITE_RANKER=lightgbm
  export ALLOFLOW_LITE_LGBM_PATH="${LGBM_MODEL_PATH}"
  export ALLOFLOW_LITE_GEOM_REDUCER=mode
  python scripts/run_phase0_autoeval.py ${CPU_FLAG} ${LOCAL_FLAG} "${TARGETS_FLAG[@]}" "${TARGETS_FILE_FLAG[@]}" "${AUTOCHAIN_FLAG[@]}" \
    --skip-truth \
    --out test_results/phase0_eval_lgbm.json \
    --out-aggregate test_results/phase0_eval_lgbm_only.json \
    2>&1 | tee -a "${LOG_DIR}/eval_lgbm.log"
  unset ALLOFLOW_LITE_RANKER
  unset ALLOFLOW_LITE_LGBM_PATH
else
  echo "[autotrain] 6c: LightGBM ranker skipped (model not found at '${LGBM_MODEL_PATH}')."
fi

echo "[autotrain] Step 7/7: Evaluate trained heads on DeepAllo test cohort"
TEST_TARGETS_FILE="data/deepallo_test_ids_chains.txt"
TEST_TARGETS_FILE_FLAG=(--targets-file "${TEST_TARGETS_FILE}")

echo "[autotrain] 7a: Test cohort — AlloFlow mode (trained head)"
export ALLOFLOW_LITE_AUTOML_DIR=${REPO_ROOT}/models/autogluon/alloflow_mode
export ALLOFLOW_LITE_GEOM_REDUCER=mode
python scripts/run_phase0_autoeval.py ${CPU_FLAG} ${LOCAL_FLAG} "${TEST_TARGETS_FILE_FLAG[@]}" --no-auto-chain \
  --out test_results/phase0_eval_test_mode_trained.json \
  --out-baseline test_results/phase0_eval_test_deepallo.json \
  --out-aggregate test_results/phase0_eval_test_mode_trained_only.json \
  2>&1 | tee -a "${LOG_DIR}/eval_test_mode_trained.log"
unset ALLOFLOW_LITE_AUTOML_DIR

echo "[autotrain] 7b: Test cohort — AlloFlow mode+PH (trained head)"
export ALLOFLOW_LITE_AUTOML_DIR=${REPO_ROOT}/models/autogluon/alloflow_ph16
export ALLOFLOW_LITE_GEOM_REDUCER=ph_ripser_pi
export ALLOFLOW_LITE_PH_SCALE=${ALLOFLOW_LITE_PH_SCALE:-robust}
export ALLOFLOW_LITE_PH_PIXELS=${ALLOFLOW_LITE_PH_PIXELS:-16x16}
export ALLOFLOW_LITE_PH_SPREAD=${ALLOFLOW_LITE_PH_SPREAD:-0.08}
export ALLOFLOW_LITE_PH_MIN_MEMBERS=${ALLOFLOW_LITE_PH_MIN_MEMBERS:-3}
export ALLOFLOW_LITE_PH_TOPK=${ALLOFLOW_LITE_PH_TOPK:-0}
export ALLOFLOW_LITE_PH_NORM=${ALLOFLOW_LITE_PH_NORM:-l2}
export ALLOFLOW_LITE_PH_ALPHA=${ALLOFLOW_LITE_PH_ALPHA:-0.3}
python scripts/run_phase0_autoeval.py ${CPU_FLAG} ${LOCAL_FLAG} "${TEST_TARGETS_FILE_FLAG[@]}" --no-auto-chain \
  --out test_results/phase0_eval_test_ph_trained.json \
  --out-aggregate test_results/phase0_eval_test_ph_trained_only.json \
  2>&1 | tee -a "${LOG_DIR}/eval_test_ph_trained.log"
unset ALLOFLOW_LITE_AUTOML_DIR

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
echo "  - Test cohort (mode, trained):       test_results/phase0_eval_test_mode_trained.json"
echo "  - Test cohort (mode, baseline):      test_results/phase0_eval_test_deepallo.json"
echo "  - Test cohort (mode+PH, trained):    test_results/phase0_eval_test_ph_trained.json"
