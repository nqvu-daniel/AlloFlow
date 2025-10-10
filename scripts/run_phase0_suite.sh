#!/usr/bin/env bash
set -euo pipefail

# Run Phase-0 baselines:
#  1) DeepAllo vendor baseline + AlloFlow-Lite (mode reducer)
#  2) AlloFlow-Lite with PH (ripser PI) appended to fpocket 19-D (mode base)
# Outputs evaluation JSONs under test_results/.

CPU=0
LOCAL=0
TARGETS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --cpu) CPU=1; shift;;
    --local) LOCAL=1; shift;;
    --targets) shift; while [[ $# -gt 0 && "$1" != --* ]]; do TARGETS+=("$1"); shift; done;;
    *) echo "[WARN] Unknown arg: $1"; shift;;
  esac
done

PYTHONPATH=${PYTHONPATH:-$PWD}
export PYTHONPATH
LOG_DIR=${PWD}/test_results/logs
mkdir -p "${LOG_DIR}"

CPU_FLAG=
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
    echo "[Suite] GPU detected; running with GPU."
  else
    echo "[Suite] No GPU detected; falling back to CPU."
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

echo "[Suite] Run 1/2: Vendor baseline + AlloFlow (mode)"
export ALLOFLOW_LITE_GEOM_REDUCER=mode
export ALLOFLOW_LITE_CENTER_DIST=${ALLOFLOW_LITE_CENTER_DIST:-6.0}
python scripts/run_phase0_autoeval.py ${CPU_FLAG} ${LOCAL_FLAG} "${TARGETS_FLAG[@]}" \
  --out test_results/phase0_eval_mode.json \
  --out-baseline test_results/phase0_eval_deepallo.json \
  --out-aggregate test_results/phase0_eval_mode_only.json \
  2>&1 | tee -a "${LOG_DIR}/suite_mode.log"

echo "[Suite] Run 2/2: AlloFlow (mode + PH ripser PI)"
export ALLOFLOW_LITE_GEOM_REDUCER=ph_ripser_pi
export ALLOFLOW_LITE_PH_SCALE=${ALLOFLOW_LITE_PH_SCALE:-robust}
export ALLOFLOW_LITE_PH_PIXELS=${ALLOFLOW_LITE_PH_PIXELS:-16x16}
export ALLOFLOW_LITE_PH_SPREAD=${ALLOFLOW_LITE_PH_SPREAD:-0.08}
export ALLOFLOW_LITE_PH_MIN_MEMBERS=${ALLOFLOW_LITE_PH_MIN_MEMBERS:-3}
export ALLOFLOW_LITE_PH_TOPK=${ALLOFLOW_LITE_PH_TOPK:-0}
export ALLOFLOW_LITE_PH_NORM=${ALLOFLOW_LITE_PH_NORM:-l2}
export ALLOFLOW_LITE_PH_ALPHA=${ALLOFLOW_LITE_PH_ALPHA:-0.3}
python scripts/run_phase0_autoeval.py ${CPU_FLAG} ${LOCAL_FLAG} "${TARGETS_FLAG[@]}" \
  --skip-truth --out test_results/phase0_eval_ph.json \
  --out-aggregate test_results/phase0_eval_ph_only.json \
  2>&1 | tee -a "${LOG_DIR}/suite_ph.log"

echo "[Suite] Done. See: test_results/phase0_eval_mode.json and test_results/phase0_eval_ph.json"
