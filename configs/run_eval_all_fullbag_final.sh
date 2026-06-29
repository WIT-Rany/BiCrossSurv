#!/bin/bash
set -e

BASE_DIR="."
EVAL_SCRIPT="${BASE_DIR}/evaluation/evaluate_oof_survival.py"
OUT_BASE="${BASE_DIR}/outcome/eval_all_fullbag_final"

# Replace the CSV paths below with your own exported OOF prediction files.

mkdir -p "${OUT_BASE}"

run_one () {
  MODEL_NAME=$1
  OOF_CSV=$2
  OUT_DIR=$3

  echo "============================================================"
  echo "Evaluating: ${MODEL_NAME}"
  echo "OOF: ${OOF_CSV}"
  echo "OUT: ${OUT_DIR}"
  echo "============================================================"

  python "${EVAL_SCRIPT}" \
    --oof_csv "${OOF_CSV}" \
    --model_name "${MODEL_NAME}" \
    --out_dir "${OUT_DIR}" \
    --group_method median \
    --time_unit days \
    --times_years 1 3 5
}

run_one "dualpath_v2_fullbag" \
  "/path/to/dualpath_v2_fullbag_oof_predictions.csv" \
  "${OUT_BASE}/dualpath_v2_fullbag"

run_one "concat_fullbag" \
  "/path/to/concat_fullbag_oof_predictions.csv" \
  "${OUT_BASE}/concat_fullbag"

run_one "clinical_only" \
  "/path/to/clinical_only_oof_predictions.csv" \
  "${OUT_BASE}/clinical_only"

run_one "cell_only" \
  "/path/to/cell_only_oof_predictions.csv" \
  "${OUT_BASE}/cell_only"

run_one "image_only_mean_fullbag" \
  "/path/to/image_only_mean_fullbag_oof_predictions.csv" \
  "${OUT_BASE}/image_only_mean_fullbag"

run_one "image_only_attnmil_fullbag" \
  "/path/to/image_only_attnmil_fullbag_oof_predictions.csv" \
  "${OUT_BASE}/image_only_attnmil_fullbag"

echo "All evaluations finished."
