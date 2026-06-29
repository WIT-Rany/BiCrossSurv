#!/bin/bash
set -e

BASE_DIR="."
EVAL_SCRIPT="${BASE_DIR}/evaluate_oof_survival.py"
OUT_BASE="${BASE_DIR}/outcome/eval_all_selected"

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

run_one "dualpath_main" \
  "${BASE_DIR}/outcome/runs_mmap_dualpath_5fold/oof_predictions_all_folds.csv" \
  "${OUT_BASE}/dualpath_main"

run_one "concat" \
  "${BASE_DIR}/outcome/runs_concat_5fold/oof_predictions_all_folds.csv" \
  "${OUT_BASE}/concat"

run_one "clinical_only" \
  "${BASE_DIR}/outcome/runs_clinical_only_5fold/oof_predictions_all_folds.csv" \
  "${OUT_BASE}/clinical_only"

run_one "cell_only" \
  "${BASE_DIR}/outcome/runs_cell_only_5fold/oof_predictions_all_folds.csv" \
  "${OUT_BASE}/cell_only"

run_one "image_only_mean" \
  "${BASE_DIR}/outcome/runs_image_only_mean_5fold/oof_predictions_all_folds.csv" \
  "${OUT_BASE}/image_only_mean"

echo "All evaluations finished."
