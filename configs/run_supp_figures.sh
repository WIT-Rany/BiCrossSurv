#!/usr/bin/env bash
set -e

PERT="./outcome/attribute_perturb_with_image/attribute_perturbation_all_patients.csv"
SUMM="./outcome/attribute_perturb_with_image/attribute_perturbation_summary.csv"
OUT="./outcome/supp_risk_stratification"

echo "Checking input files..."

if [ ! -f "$PERT" ]; then
  echo "ERROR: Cannot find perturbation file:"
  echo "$PERT"
  exit 1
fi

if [ ! -f "$SUMM" ]; then
  echo "ERROR: Cannot find summary file:"
  echo "$SUMM"
  exit 1
fi

if [ ! -f "plot_supp_risk_stratification_and_quartile_sensitivity.py" ]; then
  echo "ERROR: Cannot find script:"
  echo "plot_supp_risk_stratification_and_quartile_sensitivity.py"
  exit 1
fi

mkdir -p "$OUT"

echo "Generating supplementary figures..."

python plot_supp_risk_stratification_and_quartile_sensitivity.py \
  --perturb_path "$PERT" \
  --summary_path "$SUMM" \
  --out_dir "$OUT" \
  --time_divisor 365.25 \
  --time_label "Follow-up time (years)"

cat > "$OUT/supplementary_figure_legends.txt" <<'TXT'
Supplementary Figure S1. Validation of model-predicted risk stratification.
Patients were ranked according to the baseline risk predicted by BiCrossSurv and divided into tertiles. (a) Distribution of baseline risk with tertile cutoffs. (b) Observed prostate cancer-specific mortality event rates across predicted-risk tertiles. (c) Cancer-specific survival curves for low-, middle-, and high-risk tertiles.

Supplementary Figure S2. Quartile-based sensitivity analysis of group-level perturbation.
Patients in the highest and lowest quartiles of predicted risk were used to repeat the group-level perturbation analysis. Bars indicate the mean change in predicted risk after attribute perturbation, and error bars indicate bootstrap 95% confidence intervals.
TXT

echo "Done."
echo "Figures saved to:"
echo "$OUT"

echo ""
echo "Generated files:"
ls -lh "$OUT" | grep -E "Supplementary_Figure|legend|summary|groups"
