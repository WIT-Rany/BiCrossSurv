# -*- coding: utf-8 -*-
"""
Summarize attention-path ablation results from OOF predictions.

It reads each mode's:
    oof_predictions_all_folds.csv

and reports:
    C-index, AUC_1yr, AUC_2yr, AUC_3yr, iAUC

Default input root:
    outcome/runs_mmap_dualpath_v2_fullbag_attention_path_ablation

Note:
    This script assumes survival time is in months, so 1/2/3-year AUC uses 12, 24 and 36 months.

Recommended:
    Use the same AUC evaluation convention as your existing manuscript table if you already have one.
    This script is provided for quick consistent summarization of the ablation runs.
"""

import os
import argparse
import numpy as np
import pandas as pd


def concordance_index_numpy(risk, time, event):
    risk = np.asarray(risk, dtype=float)
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=float)

    num = 0.0
    den = 0.0
    n = len(time)

    for i in range(n):
        if event[i] != 1:
            continue
        for j in range(n):
            if time[i] < time[j]:
                den += 1
                if risk[i] > risk[j]:
                    num += 1
                elif risk[i] == risk[j]:
                    num += 0.5

    return num / den if den > 0 else np.nan


def compute_td_auc_from_oof(df, eval_times=(12.0, 24.0, 36.0)):
    out = {
        "AUC_1yr": np.nan,
        "AUC_2yr": np.nan,
        "AUC_3yr": np.nan,
        "iAUC": np.nan,
    }

    try:
        from sksurv.metrics import cumulative_dynamic_auc
        from sksurv.util import Surv
    except Exception:
        print("[Warning] scikit-survival is not installed. AUC/iAUC will be NaN.")
        print("Install with: pip install scikit-survival")
        return out

    time = pd.to_numeric(df["time"], errors="coerce").values.astype(float)
    event = pd.to_numeric(df["status"], errors="coerce").values.astype(bool)
    risk = pd.to_numeric(df["risk"], errors="coerce").values.astype(float)

    valid = np.isfinite(time) & np.isfinite(risk)
    time = time[valid]
    event = event[valid]
    risk = risk[valid]

    if len(time) < 10 or event.sum() == 0:
        return out

    y = Surv.from_arrays(event=event, time=time)

    eval_times = np.asarray(eval_times, dtype=float)

    # cumulative_dynamic_auc requires all times to be within observed follow-up.
    min_t = np.min(time) + 1e-6
    max_t = np.max(time) - 1e-6
    mask = (eval_times > min_t) & (eval_times < max_t)
    used_times = eval_times[mask]

    if len(used_times) == 0:
        print(f"[Warning] No valid eval_times within follow-up range ({min_t:.3f}, {max_t:.3f}).")
        return out

    try:
        aucs, mean_auc = cumulative_dynamic_auc(y, y, risk, used_times)
    except Exception as e:
        print(f"[Warning] cumulative_dynamic_auc failed: {e}")
        return out

    for t, auc in zip(used_times, aucs):
        if np.isclose(t, 12.0):
            out["AUC_1yr"] = float(auc)
        elif np.isclose(t, 24.0):
            out["AUC_2yr"] = float(auc)
        elif np.isclose(t, 36.0):
            out["AUC_3yr"] = float(auc)

    out["iAUC"] = float(mean_auc)
    return out


def fmt(mean, std=None):
    if std is None or np.isnan(std):
        return f"{mean:.4f}" if np.isfinite(mean) else "NaN"
    return f"{mean:.4f} 卤 {std:.4f}" if np.isfinite(mean) else "NaN"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=str,
        default="outcome/runs_mmap_dualpath_v2_fullbag_attention_path_ablation",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["pathology_global", "clinical_pathology", "cell_pathology", "full"],
    )
    parser.add_argument("--eval_times", nargs="+", type=float, default=[12.0, 24.0, 36.0])
    args = parser.parse_args()

    rows = []

    for mode in args.modes:
        fp = os.path.join(args.root, mode, "oof_predictions_all_folds.csv")
        summary_fp = os.path.join(args.root, mode, "cv_summary.csv")

        if not os.path.exists(fp):
            print(f"[Missing] {mode}: {fp}")
            continue

        df = pd.read_csv(fp).drop_duplicates(subset=["ID"], keep="first").reset_index(drop=True)

        c_index = concordance_index_numpy(
            risk=df["risk"].values,
            time=df["time"].values,
            event=df["status"].values,
        )

        auc = compute_td_auc_from_oof(df, eval_times=args.eval_times)

        selected_reps = ""
        if "selected_reps" in df.columns:
            selected_reps = str(df["selected_reps"].iloc[0])
        elif os.path.exists(summary_fp):
            tmp = pd.read_csv(summary_fp)
            if "selected_reps" in tmp.columns:
                selected_reps = str(tmp["selected_reps"].iloc[0])

        rows.append({
            "Model": mode,
            "selected_reps": selected_reps,
            "C-index": c_index,
            "AUC_1yr": auc["AUC_1yr"],
            "AUC_2yr": auc["AUC_2yr"],
            "AUC_3yr": auc["AUC_3yr"],
            "iAUC": auc["iAUC"],
            "n": len(df),
            "events": int(pd.to_numeric(df["status"], errors="coerce").sum()),
        })

    if len(rows) == 0:
        print("No valid OOF files found.")
        return

    out = pd.DataFrame(rows)

    # Save numeric table
    numeric_fp = os.path.join(args.root, "attention_path_ablation_oof_metrics_numeric.csv")
    out.to_csv(numeric_fp, index=False)

    # Save display table
    display = out.copy()
    for col in ["C-index", "AUC_1yr", "AUC_2yr", "AUC_3yr", "iAUC"]:
        display[col] = display[col].map(lambda x: f"{x:.4f}" if np.isfinite(x) else "NaN")

    display_fp = os.path.join(args.root, "attention_path_ablation_oof_metrics_display.csv")
    display.to_csv(display_fp, index=False)

    print(display.to_string(index=False))
    print("\nSaved numeric table to:", numeric_fp)
    print("Saved display table to:", display_fp)


if __name__ == "__main__":
    main()

