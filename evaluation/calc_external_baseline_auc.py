import os
import numpy as np
import pandas as pd
from sksurv.metrics import cumulative_dynamic_auc
from sksurv.util import Surv

ROOT = "outcome/runs_external_survival_baselines_5fold"

MODELS = {
    "MCAT-adapted": "mcat_adapted",
    "PORPOISE-style": "porpoise_style",
    "DeepAttnMISL/ABMIL-Cox": "deepattnmisl",
    "MMAI-inspired": "mmai_inspired",
}

EVAL_TIMES = np.array([365.0, 730.0, 1095.0])
TIME_LABELS = ["AUC_1yr", "AUC_2yr", "AUC_3yr"]

def find_col(df, candidates):
    lower = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in lower:
            return lower[c.lower()]
    return None

def load_oof(mode):
    fp = os.path.join(ROOT, mode, "oof_predictions_all_folds.csv")
    if not os.path.exists(fp):
        raise FileNotFoundError(fp)
    df = pd.read_csv(fp)
    time_col = find_col(df, ["time", "survival_time", "OS.time"])
    event_col = find_col(df, ["status", "event", "OS"])
    risk_col = find_col(df, ["risk", "risk_score", "pred", "prediction"])
    if time_col is None or event_col is None or risk_col is None:
        raise ValueError(f"Cannot find required columns in {fp}: {df.columns.tolist()}")
    out = df[[time_col, event_col, risk_col]].copy()
    out.columns = ["time", "status", "risk"]
    out["time"] = pd.to_numeric(out["time"], errors="coerce")
    out["status"] = pd.to_numeric(out["status"], errors="coerce")
    out["risk"] = pd.to_numeric(out["risk"], errors="coerce")
    return out.dropna(subset=["time", "status", "risk"]).reset_index(drop=True)

def calc_auc(df):
    time = df["time"].values.astype(float)
    event = df["status"].values.astype(bool)
    risk = df["risk"].values.astype(float)
    y = Surv.from_arrays(event=event, time=time)
    auc_values = []
    valid_times = []
    for t in EVAL_TIMES:
        try:
            auc, _ = cumulative_dynamic_auc(y, y, risk, np.array([t]))
            auc_values.append(float(auc[0]))
            valid_times.append(t)
        except Exception:
            auc_values.append(np.nan)
    if len(valid_times) >= 2:
        try:
            _, iauc = cumulative_dynamic_auc(y, y, risk, np.array(valid_times))
            iauc = float(iauc)
        except Exception:
            iauc = np.nan
    else:
        iauc = np.nan
    return auc_values[0], auc_values[1], auc_values[2], iauc

def read_cv_cindex(mode):
    fp = os.path.join(ROOT, mode, "cv_summary.csv")
    if not os.path.exists(fp):
        return np.nan, np.nan
    df = pd.read_csv(fp)
    mean_row = df[df["fold"].astype(str) == "mean"]
    std_row = df[df["fold"].astype(str) == "std"]
    if len(mean_row) == 0 or len(std_row) == 0:
        return np.nan, np.nan
    return float(mean_row["c_index"].iloc[0]), float(std_row["c_index"].iloc[0])

rows = []
for model_name, mode in MODELS.items():
    try:
        df = load_oof(mode)
        auc1, auc2, auc3, iauc = calc_auc(df)
        c_mean, c_std = read_cv_cindex(mode)
        rows.append({
            "Model": model_name,
            "C-index": f"{c_mean:.4f} 卤 {c_std:.4f}" if not pd.isna(c_mean) else "N/A",
            "AUC_1yr": f"{auc1:.4f}" if not pd.isna(auc1) else "N/A",
            "AUC_2yr": f"{auc2:.4f}" if not pd.isna(auc2) else "N/A",
            "AUC_3yr": f"{auc3:.4f}" if not pd.isna(auc3) else "N/A",
            "iAUC": f"{iauc:.4f}" if not pd.isna(iauc) else "N/A",
        })
    except FileNotFoundError:
        print(f"Skipping {model_name}: results not found.")

res = pd.DataFrame(rows)
print("\n" + "=" * 80)
print("External Baseline Results")
print("=" * 80)
print(res.to_string(index=False))
res.to_csv(os.path.join(ROOT, "external_baseline_results.csv"), index=False)

