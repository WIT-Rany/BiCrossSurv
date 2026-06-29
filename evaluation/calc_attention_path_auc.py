import os
import numpy as np
import pandas as pd

from sksurv.metrics import cumulative_dynamic_auc
from sksurv.util import Surv


ROOT = "outcome/runs_mmap_dualpath_v2_fullbag_attention_path_ablation"

MODELS = {
    "Clinical-pathology attention model": "clinical_pathology",
    "Cell-pathology attention model": "cell_pathology",
    "Full Bi-CrossSurv re-run": "full",
}

# 閲嶇偣锛氫紭鍏堟寜鈥滃ぉ鈥濊绠椼€備綘鐨勪富琛ㄥぇ姒傜巼灏辨槸杩欎釜鍙ｅ緞銆?EVAL_TIMES = np.array([365.0, 730.0, 1095.0])
TIME_LABELS = ["AUC_1yr", "AUC_2yr", "AUC_3yr"]


def find_col(df, candidates):
    cols_lower = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in cols_lower:
            return cols_lower[c.lower()]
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
        raise ValueError(
            f"Cannot find required columns in {fp}. Current columns: {df.columns.tolist()}"
        )

    out = df[[time_col, event_col, risk_col]].copy()
    out.columns = ["time", "status", "risk"]
    out["time"] = pd.to_numeric(out["time"], errors="coerce")
    out["status"] = pd.to_numeric(out["status"], errors="coerce")
    out["risk"] = pd.to_numeric(out["risk"], errors="coerce")
    out = out.dropna(subset=["time", "status", "risk"]).reset_index(drop=True)

    return out


def calc_auc(df):
    time = df["time"].values.astype(float)
    event = df["status"].values.astype(bool)
    risk = df["risk"].values.astype(float)

    y = Surv.from_arrays(event=event, time=time)

    print("n =", len(df), "events =", int(event.sum()))
    print("time min / median / max =", np.min(time), np.median(time), np.max(time))

    auc_values = []
    valid_times = []
    valid_labels = []

    for t, lab in zip(EVAL_TIMES, TIME_LABELS):
        n_case = int(((time <= t) & event).sum())
        n_control = int((time > t).sum())
        print(f"{lab} time={t:.0f}: cases before/equal={n_case}, controls after={n_control}")

        if n_case == 0 or n_control == 0 or t >= np.max(time):
            auc_values.append(np.nan)
            continue

        try:
            auc, _ = cumulative_dynamic_auc(y, y, risk, np.array([t]))
            auc_values.append(float(auc[0]))
            valid_times.append(t)
            valid_labels.append(lab)
        except Exception as e:
            print(f"  Failed at {lab}: {e}")
            auc_values.append(np.nan)

    if len(valid_times) >= 2:
        try:
            _, iauc = cumulative_dynamic_auc(y, y, risk, np.array(valid_times))
            iauc = float(iauc)
        except Exception as e:
            print("  iAUC failed:", e)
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
    print("\n" + "=" * 100)
    print(model_name, "|", mode)
    print("=" * 100)

    try:
        df = load_oof(mode)
    except FileNotFoundError:
        print("[Missing]", mode)
        continue

    auc1, auc2, auc3, iauc = calc_auc(df)
    c_mean, c_std = read_cv_cindex(mode)

    rows.append({
        "Model": model_name,
        "mode": mode,
        "C-index": c_mean,
        "C-index_std": c_std,
        "AUC_1yr": auc1,
        "AUC_2yr": auc2,
        "AUC_3yr": auc3,
        "iAUC": iauc,
        "n": len(df),
        "events": int(df["status"].sum()),
    })


res = pd.DataFrame(rows)

numeric_path = os.path.join(ROOT, "attention_path_auc_numeric.csv")
res.to_csv(numeric_path, index=False)

display = res.copy()
for c in ["C-index", "C-index_std", "AUC_1yr", "AUC_2yr", "AUC_3yr", "iAUC"]:
    display[c] = display[c].map(lambda x: "" if pd.isna(x) else f"{x:.4f}")

display_path = os.path.join(ROOT, "attention_path_auc_display.csv")
display.to_csv(display_path, index=False)

print("\n" + "=" * 100)
print("Final table")
print("=" * 100)
print(display.to_string(index=False))
print("\nSaved numeric table to:", numeric_path)
print("Saved display table to:", display_path)

