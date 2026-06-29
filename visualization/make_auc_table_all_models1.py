import os
import warnings
import numpy as np
import pandas as pd

from sksurv.metrics import cumulative_dynamic_auc
from sksurv.util import Surv

warnings.filterwarnings("ignore")

# =========================================================
# 1. 璺緞閰嶇疆
# =========================================================
BASE_DIR = "outcome"
OUT_DIR = "outcome/final_survival_figures_pub"
os.makedirs(OUT_DIR, exist_ok=True)

MODEL_PATHS = {
    "Bi-CrossSurv": os.path.join(
        BASE_DIR, "runs_mmap_dualpath_v2_fullbag_5fold_ddp", "oof_predictions_all_folds.csv"
    ),
    "LateFusion-Surv": os.path.join(
        BASE_DIR, "runs_concat_fullbag_5fold_ddp", "oof_predictions_all_folds.csv"
    ),
    "Clinical-only model": os.path.join(
        BASE_DIR, "runs_clinical_only_5fold", "oof_predictions_all_folds.csv"
    ),
    "Cell morphology-only model": os.path.join(
        BASE_DIR, "runs_cell_only_5fold", "oof_predictions_all_folds.csv"
    ),
    "Pathology-only model (mean pooling)": os.path.join(
        BASE_DIR, "runs_image_only_mean_fullbag_5fold_ddp", "oof_predictions_all_folds.csv"
    ),
    "Pathology-only model (AttnMIL pooling)": os.path.join(
        BASE_DIR, "runs_image_only_attnmil_fullbag_5fold_ddp", "oof_predictions_all_folds.csv"
    ),
}

MODEL_ORDER = [
    "Bi-CrossSurv",
    "LateFusion-Surv",
    "Clinical-only model",
    "Cell morphology-only model",
    "Pathology-only model (mean pooling)",
    "Pathology-only model (AttnMIL pooling)",
]

# 銆愪慨鏀圭偣 1銆戯細璇勪及鏃堕棿鐐规敼涓?1骞?365澶?銆?骞?730澶?銆?骞?1095澶?
EVAL_TIMES = [365.0, 730.0, 1095.0]


# =========================================================
# 2. 宸ュ叿鍑芥暟
# =========================================================
def trapezoid_integral(x, y):
    """鎵嬪啓姊舰绉垎锛岄伩鍏?np.trapz 鐗堟湰闂"""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if len(x) < 2:
        return float(y[0]) if len(y) == 1 else np.nan

    area = 0.0
    for i in range(1, len(x)):
        area += (x[i] - x[i - 1]) * (y[i] + y[i - 1]) / 2.0
    return area


def load_oof_csv(csv_path):
    df = pd.read_csv(csv_path)

    required_cols = {"ID", "time", "status", "risk"}
    miss = required_cols - set(df.columns)
    if len(miss) > 0:
        raise ValueError(f"Missing columns in {csv_path}: {miss}")

    df = df.copy()
    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    df["status"] = pd.to_numeric(df["status"], errors="coerce")
    df["risk"] = pd.to_numeric(df["risk"], errors="coerce")
    df = df.dropna(subset=["time", "status", "risk"]).reset_index(drop=True)

    return df


def get_valid_eval_times(df, eval_times):
    t_min = float(df["time"].min())
    t_max = float(df["time"].max())

    valid_times = []
    for t in eval_times:
        if t > t_min and t < t_max:
            valid_times.append(float(t))

    if len(valid_times) == 0:
        raise ValueError(
            f"No valid evaluation times. time range in df: [{t_min}, {t_max}]"
        )
    return valid_times


def compute_auc_table_and_iauc(df, eval_times):
    """
    杩斿洖锛?    auc_map: {365.0: auc1, 730.0: auc2, 1095.0: auc3}
    iauc: integrated AUC
    """
    valid_times = get_valid_eval_times(df, eval_times)

    y_struct = Surv.from_arrays(
        event=df["status"].astype(bool).values,
        time=df["time"].astype(float).values
    )

    auc_values, _ = cumulative_dynamic_auc(
        y_struct,
        y_struct,
        df["risk"].values.astype(float),
        valid_times
    )

    valid_times = np.asarray(valid_times, dtype=float)
    auc_values = np.asarray(auc_values, dtype=float)

    auc_map = {float(t): float(a) for t, a in zip(valid_times, auc_values)}

    if len(valid_times) == 1:
        iauc = float(auc_values[0])
    else:
        iauc = trapezoid_integral(valid_times, auc_values) / (valid_times[-1] - valid_times[0])

    return auc_map, float(iauc)


# =========================================================
# 3. 涓荤▼搴?# =========================================================
def main():
    rows = []

    for model_name in MODEL_ORDER:
        csv_path = MODEL_PATHS[model_name]

        if not os.path.exists(csv_path):
            print(f"[WARNING] File not found, skip: {csv_path}")
            continue

        print("=" * 80)
        print(f"Processing: {model_name}")
        print(f"OOF file: {csv_path}")

        df = load_oof_csv(csv_path)
        auc_map, iauc = compute_auc_table_and_iauc(df, EVAL_TIMES)

        # 銆愪慨鏀圭偣 2銆戯細鎻愬彇 1銆?銆? 骞寸殑 AUC 鍊?        row = {
            "Model": model_name,
            "AUC_1yr": auc_map.get(365.0, np.nan),
            "AUC_2yr": auc_map.get(730.0, np.nan),
            "AUC_3yr": auc_map.get(1095.0, np.nan),
            "iAUC": iauc,
            "N_patients": len(df),
            "N_events": int(df["status"].sum()),
        }
        rows.append(row)

    result_df = pd.DataFrame(rows)

    # 鎸変綘鎯冲睍绀虹殑椤哄簭鎺?    result_df["Model"] = pd.Categorical(result_df["Model"], categories=MODEL_ORDER, ordered=True)
    result_df = result_df.sort_values("Model").reset_index(drop=True)

    # 淇濈暀4浣嶅皬鏁帮紝渚夸簬璁烘枃琛ㄦ牸浣跨敤
    show_df = result_df.copy()
    # 銆愪慨鏀圭偣 3銆戯細鏍煎紡鍖栬緭鍑哄垪鍚嶅搴斾慨鏀?    for col in ["AUC_1yr", "AUC_2yr", "AUC_3yr", "iAUC"]:
        show_df[col] = show_df[col].map(lambda x: f"{x:.4f}" if pd.notna(x) else "")

    # 銆愪慨鏀圭偣 4銆戯細鏂囦欢鍚嶆敼涓?1_2_3y 闃叉瑕嗙洊鑰佹枃浠?    csv_path = os.path.join(OUT_DIR, "all_models_auc_1_2_3y_and_iauc.csv")
    show_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    # 濡傛灉鐜閲屾湁 openpyxl锛屽氨椤轰究瀵煎嚭 xlsx
    try:
        xlsx_path = os.path.join(OUT_DIR, "all_models_auc_1_2_3y_and_iauc.xlsx")
        show_df.to_excel(xlsx_path, index=False)
        print(f"Saved Excel to: {xlsx_path}")
    except Exception as e:
        print(f"[INFO] Excel export skipped: {e}")

    print("\nDone.")
    print(f"Saved CSV to: {csv_path}")
    print(show_df)


if __name__ == "__main__":
    main()
