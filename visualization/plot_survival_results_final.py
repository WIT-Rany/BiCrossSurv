import os
import math
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from sksurv.metrics import cumulative_dynamic_auc
from sksurv.util import Surv

warnings.filterwarnings("ignore")


# =========================================================
# 1. 璺緞閰嶇疆锛氭寜浣犲綋鍓嶆寮忓疄楠岀粨鏋滄潵鍐?# =========================================================
BASE_DIR = "outcome"
OUT_DIR = "outcome/final_survival_figures"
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

# time鍗曚綅鏄ぉ
EVAL_TIMES = [365.0, 1095.0, 1825.0]   # 1, 3, 5 years


# =========================================================
# 2. 鍩虹鍑芥暟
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


def concordance_index_numpy(risk, time, event):
    """
    鍜屼綘璁粌鑴氭湰閲屼繚鎸佷竴鑷寸殑 c-index 瀹炵幇
    椋庨櫓瓒婇珮锛岄鍚庤秺宸?    """
    risk = np.asarray(risk, dtype=float)
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=float)

    num = 0.0
    den = 0.0
    n = len(time)

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if event[i] == 1 and time[i] < time[j]:
                den += 1
                if risk[i] > risk[j]:
                    num += 1
                elif risk[i] == risk[j]:
                    num += 0.5
    return num / den if den > 0 else np.nan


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
    """
    涓洪槻姝?cumulative_dynamic_auc 鎶ラ敊锛?    淇濊瘉璇勪及鏃堕棿浣嶄簬鍚堢悊鑼冨洿鍐?    """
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


def compute_td_auc_and_iauc(df, eval_times):
    """
    鍩轰簬 OOF 椋庨櫓鍒嗘暟璁＄畻 time-dependent AUC 鍜?iAUC
    杩欓噷鐢ㄥ悓涓€ OOF 闆嗗悎浼拌 censoring 鍒嗗竷骞惰瘎浼?    """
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

    auc_values = np.asarray(auc_values, dtype=float)
    valid_times = np.asarray(valid_times, dtype=float)

    if len(valid_times) == 1:
        iauc = float(auc_values[0])
    else:
        iauc = trapezoid_integral(valid_times, auc_values) / (valid_times[-1] - valid_times[0])

    auc_df = pd.DataFrame({
        "time": valid_times,
        "time_years": valid_times / 365.0,
        "auc": auc_values
    })
    return auc_df, float(iauc)


def compute_km_and_logrank(df):
    """
    鐢ㄤ腑浣嶆暟鍒囧垎楂樹綆椋庨櫓缁?    """
    cutoff = float(df["risk"].median())

    df = df.copy()
    df["risk_group"] = np.where(df["risk"] >= cutoff, "High risk", "Low risk")

    high = df[df["risk_group"] == "High risk"].copy()
    low = df[df["risk_group"] == "Low risk"].copy()

    logrank_res = logrank_test(
        high["time"],
        low["time"],
        event_observed_A=high["status"],
        event_observed_B=low["status"]
    )

    return {
        "cutoff": cutoff,
        "p_value": float(logrank_res.p_value),
        "test_statistic": float(logrank_res.test_statistic),
        "high_df": high,
        "low_df": low
    }


# =========================================================
# 3. 浣滃浘鍑芥暟
# =========================================================
def plot_km_single(model_name, df, save_path):
    res = compute_km_and_logrank(df)
    high = res["high_df"]
    low = res["low_df"]

    kmf_high = KaplanMeierFitter()
    kmf_low = KaplanMeierFitter()

    plt.figure(figsize=(6.5, 5.5))
    kmf_high.fit(high["time"], event_observed=high["status"], label="High risk")
    kmf_low.fit(low["time"], event_observed=low["status"], label="Low risk")

    ax = plt.gca()
    kmf_high.plot_survival_function(ax=ax, ci_show=True)
    kmf_low.plot_survival_function(ax=ax, ci_show=True)

    plt.title(f"{model_name}\nLog-rank p = {res['p_value']:.3e}")
    plt.xlabel("Time (days)")
    plt.ylabel("Survival probability")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    return res


def plot_km_panel(all_model_results, save_path):
    """
    2 x 3 鎬婚潰鏉垮浘
    """
    n_models = len(MODEL_ORDER)
    ncols = 3
    nrows = math.ceil(n_models / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(18, 10))
    axes = np.array(axes).reshape(-1)

    for idx, model_name in enumerate(MODEL_ORDER):
        ax = axes[idx]
        df = all_model_results[model_name]["df"]
        km_res = all_model_results[model_name]["km"]

        high = km_res["high_df"]
        low = km_res["low_df"]

        kmf_high = KaplanMeierFitter()
        kmf_low = KaplanMeierFitter()

        kmf_high.fit(high["time"], event_observed=high["status"], label="High risk")
        kmf_low.fit(low["time"], event_observed=low["status"], label="Low risk")

        kmf_high.plot_survival_function(ax=ax, ci_show=False)
        kmf_low.plot_survival_function(ax=ax, ci_show=False)

        ax.set_title(f"{model_name}\np = {km_res['p_value']:.3e}", fontsize=11)
        ax.set_xlabel("Time (days)")
        ax.set_ylabel("Survival probability")
        ax.grid(alpha=0.3)

    # 闅愯棌澶氫綑绌哄浘
    for j in range(n_models, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_all_auc_curves(all_model_results, save_path):
    """
    鎵€鏈夋ā鍨嬪湪涓€寮犲浘閲岀殑 time-dependent AUC 鏇茬嚎
    """
    plt.figure(figsize=(8, 6))

    for model_name in MODEL_ORDER:
        auc_df = all_model_results[model_name]["auc_df"]
        iauc = all_model_results[model_name]["iauc"]

        plt.plot(
            auc_df["time_years"].values,
            auc_df["auc"].values,
            marker="o",
            linewidth=2,
            label=f"{model_name} (iAUC={iauc:.4f})"
        )

    plt.xlabel("Time (years)")
    plt.ylabel("Time-dependent AUC")
    plt.title("Time-dependent AUC comparison across models")
    plt.xticks([1, 3, 5])
    plt.ylim(0.5, 1.0)
    plt.grid(alpha=0.3)
    plt.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_iauc_bar(all_model_results, save_path):
    """
    鎵€鏈夋ā鍨?iAUC 鏌辩姸鍥?    """
    model_names = MODEL_ORDER
    iauc_values = [all_model_results[m]["iauc"] for m in model_names]

    plt.figure(figsize=(10, 6))
    bars = plt.bar(range(len(model_names)), iauc_values)

    plt.xticks(range(len(model_names)), model_names, rotation=25, ha="right")
    plt.ylabel("iAUC")
    plt.title("Integrated AUC (iAUC) comparison across models")
    plt.ylim(0.5, max(iauc_values) + 0.08)
    plt.grid(axis="y", alpha=0.3)

    for bar, v in zip(bars, iauc_values):
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 0.005,
            f"{v:.4f}",
            ha="center",
            va="bottom",
            fontsize=9
        )

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


# =========================================================
# 4. 涓荤▼搴?# =========================================================
def main():
    all_model_results = []
    summary_rows = []

    result_dict = {}

    for model_name in MODEL_ORDER:
        csv_path = MODEL_PATHS[model_name]

        if not os.path.exists(csv_path):
            print(f"[WARNING] File not found, skip: {csv_path}")
            continue

        print("=" * 80)
        print(f"Processing: {model_name}")
        print(f"OOF file: {csv_path}")

        df = load_oof_csv(csv_path)

        cindex = concordance_index_numpy(
            risk=df["risk"].values,
            time=df["time"].values,
            event=df["status"].values
        )

        auc_df, iauc = compute_td_auc_and_iauc(df, EVAL_TIMES)

        # 淇濆瓨姣忎釜妯″瀷鐨?AUC csv
        auc_df.to_csv(
            os.path.join(OUT_DIR, f"{model_name.replace(' ', '_').replace('/', '_')}_td_auc.csv"),
            index=False
        )

        # 鍗曠嫭 KM 鍥?        km_save_path = os.path.join(
            OUT_DIR, f"{model_name.replace(' ', '_').replace('/', '_')}_km.png"
        )
        km_res = plot_km_single(model_name, df, km_save_path)

        result_dict[model_name] = {
            "df": df,
            "cindex": cindex,
            "auc_df": auc_df,
            "iauc": iauc,
            "km": km_res,
        }

        summary_rows.append({
            "model": model_name,
            "c_index": cindex,
            "iauc": iauc,
            "logrank_p_value": km_res["p_value"],
            "logrank_test_statistic": km_res["test_statistic"],
            "risk_cutoff_median": km_res["cutoff"],
            "n_patients": len(df),
            "n_events": int(df["status"].sum())
        })

    # 姹囨€昏〃
    summary_df = pd.DataFrame(summary_rows)
    summary_df = summary_df.sort_values(by="iauc", ascending=False).reset_index(drop=True)
    summary_csv_path = os.path.join(OUT_DIR, "survival_metrics_summary.csv")
    summary_df.to_csv(summary_csv_path, index=False)

    # 鎵€鏈夋ā鍨嬩竴涓浘閲岀殑 AUC 鏇茬嚎
    plot_all_auc_curves(
        result_dict,
        os.path.join(OUT_DIR, "all_models_time_dependent_auc.png")
    )

    # 鎵€鏈夋ā鍨?iAUC 鏌辩姸鍥?    plot_iauc_bar(
        result_dict,
        os.path.join(OUT_DIR, "all_models_iauc_bar.png")
    )

    # 鎵€鏈夋ā鍨?KM 鎬婚潰鏉垮浘
    plot_km_panel(
        result_dict,
        os.path.join(OUT_DIR, "all_models_km_panel.png")
    )

    print("\nDone.")
    print(f"Saved summary to: {summary_csv_path}")
    print(f"Saved figures to: {OUT_DIR}")


if __name__ == "__main__":
    main()
