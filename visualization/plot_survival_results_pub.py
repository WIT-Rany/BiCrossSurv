import os
import math
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from lifelines.plotting import add_at_risk_counts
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

# days
EVAL_TIMES = [365.0, 1095.0, 1825.0]

# colors
HIGH_RISK_COLOR = "#E64B35"   # deep red
LOW_RISK_COLOR = "#4DBBD5"    # deep blue

AUC_COLOR_MAP = {
    "Bi-CrossSurv": "#E64B35",
    "LateFusion-Surv": "#4DBBD5",
    "Clinical-only model": "#00A087",
    "Cell morphology-only model": "#3C5488",
    "Pathology-only model (mean pooling)": "#F39B7F",
    "Pathology-only model (AttnMIL pooling)": "#8491B4",
}


# =========================================================
# 2. 鍩虹鍑芥暟
# =========================================================
def trapezoid_integral(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 2:
        return float(y[0]) if len(y) == 1 else np.nan

    area = 0.0
    for i in range(1, len(x)):
        area += (x[i] - x[i - 1]) * (y[i] + y[i - 1]) / 2.0
    return area


def concordance_index_numpy(risk, time, event):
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
    t_min = float(df["time"].min())
    t_max = float(df["time"].max())

    valid_times = []
    for t in eval_times:
        if t > t_min and t < t_max:
            valid_times.append(float(t))

    if len(valid_times) == 0:
        raise ValueError(f"No valid evaluation times. time range in df: [{t_min}, {t_max}]")
    return valid_times


def compute_td_auc_and_iauc(df, eval_times):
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
        "time_days": valid_times,
        "time_years": valid_times / 365.25,
        "auc": auc_values
    })
    return auc_df, float(iauc)


def compute_km_and_logrank(df):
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


def format_p_value(p):
    if p < 1e-3:
        return f"{p:.2e}"
    return f"{p:.4f}"


def get_year_ticks(df):
    max_years = df["time"].max() / 365.25
    max_tick = max(1, int(math.ceil(max_years)))
    return list(range(0, max_tick + 1))


# =========================================================
# 3. 浣滃浘鍑芥暟
# =========================================================
def plot_km_single_publication(model_name, df, save_path_png, save_path_pdf=None):
    res = compute_km_and_logrank(df)
    high = res["high_df"].copy()
    low = res["low_df"].copy()

    # 杞垚骞达紝渚夸簬灞曠ず
    high["time_years"] = high["time"] / 365.25
    low["time_years"] = low["time"] / 365.25

    kmf_high = KaplanMeierFitter()
    kmf_low = KaplanMeierFitter()

    fig, ax = plt.subplots(figsize=(6.8, 6.4))

    kmf_high.fit(high["time_years"], event_observed=high["status"], label="High risk")
    kmf_low.fit(low["time_years"], event_observed=low["status"], label="Low risk")

    kmf_high.plot_survival_function(
        ax=ax,
        ci_show=True,
        color=HIGH_RISK_COLOR,
        linewidth=2.2,
        ci_alpha=0.18,
        show_censors=True,
        censor_styles={"marker": "|", "ms": 7, "mew": 1.2}
    )
    kmf_low.plot_survival_function(
        ax=ax,
        ci_show=True,
        color=LOW_RISK_COLOR,
        linewidth=2.2,
        ci_alpha=0.18,
        show_censors=True,
        censor_styles={"marker": "|", "ms": 7, "mew": 1.2}
    )

    year_ticks = get_year_ticks(df)
    ax.set_xticks(year_ticks)
    ax.set_xlabel("Time (years)", fontsize=12)
    ax.set_ylabel("Survival probability", fontsize=12)
    ax.set_title(model_name, fontsize=14, fontweight="bold")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(frameon=True, fontsize=11, loc="upper right")

    # p-value 鏍囨敞
    p_text = f"Log-rank p = {format_p_value(res['p_value'])}"
    ax.text(
        0.03, 0.08, p_text,
        transform=ax.transAxes,
        fontsize=11,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.9)
    )

    # 椋庨櫓琛紙鍙樉绀?At risk锛?    add_at_risk_counts(
        kmf_high, kmf_low,
        ax=ax,
        rows_to_show=["At risk"]
    )

    plt.tight_layout()
    plt.savefig(save_path_png, dpi=300, bbox_inches="tight")
    if save_path_pdf is not None:
        plt.savefig(save_path_pdf, bbox_inches="tight")
    plt.close()

    return res


def plot_km_panel_overview(all_model_results, save_path_png, save_path_pdf=None):
    """
    鎬昏 2x3 闈㈡澘鍥撅細涓嶅姞 risk table锛岄伩鍏嶈繃浜庢嫢鎸?    """
    n_models = len(MODEL_ORDER)
    ncols = 3
    nrows = math.ceil(n_models / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(18, 10))
    axes = np.array(axes).reshape(-1)

    for idx, model_name in enumerate(MODEL_ORDER):
        ax = axes[idx]
        df = all_model_results[model_name]["df"]
        km_res = all_model_results[model_name]["km"]

        high = km_res["high_df"].copy()
        low = km_res["low_df"].copy()
        high["time_years"] = high["time"] / 365.25
        low["time_years"] = low["time"] / 365.25

        kmf_high = KaplanMeierFitter()
        kmf_low = KaplanMeierFitter()

        kmf_high.fit(high["time_years"], event_observed=high["status"], label="High risk")
        kmf_low.fit(low["time_years"], event_observed=low["status"], label="Low risk")

        kmf_high.plot_survival_function(
            ax=ax,
            ci_show=False,
            color=HIGH_RISK_COLOR,
            linewidth=2.0,
            show_censors=True,
            censor_styles={"marker": "|", "ms": 5, "mew": 1.0}
        )
        kmf_low.plot_survival_function(
            ax=ax,
            ci_show=False,
            color=LOW_RISK_COLOR,
            linewidth=2.0,
            show_censors=True,
            censor_styles={"marker": "|", "ms": 5, "mew": 1.0}
        )

        ax.set_title(f"{model_name}\np = {format_p_value(km_res['p_value'])}", fontsize=12)
        ax.set_xlabel("Time (years)", fontsize=11)
        ax.set_ylabel("Survival probability", fontsize=11)
        ax.set_xticks(get_year_ticks(df))
        ax.grid(alpha=0.25, linestyle="--")
        ax.legend(frameon=True, fontsize=10, loc="upper right")

    for j in range(n_models, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    plt.savefig(save_path_png, dpi=300, bbox_inches="tight")
    if save_path_pdf is not None:
        plt.savefig(save_path_pdf, bbox_inches="tight")
    plt.close()


def plot_all_auc_curves_publication(all_model_results, save_path_png, save_path_pdf=None):
    plt.figure(figsize=(8.2, 6.0))

    for model_name in MODEL_ORDER:
        auc_df = all_model_results[model_name]["auc_df"]
        iauc = all_model_results[model_name]["iauc"]

        plt.plot(
            auc_df["time_years"].values,
            auc_df["auc"].values,
            marker="o",
            markersize=6,
            linewidth=2.2,
            color=AUC_COLOR_MAP[model_name],
            label=f"{model_name} (iAUC={iauc:.4f})"
        )

    plt.xlabel("Time (years)", fontsize=12)
    plt.ylabel("Time-dependent AUC", fontsize=12)
    plt.title("Time-dependent AUC comparison across models", fontsize=14, fontweight="bold")
    plt.xticks([1, 3, 5], [1, 3, 5])
    plt.ylim(0.5, 1.0)
    plt.grid(alpha=0.25, linestyle="--")
    plt.legend(fontsize=9, frameon=True)
    plt.tight_layout()
    plt.savefig(save_path_png, dpi=300, bbox_inches="tight")
    if save_path_pdf is not None:
        plt.savefig(save_path_pdf, bbox_inches="tight")
    plt.close()


def plot_iauc_bar_publication(all_model_results, save_path_png, save_path_pdf=None):
    model_names = MODEL_ORDER
    iauc_values = [all_model_results[m]["iauc"] for m in model_names]
    colors = [AUC_COLOR_MAP[m] for m in model_names]

    plt.figure(figsize=(10.5, 6.0))
    bars = plt.bar(range(len(model_names)), iauc_values, color=colors, edgecolor="black", linewidth=0.6)

    plt.xticks(range(len(model_names)), model_names, rotation=25, ha="right", fontsize=10)
    plt.ylabel("iAUC", fontsize=12)
    plt.title("Integrated AUC (iAUC) comparison across models", fontsize=14, fontweight="bold")
    plt.ylim(0.5, max(iauc_values) + 0.08)
    plt.grid(axis="y", alpha=0.25, linestyle="--")

    for bar, v in zip(bars, iauc_values):
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 0.004,
            f"{v:.4f}",
            ha="center",
            va="bottom",
            fontsize=9
        )

    plt.tight_layout()
    plt.savefig(save_path_png, dpi=300, bbox_inches="tight")
    if save_path_pdf is not None:
        plt.savefig(save_path_pdf, bbox_inches="tight")
    plt.close()


# =========================================================
# 4. 涓荤▼搴?# =========================================================
def main():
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
        auc_df.to_csv(
            os.path.join(OUT_DIR, f"{model_name.replace(' ', '_').replace('/', '_')}_td_auc.csv"),
            index=False
        )

        km_png = os.path.join(OUT_DIR, f"{model_name.replace(' ', '_').replace('/', '_')}_km_pub.png")
        km_pdf = os.path.join(OUT_DIR, f"{model_name.replace(' ', '_').replace('/', '_')}_km_pub.pdf")
        km_res = plot_km_single_publication(model_name, df, km_png, km_pdf)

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

    summary_df = pd.DataFrame(summary_rows)
    summary_df = summary_df.sort_values(by="iauc", ascending=False).reset_index(drop=True)
    summary_df.to_csv(os.path.join(OUT_DIR, "survival_metrics_summary_pub.csv"), index=False)

    plot_all_auc_curves_publication(
        result_dict,
        os.path.join(OUT_DIR, "all_models_time_dependent_auc_pub.png"),
        os.path.join(OUT_DIR, "all_models_time_dependent_auc_pub.pdf")
    )

    plot_iauc_bar_publication(
        result_dict,
        os.path.join(OUT_DIR, "all_models_iauc_bar_pub.png"),
        os.path.join(OUT_DIR, "all_models_iauc_bar_pub.pdf")
    )

    plot_km_panel_overview(
        result_dict,
        os.path.join(OUT_DIR, "all_models_km_panel_pub.png"),
        os.path.join(OUT_DIR, "all_models_km_panel_pub.pdf")
    )

    print("\nDone.")
    print(f"All publication-style figures saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
