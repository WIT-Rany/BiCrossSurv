import os
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test

try:
    from sksurv.util import Surv
    from sksurv.metrics import cumulative_dynamic_auc
    SKSURV_AVAILABLE = True
except Exception:
    SKSURV_AVAILABLE = False


def read_oof_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"ID", "time", "status", "risk"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing required columns: {missing}")

    df = df.copy()
    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    df["status"] = pd.to_numeric(df["status"], errors="coerce")
    df["risk"] = pd.to_numeric(df["risk"], errors="coerce")
    df = df.dropna(subset=["time", "status", "risk"]).reset_index(drop=True)

    if df["ID"].duplicated().any():
        df = df.drop_duplicates(subset=["ID"], keep="first").reset_index(drop=True)

    return df


def make_risk_group(df: pd.DataFrame, method: str = "median") -> pd.DataFrame:
    df = df.copy()

    if method == "median":
        cutoff = df["risk"].median()
    elif method == "mean":
        cutoff = df["risk"].mean()
    else:
        raise ValueError("group_method must be 'median' or 'mean'")

    df["risk_group"] = np.where(df["risk"] >= cutoff, "High risk", "Low risk")
    return df, float(cutoff)


def plot_km(df: pd.DataFrame, out_png: str, title: str):
    kmf_high = KaplanMeierFitter()
    kmf_low = KaplanMeierFitter()

    high = df["risk_group"] == "High risk"
    low = df["risk_group"] == "Low risk"

    plt.figure(figsize=(7, 5))

    kmf_high.fit(
        durations=df.loc[high, "time"],
        event_observed=df.loc[high, "status"],
        label="High risk"
    )
    kmf_high.plot(ci_show=True)

    kmf_low.fit(
        durations=df.loc[low, "time"],
        event_observed=df.loc[low, "status"],
        label="Low risk"
    )
    kmf_low.plot(ci_show=True)

    plt.title(title)
    plt.xlabel("Time")
    plt.ylabel("Survival probability")
    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()


def compute_logrank(df: pd.DataFrame):
    high = df["risk_group"] == "High risk"
    low = df["risk_group"] == "Low risk"

    result = logrank_test(
        df.loc[high, "time"],
        df.loc[low, "time"],
        event_observed_A=df.loc[high, "status"],
        event_observed_B=df.loc[low, "status"],
    )

    return {
        "test_statistic": float(result.test_statistic),
        "p_value": float(result.p_value)
    }


def convert_years_to_native_time(times_years, time_unit: str):
    times_years = np.asarray(times_years, dtype=float)

    if time_unit == "days":
        return times_years * 365.0
    elif time_unit == "months":
        return times_years * 12.0
    elif time_unit == "years":
        return times_years
    else:
        raise ValueError("time_unit must be one of: days, months, years")


def get_default_eval_times(df: pd.DataFrame, time_unit: str):
    """
    优先返回 1/3/5 年对应时间点。
    如果这些时间点超出当前数据范围，则退化为事件时间分位数。
    """
    candidate = convert_years_to_native_time([1, 3, 5], time_unit)

    t_min = df["time"].min()
    t_max = df["time"].max()
    candidate = candidate[(candidate > t_min) & (candidate < t_max)]

    if len(candidate) >= 2:
        return np.asarray(candidate, dtype=float)

    # 退化为事件时间分位数
    event_times = df.loc[df["status"] == 1, "time"].values.astype(float)
    if len(event_times) >= 5:
        q = np.array([0.2, 0.4, 0.6, 0.8])
        times = np.quantile(event_times, q)
    else:
        all_times = df["time"].values.astype(float)
        q = np.array([0.2, 0.4, 0.6, 0.8])
        times = np.quantile(all_times, q)

    times = np.unique(times.astype(float))
    times = times[(times > t_min) & (times < t_max)]
    return times


def compute_iauc_from_oof(df: pd.DataFrame, eval_times=None):
    if not SKSURV_AVAILABLE:
        raise ImportError(
            "scikit-survival is not available. Please install scikit-survival first."
        )

    df = df.copy()
    eval_times = np.asarray(eval_times, dtype=float)

    t_min = df["time"].min()
    t_max = df["time"].max()
    eval_times = eval_times[(eval_times > t_min) & (eval_times < t_max)]

    if len(eval_times) == 0:
        raise ValueError("No valid eval_times remain after filtering by observed survival range.")

    fold_auc_rows = []

    if "fold" in df.columns:
        folds = sorted(df["fold"].dropna().unique().tolist())
        for fold in folds:
            test_df = df[df["fold"] == fold].copy()
            train_df = df[df["fold"] != fold].copy()

            y_train = Surv.from_arrays(
                event=train_df["status"].astype(bool).values,
                time=train_df["time"].astype(float).values
            )
            y_test = Surv.from_arrays(
                event=test_df["status"].astype(bool).values,
                time=test_df["time"].astype(float).values
            )

            fold_times = eval_times[
                (eval_times > test_df["time"].min()) &
                (eval_times < test_df["time"].max())
            ]
            if len(fold_times) == 0:
                continue

            aucs, mean_auc = cumulative_dynamic_auc(
                y_train,
                y_test,
                test_df["risk"].astype(float).values,
                fold_times
            )

            fold_auc_rows.append(pd.DataFrame({
                "fold": fold,
                "time": fold_times,
                "auc": aucs
            }))

        if len(fold_auc_rows) == 0:
            raise ValueError("No valid fold-wise AUCs could be computed.")

        auc_df = pd.concat(fold_auc_rows, axis=0, ignore_index=True)

        summary = (
            auc_df.groupby("time")["auc"]
            .agg(auc_mean="mean", auc_std="std")
            .reset_index()
        )

        x = summary["time"].values.astype(float)
        y = summary["auc_mean"].values.astype(float)

        area = 0.0
        for i in range(1, len(x)):
            area += (x[i] - x[i - 1]) * (y[i] + y[i - 1]) / 2.0

        iauc = float(area / (x[-1] - x[0]))
        return summary, iauc

    else:
        y_all = Surv.from_arrays(
            event=df["status"].astype(bool).values,
            time=df["time"].astype(float).values
        )

        aucs, mean_auc = cumulative_dynamic_auc(
            y_all,
            y_all,
            df["risk"].astype(float).values,
            eval_times
        )

        summary = pd.DataFrame({
            "time": eval_times,
            "auc_mean": aucs,
            "auc_std": np.zeros_like(aucs, dtype=float)
        })

        iauc = float(mean_auc)
        return summary, iauc
    
    
def plot_auc_curve(summary_df: pd.DataFrame, out_png: str, title: str):
    plt.figure(figsize=(7, 5))
    plt.plot(summary_df["time"], summary_df["auc_mean"], marker="o")

    if "auc_std" in summary_df.columns:
        lower = summary_df["auc_mean"] - summary_df["auc_std"]
        upper = summary_df["auc_mean"] + summary_df["auc_std"]
        plt.fill_between(summary_df["time"], lower, upper, alpha=0.2)

    plt.xlabel("Time")
    plt.ylabel("Time-dependent AUC")
    plt.title(title)
    plt.ylim(0.0, 1.0)
    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--oof_csv", type=str, required=True)
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--group_method", type=str, default="median", choices=["median", "mean"])
    parser.add_argument("--time_unit", type=str, default="days", choices=["days", "months", "years"])
    parser.add_argument("--times", type=float, nargs="*", default=None,
                        help="Evaluation times in native unit, e.g. 365 1095 1825")
    parser.add_argument("--times_years", type=float, nargs="*", default=None,
                        help="Evaluation times in years, e.g. 1 3 5")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    df = read_oof_csv(args.oof_csv)
    print(f"Loaded {len(df)} rows from: {args.oof_csv}")
    print(f"time unit: {args.time_unit}")

    # KM + log-rank
    km_df, cutoff = make_risk_group(df, method=args.group_method)
    print(f"Risk grouping cutoff ({args.group_method}): {cutoff:.6f}")

    km_png = os.path.join(args.out_dir, f"{args.model_name}_km.png")
    plot_km(km_df, km_png, title=f"{args.model_name} KM curve")

    logrank_res = compute_logrank(km_df)
    print("Log-rank result:", logrank_res)

    # 确定 AUC 时间点
    eval_times = None
    if args.times is not None and len(args.times) > 0:
        eval_times = np.asarray(args.times, dtype=float)
    elif args.times_years is not None and len(args.times_years) > 0:
        eval_times = convert_years_to_native_time(args.times_years, args.time_unit)
    else:
        eval_times = get_default_eval_times(df, args.time_unit)

    print("AUC evaluation times:", eval_times.tolist())

    iauc_summary_path = None
    iauc_png = None
    iauc_value = None

    if SKSURV_AVAILABLE:
        auc_summary_df, iauc_value = compute_iauc_from_oof(df, eval_times=eval_times)
        iauc_summary_path = os.path.join(args.out_dir, f"{args.model_name}_time_dependent_auc.csv")
        auc_summary_df.to_csv(iauc_summary_path, index=False)

        iauc_png = os.path.join(args.out_dir, f"{args.model_name}_time_dependent_auc.png")
        plot_auc_curve(
            auc_summary_df,
            iauc_png,
            title=f"{args.model_name} time-dependent AUC"
        )
        print(f"iAUC: {iauc_value:.6f}")
    else:
        print("scikit-survival not available, skip iAUC.")

    summary = {
        "model_name": args.model_name,
        "n_patients": int(df["ID"].nunique()),
        "time_unit": args.time_unit,
        "group_method": args.group_method,
        "risk_cutoff": float(cutoff),
        "eval_times": [float(x) for x in eval_times],
        "logrank_test_statistic": float(logrank_res["test_statistic"]),
        "logrank_p_value": float(logrank_res["p_value"]),
        "iauc": None if iauc_value is None else float(iauc_value),
        "km_png": km_png,
        "iauc_png": iauc_png,
        "iauc_summary_csv": iauc_summary_path,
    }

    summary_json = os.path.join(args.out_dir, f"{args.model_name}_summary.json")
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    summary_txt = os.path.join(args.out_dir, f"{args.model_name}_summary.txt")
    with open(summary_txt, "w", encoding="utf-8") as f:
        f.write(f"Model: {summary['model_name']}\n")
        f.write(f"Patients: {summary['n_patients']}\n")
        f.write(f"Time unit: {summary['time_unit']}\n")
        f.write(f"Grouping method: {summary['group_method']}\n")
        f.write(f"Risk cutoff: {summary['risk_cutoff']:.6f}\n")
        f.write(f"Eval times: {summary['eval_times']}\n")
        f.write(f"log-rank statistic: {summary['logrank_test_statistic']:.6f}\n")
        f.write(f"log-rank p-value: {summary['logrank_p_value']:.6g}\n")
        if summary["iauc"] is not None:
            f.write(f"iAUC: {summary['iauc']:.6f}\n")

    print(f"Saved KM figure to: {km_png}")
    print(f"Saved summary to: {summary_json}")
    if iauc_summary_path is not None:
        print(f"Saved time-dependent AUC csv to: {iauc_summary_path}")


if __name__ == "__main__":
    main()