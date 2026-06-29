# -*- coding: utf-8 -*-
import os
import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import chi2

IMAGE_MODALITY_ATTR = "Image modality"

VALID_ATTRS = [
    "Cell color/texture",
    "Cell spatial/location",
    "Cell shape/size",
    "Gleason",
    "Cell gray statistics",
    "Age",
    "N",
    "Cell count/mask",
    "T",
    IMAGE_MODALITY_ATTR,
    "M",
]


def set_plot_style():
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def normalize_id(x):
    if pd.isna(x):
        return ""
    s = str(x).strip()
    s = s.replace("_", "-")
    if s.endswith(".0"):
        s = s[:-2]
    return s


def save_figure(fig, out_base):
    fig.savefig(out_base + ".png", bbox_inches="tight")
    fig.savefig(out_base + ".pdf", bbox_inches="tight")
    plt.close(fig)


def load_perturbation_table(path):
    df = pd.read_csv(path)
    required = {"ID", "baseline_risk", "time", "status", "attribute", "delta_risk"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in perturbation file: {missing}")

    df["ID"] = df["ID"].map(normalize_id)
    df["baseline_risk"] = pd.to_numeric(df["baseline_risk"], errors="coerce")
    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    df["status"] = pd.to_numeric(df["status"], errors="coerce")
    df["delta_risk"] = pd.to_numeric(df["delta_risk"], errors="coerce")
    df["attribute"] = df["attribute"].astype(str)

    df = df[df["attribute"].isin(VALID_ATTRS)].copy()
    df = df.dropna(subset=["ID", "baseline_risk", "time", "status", "delta_risk"])

    return df


def make_baseline_df(pert_df):
    base = (
        pert_df[["ID", "baseline_risk", "time", "status"]]
        .drop_duplicates("ID")
        .copy()
    )

    # 用 rank + qcut，保证三分位/四分位人数尽量均衡
    base["risk_rank"] = base["baseline_risk"].rank(method="first")

    base["risk_tertile"] = pd.qcut(
        base["risk_rank"],
        q=3,
        labels=["Low tertile", "Middle tertile", "High tertile"]
    )

    base["risk_quartile"] = pd.qcut(
        base["risk_rank"],
        q=4,
        labels=["Q1 lowest", "Q2", "Q3", "Q4 highest"]
    )

    return base


def summarize_risk_groups(base_df, group_col):
    order_map = {
        "Low tertile": 0,
        "Middle tertile": 1,
        "High tertile": 2,
        "Q1 lowest": 0,
        "Q2": 1,
        "Q3": 2,
        "Q4 highest": 3,
    }

    summary = (
        base_df
        .groupby(group_col, observed=False)
        .agg(
            n=("ID", "count"),
            events=("status", "sum"),
            event_rate=("status", "mean"),
            mean_risk=("baseline_risk", "mean"),
            median_risk=("baseline_risk", "median"),
            min_risk=("baseline_risk", "min"),
            max_risk=("baseline_risk", "max"),
        )
        .reset_index()
    )
    summary["order"] = summary[group_col].astype(str).map(order_map)
    summary = summary.sort_values("order").drop(columns="order")
    return summary


def km_step_curve(time, event, time_divisor=1.0):
    time = np.asarray(time, dtype=float) / float(time_divisor)
    event = np.asarray(event, dtype=int)

    max_time = np.nanmax(time)
    event_times = np.sort(np.unique(time[event == 1]))

    x = [0.0]
    y = [1.0]
    surv = 1.0

    for t in event_times:
        n_at_risk = np.sum(time >= t)
        d = np.sum((time == t) & (event == 1))
        if n_at_risk <= 0:
            continue

        x.extend([t, t])
        y.extend([surv, surv * (1.0 - d / n_at_risk)])
        surv = surv * (1.0 - d / n_at_risk)

    x.append(max_time)
    y.append(surv)

    return np.asarray(x), np.asarray(y)


def multigroup_logrank(time, event, group):
    """
    多组 log-rank test，返回 chi-square statistic 和 p value。
    不依赖 lifelines。
    """
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    group = np.asarray(group).astype(str)

    groups = list(pd.unique(group))
    groups = sorted(groups)
    k = len(groups)

    if k < 2:
        return np.nan, np.nan

    event_times = np.sort(np.unique(time[event == 1]))

    O = np.zeros(k, dtype=float)
    E = np.zeros(k, dtype=float)
    V = np.zeros((k, k), dtype=float)

    for t in event_times:
        at_risk = time >= t
        events_at_t = (time == t) & (event == 1)

        n_i = np.array([np.sum(at_risk & (group == g)) for g in groups], dtype=float)
        d_i = np.array([np.sum(events_at_t & (group == g)) for g in groups], dtype=float)

        n = n_i.sum()
        d = d_i.sum()

        if n <= 1 or d <= 0:
            continue

        O += d_i
        E += d * n_i / n

        factor = d * (n - d) / (n * n * (n - 1))
        for i in range(k):
            for j in range(k):
                if i == j:
                    V[i, i] += factor * n_i[i] * (n - n_i[i])
                else:
                    V[i, j] += -factor * n_i[i] * n_i[j]

    z = (O - E)[:-1]
    V_sub = V[:-1, :-1]

    try:
        stat = float(z.T @ np.linalg.pinv(V_sub) @ z)
        p = float(chi2.sf(stat, k - 1))
    except Exception:
        stat, p = np.nan, np.nan

    return stat, p


def get_attribute_order(summary_path=None):
    if summary_path is not None and os.path.exists(summary_path):
        try:
            s = pd.read_csv(summary_path)
            if {"attribute", "mean_abs_delta_risk"}.issubset(s.columns):
                s = s[s["attribute"].isin(VALID_ATTRS)].copy()
                s["mean_abs_delta_risk"] = pd.to_numeric(
                    s["mean_abs_delta_risk"], errors="coerce"
                )
                s = s.sort_values("mean_abs_delta_risk", ascending=False)
                attrs = s["attribute"].tolist()
                attrs = [a for a in attrs if a in VALID_ATTRS]
                if len(attrs) > 0:
                    return attrs
        except Exception as e:
            warnings.warn(f"Cannot read summary_path for attribute order: {e}")

    return VALID_ATTRS


def bootstrap_ci_mean(x, n_boot=1000, seed=42):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]

    if len(x) == 0:
        return np.nan, np.nan
    if len(x) == 1 or n_boot <= 0:
        return np.nan, np.nan

    rng = np.random.default_rng(seed)
    boots = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


def summarize_quartile_perturbation(pert_df, base_df, n_boot=1000, seed=42):
    tmp = pert_df.merge(
        base_df[["ID", "risk_quartile"]],
        on="ID",
        how="left"
    )

    tmp = tmp[tmp["risk_quartile"].isin(["Q1 lowest", "Q4 highest"])].copy()

    rows = []
    for (q, attr), sub in tmp.groupby(["risk_quartile", "attribute"], observed=False):
        vals = sub["delta_risk"].dropna().values.astype(float)
        lo, hi = bootstrap_ci_mean(vals, n_boot=n_boot, seed=seed)

        rows.append({
            "risk_quartile": str(q),
            "attribute": attr,
            "n": len(vals),
            "mean_delta_risk": float(np.mean(vals)) if len(vals) else np.nan,
            "median_delta_risk": float(np.median(vals)) if len(vals) else np.nan,
            "mean_abs_delta_risk": float(np.mean(np.abs(vals))) if len(vals) else np.nan,
            "ci_low": lo,
            "ci_high": hi,
        })

    return pd.DataFrame(rows)


def plot_supplementary_s1(base_df, out_base, time_divisor=12.0, time_label="Follow-up time (years)"):
    tertile_summary = summarize_risk_groups(base_df, "risk_tertile")

    q33 = base_df["baseline_risk"].quantile(1 / 3)
    q67 = base_df["baseline_risk"].quantile(2 / 3)

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))
    ax_a, ax_b, ax_c = axes

    # a. baseline risk distribution
    ax_a.hist(base_df["baseline_risk"], bins=30, edgecolor="black", linewidth=0.4, alpha=0.85)
    ax_a.axvline(q33, linestyle="--", linewidth=1.2, color="black")
    ax_a.axvline(q67, linestyle="--", linewidth=1.2, color="black")
    ax_a.set_xlabel("Baseline risk predicted by BiCrossSurv")
    ax_a.set_ylabel("Number of patients")
    ax_a.set_title("Predicted risk distribution")
    ax_a.text(q33, ax_a.get_ylim()[1] * 0.92, "33.3%", ha="right", va="top", fontsize=9)
    ax_a.text(q67, ax_a.get_ylim()[1] * 0.92, "66.7%", ha="left", va="top", fontsize=9)
    ax_a.grid(axis="y", linestyle="--", alpha=0.25)

    # b. event rate
    group_order = ["Low tertile", "Middle tertile", "High tertile"]
    plot_df = tertile_summary.set_index("risk_tertile").loc[group_order].reset_index()

    x = np.arange(len(plot_df))
    event_rates = plot_df["event_rate"].values * 100

    bars = ax_b.bar(x, event_rates, edgecolor="black", linewidth=0.6)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(["Low", "Middle", "High"])
    ax_b.set_ylabel("PCSM event rate (%)")
    ax_b.set_title("Observed event rate by risk tertile")
    ax_b.grid(axis="y", linestyle="--", alpha=0.25)

    for i, row in plot_df.iterrows():
        rate = row["event_rate"] * 100
        events = int(row["events"])
        n = int(row["n"])
        ax_b.text(i, rate + max(event_rates) * 0.04,
                  f"{rate:.1f}%\n{events}/{n}",
                  ha="center", va="bottom", fontsize=9)

    ax_b.set_ylim(0, max(event_rates) * 1.35)

    # c. Kaplan-Meier curves
    stat, p = multigroup_logrank(
        base_df["time"].values,
        base_df["status"].values,
        base_df["risk_tertile"].astype(str).values
    )

    for g in group_order:
        sub = base_df[base_df["risk_tertile"].astype(str) == g].copy()
        xx, yy = km_step_curve(
            sub["time"].values,
            sub["status"].values,
            time_divisor=time_divisor
        )
        label = g.replace(" tertile", "")
        ax_c.plot(xx, yy, linewidth=1.8, label=label)

    ax_c.set_xlabel(time_label)
    ax_c.set_ylabel("Cancer-specific survival")
    ax_c.set_title("Survival by predicted-risk tertile")
    ax_c.set_ylim(0.0, 1.03)
    ax_c.grid(axis="both", linestyle="--", alpha=0.25)
    ax_c.legend(frameon=False, loc="lower left")

    if np.isfinite(p):
        ax_c.text(
            0.98, 0.05,
            f"log-rank P = {p:.3g}",
            transform=ax_c.transAxes,
            ha="right", va="bottom",
            fontsize=9
        )

    for label, ax in zip(["a", "b", "c"], axes):
        ax.text(-0.12, 1.08, label, transform=ax.transAxes,
                fontsize=15, fontweight="bold", va="top", ha="left")

    plt.tight_layout()
    save_figure(fig, out_base)


def plot_supplementary_s2(quartile_summary, attr_order, out_base):
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.8))
    ax_high, ax_low = axes

    def plot_panel(ax, group_name, title):
        plot_df = quartile_summary[quartile_summary["risk_quartile"] == group_name].copy()

        plot_df["attribute"] = pd.Categorical(
            plot_df["attribute"],
            categories=attr_order,
            ordered=True
        )
        plot_df = plot_df.sort_values("attribute").copy()
        plot_df = plot_df.iloc[::-1]

        y = np.arange(len(plot_df))
        vals = plot_df["mean_delta_risk"].values.astype(float)
        labels = plot_df["attribute"].astype(str).tolist()

        colors = ["#D62728" if v > 0 else "#1F77B4" for v in vals]

        xerr = None
        if {"ci_low", "ci_high"}.issubset(plot_df.columns):
            lo = plot_df["ci_low"].values.astype(float)
            hi = plot_df["ci_high"].values.astype(float)
            if np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)):
                xerr = np.vstack([vals - lo, hi - vals])

        ax.barh(
            y, vals,
            xerr=xerr,
            color=colors,
            edgecolor="black",
            linewidth=0.5,
            error_kw={"elinewidth": 0.8, "capsize": 2, "ecolor": "black"}
        )

        ax.axvline(0, color="black", linewidth=1.0)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Mean Δ risk after attribute perturbation")
        ax.set_title(title)
        ax.grid(axis="x", linestyle="--", alpha=0.25)

        return np.nanmax(np.abs(np.r_[vals, plot_df["ci_low"].values, plot_df["ci_high"].values]))

    max1 = plot_panel(ax_high, "Q4 highest", "Highest quartile")
    max2 = plot_panel(ax_low, "Q1 lowest", "Lowest quartile")

    max_abs = max(max1, max2, 0.1)
    for ax in axes:
        ax.set_xlim(-max_abs * 1.18, max_abs * 1.18)

    for label, ax in zip(["a", "b"], axes):
        ax.text(-0.13, 1.07, label, transform=ax.transAxes,
                fontsize=15, fontweight="bold", va="top", ha="left")

    plt.tight_layout()
    save_figure(fig, out_base)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--perturb_path", type=str, required=True)
    parser.add_argument("--summary_path", type=str, default=None)
    parser.add_argument("--out_dir", type=str, required=True)

    # 如果 time 是月，默认除以 12，画成年；如果 time 已经是年，把它设成 1
    parser.add_argument("--time_divisor", type=float, default=12.0)
    parser.add_argument("--time_label", type=str, default="Follow-up time (years)")

    parser.add_argument("--n_boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    set_plot_style()
    ensure_dir(args.out_dir)

    pert_df = load_perturbation_table(args.perturb_path)
    base_df = make_baseline_df(pert_df)

    tertile_summary = summarize_risk_groups(base_df, "risk_tertile")
    quartile_summary_events = summarize_risk_groups(base_df, "risk_quartile")
    quartile_pert_summary = summarize_quartile_perturbation(
        pert_df=pert_df,
        base_df=base_df,
        n_boot=args.n_boot,
        seed=args.seed
    )

    attr_order = get_attribute_order(args.summary_path)

    # 保存统计表
    base_df.to_csv(os.path.join(args.out_dir, "patient_predicted_risk_groups.csv"), index=False)
    tertile_summary.to_csv(os.path.join(args.out_dir, "tertile_event_summary.csv"), index=False)
    quartile_summary_events.to_csv(os.path.join(args.out_dir, "quartile_event_summary.csv"), index=False)
    quartile_pert_summary.to_csv(os.path.join(args.out_dir, "quartile_perturbation_summary.csv"), index=False)

    # 画图
    plot_supplementary_s1(
        base_df=base_df,
        out_base=os.path.join(args.out_dir, "Supplementary_Figure_S1_risk_tertiles"),
        time_divisor=args.time_divisor,
        time_label=args.time_label
    )

    plot_supplementary_s2(
        quartile_summary=quartile_pert_summary,
        attr_order=attr_order,
        out_base=os.path.join(args.out_dir, "Supplementary_Figure_S2_quartile_sensitivity")
    )

    print("=" * 100)
    print("Saved supplementary figures and tables to:")
    print(args.out_dir)
    print("\nTertile event summary:")
    print(tertile_summary.to_string(index=False))
    print("\nQuartile event summary:")
    print(quartile_summary_events.to_string(index=False))
    print("=" * 100)


if __name__ == "__main__":
    main()