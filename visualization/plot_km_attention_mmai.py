# -*- coding: utf-8 -*-

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test

ROOT_CODE = "."

# 瀹氫箟涓変釜妯″瀷鐨勭粨鏋滆矾寰?MODELS = {
    "Clinical-pathology attention": os.path.join(
        ROOT_CODE,
        "outcome/runs_mmap_dualpath_v2_fullbag_attention_path_ablation/clinical_pathology/oof_predictions_all_folds.csv"
    ),
    "Cell-pathology attention": os.path.join(
        ROOT_CODE,
        "outcome/runs_mmap_dualpath_v2_fullbag_attention_path_ablation/cell_pathology/oof_predictions_all_folds.csv"
    ),
    "MMAI-inspired": os.path.join(
        ROOT_CODE,
        "outcome/runs_external_survival_baselines_5fold/mmai_inspired/oof_predictions_all_folds.csv"
    ),
}

SAVE_DIR = os.path.join(
    ROOT_CODE,
    "outcome/km_attention_path_and_mmai"
)
os.makedirs(SAVE_DIR, exist_ok=True)


def find_col(df, candidates):
    lower = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in lower:
            return lower[c.lower()]
    return None


def load_oof(fp):
    if not os.path.exists(fp):
        raise FileNotFoundError(f"鎵句笉鍒版枃浠? {fp}")

    df = pd.read_csv(fp)

    id_col = find_col(df, ["ID", "patient_id", "case_id"])
    time_col = find_col(df, ["time", "survival_time", "OS.time"])
    event_col = find_col(df, ["status", "event", "OS"])
    risk_col = find_col(df, ["risk", "risk_score", "pred", "prediction"])

    if time_col is None or event_col is None or risk_col is None:
        raise ValueError(
            f"Cannot find required columns in {fp}. Current columns: {df.columns.tolist()}"
        )

    keep_cols = [time_col, event_col, risk_col]
    rename_map = {
        time_col: "time",
        event_col: "status",
        risk_col: "risk",
    }

    if id_col is not None:
        keep_cols = [id_col] + keep_cols
        rename_map[id_col] = "ID"

    out = df[keep_cols].copy()
    out = out.rename(columns=rename_map)

    out["time"] = pd.to_numeric(out["time"], errors="coerce")
    out["status"] = pd.to_numeric(out["status"], errors="coerce")
    out["risk"] = pd.to_numeric(out["risk"], errors="coerce")

    out = out.dropna(subset=["time", "status", "risk"]).reset_index(drop=True)

    # 濡傛灉time鏈€澶у€煎ぇ浜?0锛岄粯璁ゅ崟浣嶆槸鈥滃ぉ鈥濓紝鑷姩杞垚骞?    if out["time"].max() > 20:
        out["time_years"] = out["time"] / 365.0
    else:
        out["time_years"] = out["time"]

    cutoff = out["risk"].median()
    out["risk_group"] = np.where(out["risk"] >= cutoff, "High risk", "Low risk")

    return out, cutoff


def format_p(p):
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.4f}"


def plot_single_km(ax, df, title):
    high = df[df["risk_group"] == "High risk"]
    low = df[df["risk_group"] == "Low risk"]

    kmf_high = KaplanMeierFitter()
    kmf_low = KaplanMeierFitter()

    kmf_high.fit(
        durations=high["time_years"],
        event_observed=high["status"],
        label="High risk"
    )
    kmf_low.fit(
        durations=low["time_years"],
        event_observed=low["status"],
        label="Low risk"
    )

    kmf_high.plot_survival_function(
        ax=ax,
        ci_show=False,
        linewidth=2.0,
        color="#E64B35"
    )
    kmf_low.plot_survival_function(
        ax=ax,
        ci_show=False,
        linewidth=2.0,
        color="#4DBBD5"
    )

    lr = logrank_test(
        high["time_years"],
        low["time_years"],
        event_observed_A=high["status"],
        event_observed_B=low["status"],
    )
    p = float(lr.p_value)

    ax.set_title(f"{title}\n{format_p(p)}", fontsize=11)
    ax.set_xlabel("Time (years)", fontsize=10)
    ax.set_ylabel("Survival probability", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.legend(frameon=False, fontsize=9)

    ax.set_ylim(0.35, 1.02)

    return {
        "model": title,
        "n": len(df),
        "events": int(df["status"].sum()),
        "cutoff": float(df["risk"].median()),
        "n_high": len(high),
        "events_high": int(high["status"].sum()),
        "n_low": len(low),
        "events_low": int(low["status"].sum()),
        "logrank_p": p,
    }


def main():
    summary_rows = []

    # 1. 缁樺埗涓夎仈鍥?    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    for ax, (model_name, fp) in zip(axes, MODELS.items()):
        print("\n" + "=" * 80)
        print(f"Processing: {model_name}")
        print(f"Path: {fp}")

        df, cutoff = load_oof(fp)
        print(f"n = {len(df)}, events = {int(df['status'].sum())}")
        print(f"Risk median cutoff = {cutoff:.4f}")
        print(f"Time (years): min={df['time_years'].min():.2f}, median={df['time_years'].median():.2f}, max={df['time_years'].max():.2f}")

        # 鍦ㄤ笁鑱斿浘瀵瑰簲鐨?ax 涓婄敾鍥?        row = plot_single_km(ax, df, model_name)
        summary_rows.append(row)

        # 2. 椤轰究鍗曠嫭淇濆瓨姣忓紶鍥?(渚涜鏂囩伒娲绘帓鐗?
        fig_single, ax_single = plt.subplots(figsize=(5.2, 4.6))
        plot_single_km(ax_single, df, model_name)
        fig_single.tight_layout()
        safe_name = model_name.replace(' ', '_').replace('鈥?, '-')
        
        fig_single.savefig(os.path.join(SAVE_DIR, f"KM_{safe_name}.png"), dpi=600, bbox_inches="tight")
        fig_single.savefig(os.path.join(SAVE_DIR, f"KM_{safe_name}.pdf"), bbox_inches="tight")
        plt.close(fig_single)

    fig.tight_layout()

    # 淇濆瓨涓夎仈鍥?    out_png = os.path.join(SAVE_DIR, "KM_attention_path_and_mmai_3panel.png")
    out_pdf = os.path.join(SAVE_DIR, "KM_attention_path_and_mmai_3panel.pdf")
    fig.savefig(out_png, dpi=600, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

    # 淇濆瓨缁熻淇℃伅琛?    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(SAVE_DIR, "KM_attention_path_and_mmai_summary.csv")
    summary_df.to_csv(summary_path, index=False)

    print("\n" + "=" * 80)
    print("ALL DONE! Results saved to:")
    print(f"- {SAVE_DIR}")
    print("\nSummary Table:")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
