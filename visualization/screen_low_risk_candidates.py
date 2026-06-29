# -*- coding: utf-8 -*-
import os
import re
import argparse
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


CLINICAL_ATTRS = {"Age", "T", "N", "M", "Gleason"}


def normalize_id(x):
    if pd.isna(x):
        return np.nan
    x = str(x).strip()
    x = x.replace("_", "-")
    x = re.sub(r"\s+", "", x)
    return x


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def save_fig(fig, out_base):
    fig.savefig(out_base + ".png", bbox_inches="tight", dpi=300)
    fig.savefig(out_base + ".pdf", bbox_inches="tight")
    plt.close(fig)


def set_plot_style():
    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 16,
        "axes.labelsize": 13,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def parse_t_stage(x):
    if pd.isna(x):
        return np.nan
    s = str(x).strip().upper()
    m = re.search(r"T?([0-4])", s)
    if m:
        return float(m.group(1))
    try:
        return float(s)
    except Exception:
        return np.nan


def read_clinical_table(clinical_path):
    ext = os.path.splitext(clinical_path)[1].lower()
    if ext in [".xlsx", ".xls"]:
        df = pd.read_excel(clinical_path)
    else:
        df = pd.read_csv(clinical_path)

    df["ID"] = df["ID"].map(normalize_id)

    # 尝试统一 T
    if "T" in df.columns:
        df["T_num"] = df["T"].map(parse_t_stage)
    else:
        df["T_num"] = np.nan

    keep_cols = ["ID"]
    for c in ["time", "status", "Age", "N", "M", "Gleason", "Gleason(+)", "T", "T_num"]:
        if c in df.columns:
            keep_cols.append(c)

    return df[keep_cols].copy()


def read_perturbation_table(perturb_path):
    df = pd.read_csv(perturb_path)
    req = {"ID", "attribute", "delta_risk"}
    if not req.issubset(df.columns):
        raise ValueError(f"Perturbation file must contain columns: {req}")

    df["ID"] = df["ID"].map(normalize_id)
    df["attribute"] = df["attribute"].astype(str)
    df["delta_risk"] = pd.to_numeric(df["delta_risk"], errors="coerce")
    df = df.dropna(subset=["ID", "attribute", "delta_risk"]).copy()
    df["abs_delta_risk"] = df["delta_risk"].abs()
    return df


def summarize_case(case_df, case_id, threshold=0.05):
    case_df = case_df.sort_values("abs_delta_risk", ascending=False).reset_index(drop=True)

    if len(case_df) == 0:
        return {
            "ID": case_id,
            "gleason_abs": np.nan,
            "top1_attr": None,
            "top1_abs": np.nan,
            "top3_mean_abs": np.nan,
            "n_nonzero_over_threshold": 0,
            "top5_has_clinical": 0,
            "top5_has_cell": 0,
            "top5_has_both_modalities": 0,
        }

    top5 = case_df.head(5)
    top3 = case_df.head(3)

    top5_attrs = top5["attribute"].tolist()
    has_clinical = any(a in CLINICAL_ATTRS for a in top5_attrs)
    has_cell = any(a not in CLINICAL_ATTRS for a in top5_attrs)

    gleason_row = case_df[case_df["attribute"] == "Gleason"]
    gleason_abs = float(gleason_row["abs_delta_risk"].iloc[0]) if len(gleason_row) > 0 else 0.0

    return {
        "ID": case_id,
        "gleason_abs": gleason_abs,
        "top1_attr": case_df.iloc[0]["attribute"],
        "top1_abs": float(case_df.iloc[0]["abs_delta_risk"]),
        "top3_mean_abs": float(top3["abs_delta_risk"].mean()),
        "n_nonzero_over_threshold": int((case_df["abs_delta_risk"] > threshold).sum()),
        "top5_has_clinical": int(has_clinical),
        "top5_has_cell": int(has_cell),
        "top5_has_both_modalities": int(has_clinical and has_cell),
    }


def plot_case_contribution(case_df, case_id, out_base, title_prefix="Low-risk candidate", shared_xlim=None):
    case_df = case_df.sort_values("abs_delta_risk", ascending=False).copy()

    vals = case_df["delta_risk"].values
    attrs = case_df["attribute"].tolist()
    colors = ["#2C7FB8" if v < 0 else "#D62728" for v in vals]

    fig, ax = plt.subplots(figsize=(9.2, 6.4))
    bars = ax.barh(attrs, vals, color=colors, edgecolor="black", linewidth=0.6)
    ax.axvline(0, color="black", linewidth=1.2)

    if shared_xlim is None:
        max_abs = max(np.max(np.abs(vals)), 0.2)
        xlim = max_abs * 1.20
    else:
        xlim = shared_xlim
    ax.set_xlim(-xlim, xlim)

    for bar, val in zip(bars, vals):
        x = bar.get_width()
        y = bar.get_y() + bar.get_height() / 2
        if val >= 0:
            ax.text(x + xlim * 0.02, y, f"{val:.3f}", va="center", ha="left", fontsize=10)
        else:
            ax.text(x - xlim * 0.02, y, f"{val:.3f}", va="center", ha="right", fontsize=10)

    ax.set_xlabel("Δ risk after attribute perturbation")
    ax.set_ylabel("")
    ax.set_title(f"{title_prefix}: {case_id}", pad=10)
    ax.grid(axis="x", linestyle="--", alpha=0.25)
    ax.invert_yaxis()

    fig.tight_layout()
    save_fig(fig, out_base)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clinical_path", type=str, required=True)
    parser.add_argument("--perturb_path", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--min_followup", type=float, default=1000.0)
    parser.add_argument("--max_gleason", type=float, default=None)
    parser.add_argument("--threshold", type=float, default=0.05)
    parser.add_argument("--top_k", type=int, default=8)
    args = parser.parse_args()

    set_plot_style()
    ensure_dir(args.out_dir)

    cli_df = read_clinical_table(args.clinical_path)
    pert_df = read_perturbation_table(args.perturb_path)

    # 先筛低风险 / 删失病例
    low_df = cli_df.copy()
    if "status" in low_df.columns:
        low_df = low_df[low_df["status"] == 0].copy()
    if "time" in low_df.columns:
        low_df = low_df[low_df["time"] >= args.min_followup].copy()
    if args.max_gleason is not None and "Gleason" in low_df.columns:
        low_df = low_df[pd.to_numeric(low_df["Gleason"], errors="coerce") <= args.max_gleason].copy()

    candidate_ids = sorted(low_df["ID"].dropna().unique().tolist())

    summary_rows = []
    for cid in candidate_ids:
        sub = pert_df[pert_df["ID"] == cid].copy()
        if len(sub) == 0:
            continue

        stat = summarize_case(sub, cid, threshold=args.threshold)

        row = low_df[low_df["ID"] == cid].iloc[0].to_dict()
        merged = {
            "ID": cid,
            "time": row.get("time", np.nan),
            "status": row.get("status", np.nan),
            "Age": row.get("Age", np.nan),
            "T": row.get("T", np.nan),
            "N": row.get("N", np.nan),
            "M": row.get("M", np.nan),
            "Gleason(+)": row.get("Gleason(+)", np.nan),
            "Gleason": row.get("Gleason", np.nan),
            "T_num": row.get("T_num", np.nan),
            **stat
        }

        # 一个更偏“正文友好”的综合分数：
        # 长随访 + Gleason 非零 + top5 同时有 clinical/cell + 整体扰动别太弱
        followup_bonus = 0.001 * float(merged["time"]) if pd.notna(merged["time"]) else 0.0
        merged["screen_score"] = (
            2.0 * float(merged["gleason_abs"])
            + 1.0 * float(merged["top3_mean_abs"])
            + 0.5 * int(merged["top5_has_both_modalities"])
            + 0.05 * int(merged["n_nonzero_over_threshold"])
            + followup_bonus
        )

        summary_rows.append(merged)

    summary_df = pd.DataFrame(summary_rows)

    if len(summary_df) == 0:
        print("No low-risk candidates found under current filters.")
        return

    # 更偏好：Gleason 非零、clinical+cell 都有、follow-up 长
    summary_df = summary_df.sort_values(
        ["top5_has_both_modalities", "gleason_abs", "screen_score", "time"],
        ascending=[False, False, False, False]
    ).reset_index(drop=True)

    summary_path = os.path.join(args.out_dir, "low_risk_candidate_screening_summary.csv")
    summary_df.to_csv(summary_path, index=False)

    # 取前 top_k 个画图
    selected = summary_df.head(args.top_k).copy()
    selected_path = os.path.join(args.out_dir, "low_risk_top_candidates.csv")
    selected.to_csv(selected_path, index=False)

    # 统一横轴范围
    all_abs = []
    for cid in selected["ID"].tolist():
        sub = pert_df[pert_df["ID"] == cid]
        all_abs.extend(sub["delta_risk"].abs().tolist())
    shared_xlim = max(max(all_abs) * 1.20, 0.2) if len(all_abs) > 0 else 1.0

    plot_dir = os.path.join(args.out_dir, "candidate_plots")
    ensure_dir(plot_dir)

    for cid in selected["ID"].tolist():
        sub = pert_df[pert_df["ID"] == cid].copy()
        plot_case_contribution(
            case_df=sub,
            case_id=cid,
            out_base=os.path.join(plot_dir, f"{cid}_low_risk_candidate"),
            title_prefix="Low-risk candidate",
            shared_xlim=shared_xlim
        )

    print("=" * 100)
    print(f"Saved summary to:\n{summary_path}")
    print(f"Saved top candidates to:\n{selected_path}")
    print(f"Saved candidate plots to:\n{plot_dir}")
    print("\nTop low-risk candidates:")
    print(selected[[
        "ID", "time", "Age", "T", "N", "M", "Gleason", "gleason_abs",
        "top1_attr", "top3_mean_abs", "top5_has_both_modalities", "screen_score"
    ]].to_string(index=False))
    print("=" * 100)


if __name__ == "__main__":
    main()