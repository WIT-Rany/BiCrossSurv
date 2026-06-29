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


def load_perturbation_csv(path):
    df = pd.read_csv(path)
    required = {"ID", "attribute", "delta_risk"}
    if not required.issubset(df.columns):
        raise ValueError(f"perturbation csv must contain columns: {required}")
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
            "screen_score": np.nan,
        }

    top5 = case_df.head(5)
    top3 = case_df.head(3)

    top5_attrs = top5["attribute"].tolist()
    has_clinical = any(a in CLINICAL_ATTRS for a in top5_attrs)
    has_cell = any(a not in CLINICAL_ATTRS for a in top5_attrs)

    gleason_row = case_df[case_df["attribute"] == "Gleason"]
    gleason_abs = float(gleason_row["abs_delta_risk"].iloc[0]) if len(gleason_row) > 0 else 0.0

    top1_attr = case_df.iloc[0]["attribute"]
    top1_abs = float(case_df.iloc[0]["abs_delta_risk"])
    top3_mean_abs = float(top3["abs_delta_risk"].mean())
    n_nonzero = int((case_df["abs_delta_risk"] > threshold).sum())

    # 涓€涓畝鍗曞疄鐢ㄧ殑姝ｆ枃绛涢€夊垎鏁?    # 閲嶇偣濂栧姳锛欸leason 闈為浂銆乼op5 鍚屾椂鏈?clinical + cell銆佹暣浣撹础鐚埆澶█鐤?    score = (
        2.0 * gleason_abs
        + 1.0 * top3_mean_abs
        + 0.5 * int(has_clinical and has_cell)
        + 0.05 * n_nonzero
    )

    return {
        "ID": case_id,
        "gleason_abs": gleason_abs,
        "top1_attr": top1_attr,
        "top1_abs": top1_abs,
        "top3_mean_abs": top3_mean_abs,
        "n_nonzero_over_threshold": n_nonzero,
        "top5_has_clinical": int(has_clinical),
        "top5_has_cell": int(has_cell),
        "top5_has_both_modalities": int(has_clinical and has_cell),
        "screen_score": score,
    }


def plot_case_contribution(case_df, case_id, out_base, title_prefix="Candidate case", shared_xlim=None):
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

    ax.set_xlabel("螖 risk after attribute perturbation")
    ax.set_ylabel("")
    ax.set_title(f"{title_prefix}: {case_id}", pad=10)
    ax.grid(axis="x", linestyle="--", alpha=0.25)
    ax.invert_yaxis()

    fig.tight_layout()
    save_fig(fig, out_base)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--perturb_path", type=str, required=True,
                        help="attribute_perturbation_all_patients.csv")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--candidate_ids", nargs="+", required=True,
                        help="Example: P001 P002 P003 P004")
    parser.add_argument("--threshold", type=float, default=0.05,
                        help="Threshold for counting non-zero contributions")
    parser.add_argument("--title_prefix", type=str, default="Candidate case")
    args = parser.parse_args()

    set_plot_style()
    ensure_dir(args.out_dir)

    pert_df = load_perturbation_csv(args.perturb_path)
    candidate_ids = [normalize_id(x) for x in args.candidate_ids]

    # 鍏堢畻缁熶竴妯酱鑼冨洿锛屾柟渚跨梾渚嬪浘鐩存帴姣旇緝
    all_vals = []
    for cid in candidate_ids:
        sub = pert_df[pert_df["ID"] == cid]
        if len(sub) > 0:
            all_vals.extend(sub["delta_risk"].abs().tolist())
    shared_xlim = max(max(all_vals) * 1.20, 0.2) if len(all_vals) > 0 else 1.0

    summary_rows = []

    for cid in candidate_ids:
        sub = pert_df[pert_df["ID"] == cid].copy()
        if len(sub) == 0:
            warnings.warn(f"No rows found for case: {cid}")
            continue

        row = summarize_case(sub, cid, threshold=args.threshold)
        summary_rows.append(row)

        plot_case_contribution(
            case_df=sub,
            case_id=cid,
            out_base=os.path.join(args.out_dir, f"{cid}_candidate_contribution"),
            title_prefix=args.title_prefix,
            shared_xlim=shared_xlim
        )

    summary_df = pd.DataFrame(summary_rows)
    if len(summary_df) > 0:
        summary_df = summary_df.sort_values(
            ["screen_score", "gleason_abs", "top3_mean_abs"],
            ascending=False
        ).reset_index(drop=True)

    summary_csv = os.path.join(args.out_dir, "candidate_case_screening_summary.csv")
    summary_df.to_csv(summary_csv, index=False)

    print("=" * 100)
    print("Saved candidate plots to:")
    print(args.out_dir)
    print(f"Saved summary table to:\n{summary_csv}")
    if len(summary_df) > 0:
        print("\nTop candidates:")
        print(summary_df.to_string(index=False))
    print("=" * 100)


if __name__ == "__main__":
    main()
