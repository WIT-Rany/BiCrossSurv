import os
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize


# =========================================================
# 1. 基础工具
# =========================================================
def read_table(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in [".xlsx", ".xls"]:
        return pd.read_excel(path)
    elif ext == ".csv":
        return pd.read_csv(path)
    elif ext == ".parquet":
        return pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported file format: {path}")


def normalize_id(x):
    if pd.isna(x):
        return ""
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, float):
        if float(x).is_integer():
            return str(int(x))
        return str(x).strip()
    s = str(x).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s


def safe_numeric(x):
    return pd.to_numeric(x, errors="coerce")


def find_col(df, candidates):
    cols_lower = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        cand_lower = str(cand).strip().lower()
        if cand_lower in cols_lower:
            return cols_lower[cand_lower]
    return None


def map_t_stage(x):
    if pd.isna(x):
        return np.nan
    s = str(x).strip().lower().replace(" ", "")
    if s in ["2", "2a", "2b", "2c"]:
        return 2.0
    if s in ["3", "3a", "3b", "3c"]:
        return 3.0
    if s in ["4", "4a", "4b"]:
        return 4.0
    if s.startswith("t2"):
        return 2.0
    if s.startswith("t3"):
        return 3.0
    if s.startswith("t4"):
        return 4.0
    return np.nan


def zscore_series(s):
    s = pd.Series(s, dtype=float)
    std = s.std()
    if std is None or std < 1e-12:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - s.mean()) / std


# =========================================================
# 2. 细胞特征分组
# =========================================================
def build_cell_groups(cell_cols):
    groups = {
        "Cell spatial/location": [],
        "Cell count/mask": [],
        "Cell shape/size": [],
        "Cell gray statistics": [],
        "Cell color/texture": [],
        "Cell other": [],
    }

    shape_keywords = [
        "area", "perimeter", "major", "minor", "ecc", "eccentricity",
        "circular", "circularity", "solidity", "extent", "diameter",
        "bbox", "compact", "round"
    ]
    color_keywords = [
        "rgb", "hsv", "lab", "texture", "entropy", "contrast",
        "energy", "homogeneity", "correlation"
    ]
    gray_keywords = ["gray", "intensity"]

    for col in cell_cols:
        c = col.lower()

        if c.startswith("x_") or c.startswith("y_"):
            groups["Cell spatial/location"].append(col)
        elif "n_cells" in c or "has_mask" in c:
            groups["Cell count/mask"].append(col)
        elif any(k in c for k in shape_keywords):
            groups["Cell shape/size"].append(col)
        elif any(k in c for k in gray_keywords):
            groups["Cell gray statistics"].append(col)
        elif any(k in c for k in color_keywords):
            groups["Cell color/texture"].append(col)
        else:
            groups["Cell other"].append(col)

    groups = {k: v for k, v in groups.items() if len(v) > 0}
    return groups


# =========================================================
# 3. 准备 display value（颜色映射用）
# =========================================================
def prepare_display_values(clinical_path, cell_feat_path):
    cli_df = read_table(clinical_path)
    cell_df = read_table(cell_feat_path)

    cli_df["ID"] = cli_df["ID"].map(normalize_id)
    cell_df["ID"] = cell_df["ID"].map(normalize_id)

    age_col = find_col(cli_df, ["Age", "年龄"])
    t_col = find_col(cli_df, ["T"])
    n_col = find_col(cli_df, ["N"])
    m_col = find_col(cli_df, ["M"])
    gleason_col = find_col(cli_df, ["Gleason"])

    cli_df["Age"] = safe_numeric(cli_df[age_col])
    cli_df["T"] = cli_df[t_col].map(map_t_stage)
    cli_df["N"] = safe_numeric(cli_df[n_col])
    cli_df["M"] = safe_numeric(cli_df[m_col])
    cli_df["Gleason"] = safe_numeric(cli_df[gleason_col])

    clinical_cols = ["Age", "T", "N", "M", "Gleason"]

    raw_cell_cols = [c for c in cell_df.columns if c != "ID"]
    cell_cols = []
    for c in raw_cell_cols:
        c_low = c.lower()
        if "case_id" in c_low:
            continue
        if c_low in {"id", "patient_id", "slide_id", "case_id"}:
            continue
        cell_cols.append(c)

    df = cli_df[["ID"] + clinical_cols].merge(cell_df[["ID"] + cell_cols], on="ID", how="inner")

    for col in clinical_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    keep_cell_cols = []
    for col in cell_cols:
        if df[col].isna().mean() <= 0.30:
            keep_cell_cols.append(col)
    cell_cols = keep_cell_cols

    for col in cell_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    cell_groups = build_cell_groups(cell_cols)

    display_df = pd.DataFrame(index=df.index)
    display_df["ID"] = df["ID"]

    # 临床变量：直接用原值再做 z-score，仅用于颜色显示
    for c in clinical_cols:
        display_df[c] = zscore_series(df[c])

    # 细胞组：组内特征先 z-score，再组均值
    for gname, cols in cell_groups.items():
        z_mat = []
        for c in cols:
            z_mat.append(zscore_series(df[c]))
        z_mat = np.vstack([s.values for s in z_mat]).T
        display_df[gname] = z_mat.mean(axis=1)

    return display_df


# =========================================================
# 4. beeswarm 偏移
# =========================================================
def beeswarm_offsets(x, bin_width=0.12, max_half_height=0.28):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return np.array([])

    xmin = np.min(x)
    bins = np.floor((x - xmin) / max(bin_width, 1e-6)).astype(int)

    yoff = np.zeros(len(x), dtype=float)
    for b in np.unique(bins):
        idx = np.where(bins == b)[0]
        n = len(idx)
        if n == 1:
            yoff[idx] = 0.0
            continue

        # 把同一 bin 内的点限制在固定高度范围内
        offsets = np.linspace(-max_half_height, max_half_height, n)

        # 按 x 排序后再赋值，尽量保持平滑
        order = np.argsort(x[idx], kind="mergesort")
        yoff[idx[order]] = offsets

    return yoff


# =========================================================
# 5. 主图
# =========================================================
def plot_perturbation_beeswarm(perturb_path, summary_path, display_value_path_df, out_base_path, max_display=None):
    pert_df = pd.read_csv(perturb_path)
    summary_df = pd.read_csv(summary_path)

    pert_df["ID"] = pert_df["ID"].map(normalize_id)
    display_value_path_df["ID"] = display_value_path_df["ID"].map(normalize_id)

    # 排序按全局 mean_abs_delta_risk
    summary_df = summary_df.sort_values("mean_abs_delta_risk", ascending=False)
    attrs = summary_df["attribute"].tolist()
    if max_display is not None:
        attrs = attrs[:max_display]

    merged = pert_df.merge(display_value_path_df, on="ID", how="left")

    fig, ax = plt.subplots(figsize=(9.0, 6.6))

    cmap = plt.cm.coolwarm
    global_vals = []
    for attr in attrs:
        if attr not in merged.columns:
            continue
        global_vals.extend(merged[attr].dropna().tolist())

    global_vals = np.asarray(global_vals, dtype=float)
    if len(global_vals) == 0:
        vmin, vmax = -1.0, 1.0
    else:
        q1, q99 = np.percentile(global_vals, [1, 99])
        vmin, vmax = float(q1), float(q99)
        if abs(vmax - vmin) < 1e-8:
            vmin, vmax = -1.0, 1.0

    norm = Normalize(vmin=vmin, vmax=vmax)

    for i, attr in enumerate(attrs):
        sub = merged[merged["attribute"] == attr].copy()
        if len(sub) == 0:
            continue

        x = sub["delta_risk"].values.astype(float)
        cval = sub[attr].values.astype(float)

        # 对大量重复值加一点极小的横向抖动，只用于显示，不改原始结果
        rng = np.random.default_rng(42)
        if len(np.unique(np.round(x, 6))) < max(5, int(0.15 * len(x))):
            x_plot = x + rng.normal(0, 0.015, size=len(x))
        else:
            x_plot = x

        y_center = len(attrs) - 1 - i
        y = y_center + beeswarm_offsets(x_plot, bin_width=0.12, max_half_height=0.26)

        ax.scatter(
            x_plot, y,
            c=cval,
            cmap=cmap,
            norm=norm,
            s=20,
            alpha=0.9,
            linewidths=0
        )

    ax.axvline(0, color="gray", linewidth=1.0)
    ax.set_yticks(np.arange(len(attrs)))
    ax.set_yticklabels(list(reversed(attrs)), fontsize=11)
    ax.set_xlabel("Δ risk after attribute perturbation", fontsize=12)
    ax.set_ylabel("")
    ax.set_title("Patient-level distribution of risk changes after attribute perturbation", fontsize=14, pad=10)

    ax.grid(axis="x", linestyle="--", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, pad=0.02)
    cbar.set_label("Feature value", fontsize=12)
    cbar.ax.set_title("High", fontsize=10, pad=6)
    cbar.ax.text(
        1.6, 0.0, "Low",
        transform=cbar.ax.transAxes,
        ha="left", va="center",
        fontsize=10
    )

    plt.tight_layout()
    plt.savefig(out_base_path + ".png", dpi=300, bbox_inches="tight")
    plt.savefig(out_base_path + ".pdf", bbox_inches="tight")
    plt.close()


# =========================================================
# 6. main
# =========================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clinical_path", type=str, required=True)
    parser.add_argument("--cell_feat_path", type=str, required=True)
    parser.add_argument("--perturb_path", type=str, required=True)
    parser.add_argument("--summary_path", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--max_display", type=int, default=None)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    display_df = prepare_display_values(
        clinical_path=args.clinical_path,
        cell_feat_path=args.cell_feat_path
    )

    out_base_path = os.path.join(args.out_dir, "attribute_perturbation_beeswarm")

    plot_perturbation_beeswarm(
        perturb_path=args.perturb_path,
        summary_path=args.summary_path,
        display_value_path_df=display_df,
        out_base_path=out_base_path,
        max_display=args.max_display
    )

    print("=" * 100)
    print(f"Saved beeswarm plot to: {out_base_path}.png / .pdf")
    print("=" * 100)


if __name__ == "__main__":
    main()