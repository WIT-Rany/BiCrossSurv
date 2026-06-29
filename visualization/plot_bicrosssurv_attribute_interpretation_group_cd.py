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

from matplotlib.colors import Normalize
from matplotlib.patches import Patch

IMAGE_MODALITY_ATTR = "Image modality"
DEFAULT_HIGH_CASE_ID = "P005"
DEFAULT_LOW_CASE_ID = "P007"
CASE_FILTER_THRESHOLD = 0.03
CASE_MIN_ITEMS = 8
CASE_MAX_ITEMS = 10


# =========================================================
# 0. Matplotlib global style
# =========================================================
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


# =========================================================
# 1. Basic utilities
# =========================================================
def normalize_id(x):
    if pd.isna(x):
        return np.nan
    x = str(x).strip()
    x = x.replace("_", "-")
    x = re.sub(r"\s+", "", x)
    return x


def safe_read_table(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in [".xlsx", ".xls"]:
        return pd.read_excel(path)
    elif ext in [".csv", ".txt"]:
        return pd.read_csv(path)
    elif ext == ".parquet":
        return pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported file format: {path}")


def sanitize_col(col):
    col = str(col).strip().lower()
    col = col.replace("锛?, "(").replace("锛?, ")")
    col = re.sub(r"[^a-z0-9]+", "", col)
    return col


def find_id_column(df):
    direct_candidates = [
        "ID", "id", "patient_id", "Patient_ID", "case_id", "Case_ID",
        "sample_id", "Sample_ID"
    ]
    for c in direct_candidates:
        if c in df.columns:
            return c

    sanitized_map = {sanitize_col(c): c for c in df.columns}
    for key in ["id", "patientid", "caseid", "sampleid"]:
        if key in sanitized_map:
            return sanitized_map[key]

    raise ValueError("Cannot find patient ID column.")


def find_best_matching_column(df, alias_list):
    sanitized_to_raw = {sanitize_col(c): c for c in df.columns}

    for alias in alias_list:
        alias_s = sanitize_col(alias)
        if alias_s in sanitized_to_raw:
            return sanitized_to_raw[alias_s]

    for c in df.columns:
        sc = sanitize_col(c)
        for alias in alias_list:
            if sanitize_col(alias) in sc:
                return c
    return None


def zscore_series(s):
    s = pd.to_numeric(s, errors="coerce")
    mean = s.mean()
    std = s.std()
    if pd.isna(std) or std < 1e-12:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - mean) / std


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


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def save_figure(fig, out_base_path):
    fig.savefig(out_base_path + ".png", bbox_inches="tight")
    fig.savefig(out_base_path + ".pdf", bbox_inches="tight")
    plt.close(fig)


def format_case_series(sub_df, threshold=CASE_FILTER_THRESHOLD, min_items=CASE_MIN_ITEMS, max_items=CASE_MAX_ITEMS):
    """
    Keep all attributes, including zero-valued perturbations.

    The previous version filtered out small values to make panels c/d cleaner.
    For the final manuscript figure, we keep zeros so that every attribute group
    is shown consistently across individual cases.
    """
    sub_df = sub_df.copy()
    sub_df["delta_risk"] = pd.to_numeric(sub_df["delta_risk"], errors="coerce")
    sub_df["abs_delta_risk"] = np.abs(sub_df["delta_risk"])
    sub_df = sub_df.dropna(subset=["delta_risk"])

    if len(sub_df) == 0:
        return sub_df

    # Sort by actual delta so negative values appear on top and positive values below.
    # This preserves 0.000 rows instead of dropping them.
    sub_df = sub_df.sort_values("delta_risk", ascending=True).reset_index(drop=True)
    return sub_df


# =========================================================
# 2. Clinical display values
# =========================================================
def load_clinical_display_values(clinical_path):
    df = safe_read_table(clinical_path).copy()
    id_col = find_id_column(df)
    df["ID"] = df[id_col].map(normalize_id)

    alias_dict = {
        "Age": ["age", "patientage"],
        "T": ["t", "tstage", "pt", "patht", "clinicalt"],
        "N": ["n", "nstage", "pn", "pathn", "clinicaln"],
        "M": ["m", "mstage", "pm", "pathm", "clinicalm"],
        "Gleason": ["gleason", "gleasonscore", "gg", "gradegroup", "gleasongrade"]
    }

    out = pd.DataFrame({"ID": df["ID"]})

    col = find_best_matching_column(df, alias_dict["Age"])
    if col is not None:
        out["Age"] = pd.to_numeric(df[col], errors="coerce")
    else:
        out["Age"] = np.nan
        warnings.warn("Cannot find Age in clinical file.")

    col = find_best_matching_column(df, alias_dict["T"])
    if col is not None:
        out["T"] = df[col].map(parse_t_stage)
    else:
        out["T"] = np.nan
        warnings.warn("Cannot find T in clinical file.")

    col = find_best_matching_column(df, alias_dict["N"])
    if col is not None:
        out["N"] = pd.to_numeric(df[col], errors="coerce")
    else:
        out["N"] = np.nan
        warnings.warn("Cannot find N in clinical file.")

    col = find_best_matching_column(df, alias_dict["M"])
    if col is not None:
        out["M"] = pd.to_numeric(df[col], errors="coerce")
    else:
        out["M"] = np.nan
        warnings.warn("Cannot find M in clinical file.")

    col = find_best_matching_column(df, alias_dict["Gleason"])
    if col is not None:
        out["Gleason"] = pd.to_numeric(df[col], errors="coerce")
    else:
        out["Gleason"] = np.nan
        warnings.warn("Cannot find Gleason in clinical file.")

    for c in ["Age", "T", "N", "M", "Gleason"]:
        out[c] = zscore_series(out[c])

    return out


# =========================================================
# 3. Cell feature groups
# =========================================================
CELL_GROUP_ORDER = [
    "Cell color/texture",
    "Cell spatial/location",
    "Cell shape/size",
    "Cell gray statistics",
    "Cell count/mask",
]


def classify_cell_feature(col_name):
    s = sanitize_col(col_name)

    if s in ["id", "patientid", "caseid", "sampleid", "time", "status", "event", "fold", "risk"]:
        return None

    if any(k in s for k in [
        "count", "num", "number", "ncell", "ncells", "mask",
        "npatch", "patchcount", "validmask", "cellposecount"
    ]):
        return "Cell count/mask"

    if any(k in s for k in [
        "centroid", "location", "spatial", "coord", "distance",
        "dist", "neighbor", "nearest", "density", "radius", "position"
    ]):
        return "Cell spatial/location"

    if s.startswith("x") or s.startswith("y"):
        return "Cell spatial/location"

    if any(k in s for k in [
        "area", "perimeter", "major", "minor", "axis", "eccentricity",
        "extent", "solidity", "equivalent", "diameter", "round", "circular",
        "shape", "size", "aspect", "elongation", "compactness"
    ]):
        return "Cell shape/size"

    if any(k in s for k in [
        "texture", "haralick", "contrast", "correlation", "energy",
        "homogeneity", "dissimilarity", "asm", "entropy", "lbp", "glcm",
        "rgb", "hsv", "color", "hue", "saturation", "value",
        "hematoxylin", "eosin", "stain"
    ]):
        return "Cell color/texture"

    if any(k in s for k in [
        "gray", "grey", "intensity", "mean", "std", "median",
        "min", "max", "skew", "kurt", "var"
    ]):
        return "Cell gray statistics"

    # Features that cannot be assigned to the five predefined morphology groups
    # are excluded from the display-level grouping, so the figure remains
    # consistent with the manuscript feature taxonomy.
    return None


def load_cell_group_display_values(cell_feat_path):
    df = safe_read_table(cell_feat_path).copy()
    id_col = find_id_column(df)
    df["ID"] = df[id_col].map(normalize_id)

    numeric_cols = []
    for c in df.columns:
        if c == id_col or c == "ID":
            continue

        if pd.api.types.is_numeric_dtype(df[c]):
            numeric_cols.append(c)
        else:
            tmp = pd.to_numeric(df[c], errors="coerce")
            if tmp.notna().sum() > 0:
                df[c] = tmp
                numeric_cols.append(c)

    group_to_cols = {g: [] for g in CELL_GROUP_ORDER}
    for c in numeric_cols:
        g = classify_cell_feature(c)
        if g is not None:
            group_to_cols[g].append(c)

    out = pd.DataFrame({"ID": df["ID"]})

    for g in CELL_GROUP_ORDER:
        cols = group_to_cols[g]
        if len(cols) == 0:
            out[g] = np.nan
            warnings.warn(f"No columns assigned to group: {g}")
            continue

        zmat = []
        for c in cols:
            zmat.append(zscore_series(df[c]).values)
        zmat = np.vstack(zmat).T
        out[g] = np.nanmean(zmat, axis=1)

    return out


# =========================================================
# 4. Read perturbation outputs
# =========================================================
def load_perturbation_outputs(perturb_path, summary_path):
    pert_df = pd.read_csv(perturb_path)
    summary_df = pd.read_csv(summary_path)

    required_pert_cols = {"ID", "attribute", "delta_risk"}
    required_sum_cols = {"attribute", "mean_abs_delta_risk"}

    if not required_pert_cols.issubset(set(pert_df.columns)):
        raise ValueError(f"Perturbation file must contain columns: {required_pert_cols}")
    if not required_sum_cols.issubset(set(summary_df.columns)):
        raise ValueError(f"Summary file must contain columns: {required_sum_cols}")

    pert_df["ID"] = pert_df["ID"].map(normalize_id)
    pert_df["attribute"] = pert_df["attribute"].astype(str)

    if "abs_delta_risk" not in pert_df.columns:
        pert_df["abs_delta_risk"] = np.abs(pd.to_numeric(pert_df["delta_risk"], errors="coerce"))

    summary_df["attribute"] = summary_df["attribute"].astype(str)
    summary_df["mean_abs_delta_risk"] = pd.to_numeric(summary_df["mean_abs_delta_risk"], errors="coerce")

    # --------------------------------------------------
    # Manuscript-consistent attribute set
    # --------------------------------------------------
    # The manuscript defines five cell morphology groups:
    # color/texture, spatial/location, shape/size, gray statistics,
    # and count/mask. Therefore, any legacy "Cell other" rows in the
    # perturbation CSV files are excluded at plotting time.
    valid_attrs = [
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

    pert_df = pert_df[pert_df["attribute"].isin(valid_attrs)].copy()
    summary_df = summary_df[summary_df["attribute"].isin(valid_attrs)].copy()

    # Keep a stable display order for panels b/c/d; panel a still sorts by value.
    attr_order = {a: i for i, a in enumerate(valid_attrs)}
    pert_df["attr_order"] = pert_df["attribute"].map(attr_order)
    pert_df = pert_df.sort_values(["ID", "attr_order"]).drop(columns=["attr_order"])
    summary_df["attr_order"] = summary_df["attribute"].map(attr_order)
    summary_df = summary_df.sort_values("attr_order").drop(columns=["attr_order"])

    return pert_df, summary_df


def resolve_case_ids(selected_cases_path=None, high_case_id=None, low_case_id=None):
    high_id = normalize_id(high_case_id) if high_case_id is not None else None
    low_id = normalize_id(low_case_id) if low_case_id is not None else None

    if selected_cases_path is not None and (high_id is None or low_id is None):
        sel = pd.read_csv(selected_cases_path)
        if "ID" not in sel.columns or "case_type" not in sel.columns:
            raise ValueError("selected_cases_path must contain columns: case_type, ID")
        sel["ID"] = sel["ID"].map(normalize_id)

        if high_id is None:
            tmp = sel[sel["case_type"].astype(str).str.contains("high", case=False, na=False)]
            if len(tmp) > 0:
                high_id = tmp.iloc[0]["ID"]

        if low_id is None:
            tmp = sel[sel["case_type"].astype(str).str.contains("low", case=False, na=False)]
            if len(tmp) > 0:
                low_id = tmp.iloc[0]["ID"]

    if high_id is None:
        high_id = DEFAULT_HIGH_CASE_ID
    if low_id is None:
        low_id = DEFAULT_LOW_CASE_ID

    return high_id, low_id


# =========================================================
# 5. Plot functions
# =========================================================
def plot_global_importance(summary_df, out_base_path):
    clinical_set = {"Age", "T", "N", "M", "Gleason"}
    plot_df = summary_df.copy().sort_values("mean_abs_delta_risk", ascending=True)

    colors = []
    for x in plot_df["attribute"]:
        if x == IMAGE_MODALITY_ATTR:
            colors.append("#2CA02C")
        elif x in clinical_set:
            colors.append("#4C78A8")
        else:
            colors.append("#F58518")

    fig, ax = plt.subplots(figsize=(9.8, 6.8))
    bars = ax.barh(
        plot_df["attribute"],
        plot_df["mean_abs_delta_risk"],
        color=colors,
        edgecolor="black",
        linewidth=0.6
    )

    for bar, val in zip(bars, plot_df["mean_abs_delta_risk"]):
        ax.text(
            bar.get_width() + 0.006,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center",
            ha="left",
            fontsize=10
        )

    ax.set_xlabel("Mean |螖 risk| after attribute perturbation")
    ax.set_ylabel("")
    ax.set_title(
        "Global contribution of image, clinical variables\nand cell morphology groups",
        fontsize=14,
        pad=14,
    )
    ax.grid(axis="x", linestyle="--", alpha=0.25)

    legend_handles = [
        Patch(facecolor="#2CA02C", edgecolor="black", label="Image modality"),
        Patch(facecolor="#4C78A8", edgecolor="black", label="Clinical variables"),
        Patch(facecolor="#F58518", edgecolor="black", label="Cell morphology groups")
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=False)

    fig.subplots_adjust(top=0.90, wspace=0.30, hspace=0.34)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    save_figure(fig, out_base_path)


def plot_case_contribution(pert_df, case_id, out_base_path, title_prefix="Case", shared_xlim=None):
    sub = pert_df[pert_df["ID"] == normalize_id(case_id)].copy()
    if len(sub) == 0:
        warnings.warn(f"No perturbation rows found for case: {case_id}")
        return

    sub = format_case_series(sub)
    vals = sub["delta_risk"].values.astype(float)
    attrs = sub["attribute"].tolist()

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

    fig.subplots_adjust(top=0.90, wspace=0.30, hspace=0.34)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    save_figure(fig, out_base_path)


def plot_summary_like_distribution(pert_df, summary_df, display_df, out_base_path, max_display=None):
    summary_df = summary_df.copy().sort_values("mean_abs_delta_risk", ascending=False)
    attrs = summary_df["attribute"].tolist()
    if max_display is not None:
        attrs = attrs[:max_display]

    merged = pert_df.merge(display_df, on="ID", how="left")

    all_color_vals = []
    for attr in attrs:
        if attr in merged.columns:
            vals = pd.to_numeric(merged[attr], errors="coerce").dropna().values.astype(float)
            if len(vals) > 0:
                all_color_vals.extend(vals.tolist())

    all_color_vals = np.asarray(all_color_vals, dtype=float)
    if len(all_color_vals) == 0:
        lim = 1.0
    else:
        q_low, q_high = np.percentile(all_color_vals, [2, 98])
        lim = max(abs(q_low), abs(q_high))
        if lim < 1e-8:
            lim = 1.0

    norm = Normalize(vmin=-lim, vmax=lim)
    cmap = plt.cm.coolwarm
    rng = np.random.default_rng(2025)

    fig, ax = plt.subplots(figsize=(10.2, 6.9))

    n_attr = len(attrs)
    all_x_for_xlim = []

    for i, attr in enumerate(attrs):
        sub = merged[merged["attribute"] == attr].copy()
        if len(sub) == 0:
            continue

        x = pd.to_numeric(sub["delta_risk"], errors="coerce").values.astype(float)
        cval = pd.to_numeric(sub[attr], errors="coerce").fillna(0).values.astype(float) if attr in sub.columns else np.zeros(len(sub))

        valid = np.isfinite(x)
        x = x[valid]
        cval = cval[valid]
        if len(x) == 0:
            continue

        all_x_for_xlim.extend(x.tolist())

        y_center = n_attr - 1 - i
        y = y_center + rng.uniform(-0.25, 0.25, size=len(x))

        x_plot = x.copy()
        zero_mask = np.abs(x_plot) < 1e-12
        if zero_mask.sum() > 0:
            x_plot[zero_mask] += rng.normal(0, 0.012, size=zero_mask.sum())

        ax.scatter(
            x_plot,
            y,
            c=cval,
            cmap=cmap,
            norm=norm,
            s=26,
            alpha=0.90,
            linewidths=0,
            rasterized=True
        )

    ax.axvline(0, color="gray", linewidth=1.1)
    ax.set_yticks(np.arange(n_attr))
    ax.set_yticklabels(list(reversed(attrs)))
    ax.set_ylim(-0.6, n_attr - 0.4)

    all_x_for_xlim = np.asarray(all_x_for_xlim, dtype=float)
    if len(all_x_for_xlim) > 0:
        lim = np.percentile(np.abs(all_x_for_xlim), 99.5)
        lim = max(lim, 0.5)
        ax.set_xlim(-lim * 1.05, lim * 1.05)

    ax.set_xlabel("螖 risk after attribute perturbation")
    ax.set_ylabel("")
    ax.set_title(
        "Patient-level distribution of risk changes\nafter attribute perturbation",
        fontsize=14,
        pad=14,
    )
    ax.grid(axis="x", linestyle="--", alpha=0.25)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.02)
    cbar.set_label("Feature value", fontsize=12)
    cbar.ax.text(1.45, 1.01, "High", transform=cbar.ax.transAxes,
                 ha="left", va="bottom", fontsize=10)
    cbar.ax.text(1.45, -0.01, "Low", transform=cbar.ax.transAxes,
                 ha="left", va="top", fontsize=10)

    fig.subplots_adjust(top=0.90, wspace=0.30, hspace=0.34)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    save_figure(fig, out_base_path)



def build_group_level_perturbation_summary(pert_df, low_q=1/3, high_q=2/3):
    """
    Build top-tertile and bottom-tertile group-level perturbation summaries.

    Risk grouping is based on each patient's baseline_risk from
    attribute_perturbation_all_patients.csv:
      - Low-risk group: bottom tertile
      - High-risk group: top tertile
      - Middle-risk group: not used in panels c/d

    The group bars use signed mean 螖risk by default, so their direction remains
    comparable to the original individual-case panels.
    """
    if "baseline_risk" not in pert_df.columns:
        raise ValueError(
            "pert_df must contain 'baseline_risk'. "
            "Please use attribute_perturbation_all_patients.csv generated by "
            "run_bicrosssurv_attribute_perturbation_with_image.py."
        )

    risk_cols = ["ID", "baseline_risk"]
    for extra in ["time", "status"]:
        if extra in pert_df.columns:
            risk_cols.append(extra)

    risk_df = pert_df[risk_cols].drop_duplicates("ID").copy()
    risk_df["baseline_risk"] = pd.to_numeric(risk_df["baseline_risk"], errors="coerce")
    risk_df = risk_df.dropna(subset=["baseline_risk"]).copy()

    low_cut = risk_df["baseline_risk"].quantile(low_q)
    high_cut = risk_df["baseline_risk"].quantile(high_q)

    def _assign_group(x):
        if x <= low_cut:
            return "Low-risk group"
        if x >= high_cut:
            return "High-risk group"
        return "Middle-risk group"

    risk_df["risk_group"] = risk_df["baseline_risk"].map(_assign_group)

    merged = pert_df.merge(risk_df[["ID", "risk_group"]], on="ID", how="left")
    group_df = merged[merged["risk_group"].isin(["High-risk group", "Low-risk group"])].copy()
    group_df["delta_risk"] = pd.to_numeric(group_df["delta_risk"], errors="coerce")
    group_df["abs_delta_risk"] = np.abs(group_df["delta_risk"])

    summary = (
        group_df
        .dropna(subset=["delta_risk"])
        .groupby(["risk_group", "attribute"], as_index=False)
        .agg(
            mean_delta_risk=("delta_risk", "mean"),
            median_delta_risk=("delta_risk", "median"),
            mean_abs_delta_risk=("abs_delta_risk", "mean"),
            median_abs_delta_risk=("abs_delta_risk", "median"),
            std_delta_risk=("delta_risk", "std"),
            n_patients=("ID", "nunique"),
        )
    )

    # Keep manuscript-consistent attribute order when available
    valid_attrs = [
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
    attr_order = {a: i for i, a in enumerate(valid_attrs)}
    summary["attr_order"] = summary["attribute"].map(attr_order)
    summary = summary.sort_values(["risk_group", "attr_order"]).drop(columns=["attr_order"])

    return summary, risk_df


def plot_group_contribution(group_summary_df, group_name, out_base_path,
                            title_prefix=None, value_col="mean_delta_risk",
                            shared_xlim=None, attr_order=None):
    """
    Plot group-level signed perturbation profile for one risk group.
    """
    sub = group_summary_df[group_summary_df["risk_group"] == group_name].copy()
    if len(sub) == 0:
        warnings.warn(f"No group-level perturbation rows found for group: {group_name}")
        return

    if attr_order is not None:
        sub["attr_order"] = sub["attribute"].map({a: i for i, a in enumerate(attr_order)})
        sub = sub.sort_values("attr_order").drop(columns=["attr_order"])
    else:
        sub = sub.sort_values(value_col, ascending=True)

    # Match the original case-panel visual logic: negative attributes on top,
    # positive attributes below. This keeps zero-valued attributes visible.
    sub = sub.sort_values(value_col, ascending=True).reset_index(drop=True)

    vals = pd.to_numeric(sub[value_col], errors="coerce").values.astype(float)
    attrs = sub["attribute"].tolist()
    colors = ["#2C7FB8" if v < 0 else "#D62728" for v in vals]

    fig, ax = plt.subplots(figsize=(9.2, 6.4))
    bars = ax.barh(attrs, vals, color=colors, edgecolor="black", linewidth=0.6)
    ax.axvline(0, color="black", linewidth=1.2)

    if shared_xlim is None:
        max_abs = max(np.nanmax(np.abs(vals)) if len(vals) > 0 else 0.1, 0.2)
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

    ax.set_xlabel("Mean 螖 risk after attribute perturbation")
    ax.set_ylabel("")
    ax.set_title(title_prefix or group_name, pad=10)
    ax.grid(axis="x", linestyle="--", alpha=0.25)
    ax.invert_yaxis()

    fig.subplots_adjust(top=0.90, wspace=0.30, hspace=0.34)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    save_figure(fig, out_base_path)


def plot_combined_four_panel(pert_df, summary_df, display_df, high_case_id, low_case_id, out_base_path, max_display=None):
    """
    Four-panel figure:
      a: global importance across all patients
      b: patient-level distribution across all patients
      c: group-level perturbation profile for highest-risk tertile
      d: group-level perturbation profile for lowest-risk tertile

    high_case_id and low_case_id are kept in the function signature for backward
    compatibility, but panels c/d no longer use individual cases.
    """
    clinical_set = {"Age", "T", "N", "M", "Gleason"}
    summary_sorted = summary_df.copy().sort_values("mean_abs_delta_risk", ascending=False)
    attrs = summary_sorted["attribute"].tolist()
    if max_display is not None:
        attrs = attrs[:max_display]

    group_summary_df, risk_group_df = build_group_level_perturbation_summary(pert_df)

    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5))
    ax_a, ax_b, ax_c, ax_d = axes.flatten()

    # a global contribution
    plot_df = summary_df.copy().sort_values("mean_abs_delta_risk", ascending=True)
    colors = []
    for x in plot_df["attribute"]:
        if x == IMAGE_MODALITY_ATTR:
            colors.append("#2CA02C")
        elif x in clinical_set:
            colors.append("#4C78A8")
        else:
            colors.append("#F58518")
    bars = ax_a.barh(plot_df["attribute"], plot_df["mean_abs_delta_risk"], color=colors, edgecolor="black", linewidth=0.5)
    xmax = max(float(plot_df["mean_abs_delta_risk"].max()) * 1.18, 0.1)
    ax_a.set_xlim(0, xmax)
    for bar, val in zip(bars, plot_df["mean_abs_delta_risk"]):
        ax_a.text(bar.get_width() + xmax * 0.01, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", ha="left", fontsize=9)
    ax_a.set_xlabel("Mean |螖 risk| after attribute perturbation")
    ax_a.set_title("", fontsize=14, pad=14)
    ax_a.grid(axis="x", linestyle="--", alpha=0.25)
    ax_a.legend(handles=[
        Patch(facecolor="#2CA02C", edgecolor="black", label="Image modality"),
        Patch(facecolor="#4C78A8", edgecolor="black", label="Clinical variables"),
        Patch(facecolor="#F58518", edgecolor="black", label="Cell morphology groups"),
    ], loc="lower right", frameon=False, fontsize=9)

    # b distribution panel: keep original cohort-level patient distribution
    merged = pert_df.merge(display_df, on="ID", how="left")
    all_color_vals = []
    for attr in attrs:
        if attr in merged.columns:
            vals = pd.to_numeric(merged[attr], errors="coerce").dropna().values.astype(float)
            if len(vals) > 0:
                all_color_vals.extend(vals.tolist())
    if len(all_color_vals) == 0:
        lim_color = 1.0
    else:
        q_low, q_high = np.percentile(np.asarray(all_color_vals), [2, 98])
        lim_color = max(abs(q_low), abs(q_high), 1e-8)
    norm = Normalize(vmin=-lim_color, vmax=lim_color)
    cmap = plt.cm.coolwarm
    rng = np.random.default_rng(2025)
    n_attr = len(attrs)
    all_x = []
    for i, attr in enumerate(attrs):
        sub = merged[merged["attribute"] == attr].copy()
        if len(sub) == 0:
            continue
        x = pd.to_numeric(sub["delta_risk"], errors="coerce").values.astype(float)
        cval = pd.to_numeric(sub[attr], errors="coerce").fillna(0).values.astype(float) if attr in sub.columns else np.zeros(len(sub))
        valid = np.isfinite(x)
        x = x[valid]
        cval = cval[valid]
        if len(x) == 0:
            continue
        all_x.extend(x.tolist())
        y_center = n_attr - 1 - i
        y = y_center + rng.uniform(-0.25, 0.25, size=len(x))
        x_plot = x.copy()
        zero_mask = np.abs(x_plot) < 1e-12
        if zero_mask.sum() > 0:
            x_plot[zero_mask] += rng.normal(0, 0.012, size=zero_mask.sum())
        ax_b.scatter(x_plot, y, c=cval, cmap=cmap, norm=norm, s=18, alpha=0.90, linewidths=0, rasterized=True)
    ax_b.axvline(0, color="gray", linewidth=1.0)
    ax_b.set_yticks(np.arange(n_attr))
    ax_b.set_yticklabels(list(reversed(attrs)))
    ax_b.set_ylim(-0.6, n_attr - 0.4)
    if len(all_x) > 0:
        lim_x = max(np.percentile(np.abs(np.asarray(all_x)), 99.5), 0.5)
        ax_b.set_xlim(-lim_x * 1.05, lim_x * 1.05)
    ax_b.set_xlabel("螖 risk after attribute perturbation")
    ax_b.set_title("", fontsize=14, pad=14)
    ax_b.grid(axis="x", linestyle="--", alpha=0.25)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax_b, pad=0.02, fraction=0.046)
    cbar.set_label("Feature value", fontsize=10)
    cbar.ax.text(1.45, 1.01, "High", transform=cbar.ax.transAxes, ha="left", va="bottom", fontsize=9)
    cbar.ax.text(1.45, -0.01, "Low", transform=cbar.ax.transAxes, ha="left", va="top", fontsize=9)

    def _group_panel(ax, group_name, title):
        sub = group_summary_df[group_summary_df["risk_group"] == group_name].copy()
        if len(sub) == 0:
            warnings.warn(f"No perturbation rows found for group: {group_name}")
            return

        # Use signed mean 螖risk for direction; sort as original case panels.
        sub["value"] = pd.to_numeric(sub["mean_delta_risk"], errors="coerce")
        sub = sub.dropna(subset=["value"]).sort_values("value", ascending=True).reset_index(drop=True)

        vals = sub["value"].values.astype(float)
        labels = sub["attribute"].tolist()
        colors = ["#2C7FB8" if v < 0 else "#D62728" for v in vals]
        bars = ax.barh(labels, vals, color=colors, edgecolor="black", linewidth=0.5)
        ax.axvline(0, color="black", linewidth=1.0)

        max_abs = max(np.nanmax(np.abs(vals)) if len(vals) > 0 else 0.1, 0.2)
        ax.set_xlim(-max_abs * 1.22, max_abs * 1.22)

        for bar, val in zip(bars, vals):
            y = bar.get_y() + bar.get_height() / 2
            if val >= 0:
                ax.text(val + max_abs * 0.03, y, f"{val:.3f}", va="center", ha="left", fontsize=8)
            else:
                ax.text(val - max_abs * 0.03, y, f"{val:.3f}", va="center", ha="right", fontsize=8)

        ax.set_xlabel("Mean 螖 risk after attribute perturbation")
        ax.set_title(title, pad=10)
        ax.grid(axis="x", linestyle="--", alpha=0.25)
        ax.invert_yaxis()

    _group_panel(ax_c, "High-risk group", "High-risk group")
    _group_panel(ax_d, "Low-risk group", "Low-risk group")

    for label, ax in zip(["a", "b", "c", "d"], [ax_a, ax_b, ax_c, ax_d]):
        ax.text(-0.12, 1.08, label, transform=ax.transAxes, fontsize=18, fontweight="bold", va="top", ha="left")

    fig.subplots_adjust(top=0.90, wspace=0.30, hspace=0.34)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    save_figure(fig, out_base_path)


# =========================================================
# 6. Main
# =========================================================
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--clinical_path", type=str, required=True)
    parser.add_argument("--cell_feat_path", type=str, required=True)

    parser.add_argument("--perturb_path", type=str, required=True,
                        help="Use attribute_perturbation_all_patients.csv")
    parser.add_argument("--summary_path", type=str, required=True,
                        help="Use attribute_perturbation_summary.csv")
    parser.add_argument("--selected_cases_path", type=str, default=None,
                        help="Use selected_individual_cases.csv if available")

    parser.add_argument("--high_case_id", type=str, default=None)
    parser.add_argument("--low_case_id", type=str, default=None)

    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--max_display", type=int, default=None)

    args = parser.parse_args()

    set_plot_style()
    ensure_dir(args.out_dir)

    pert_df, summary_df = load_perturbation_outputs(args.perturb_path, args.summary_path)

    clinical_display = load_clinical_display_values(args.clinical_path)
    cell_display = load_cell_group_display_values(args.cell_feat_path)
    display_df = clinical_display.merge(cell_display, on="ID", how="outer")
    display_df[IMAGE_MODALITY_ATTR] = 0.0

    # Group-level summaries for panels c/d: top tertile vs bottom tertile by baseline risk.
    group_summary_df, risk_group_df = build_group_level_perturbation_summary(pert_df)
    group_summary_df.to_csv(os.path.join(args.out_dir, "group_level_attribute_perturbation_summary.csv"), index=False)
    risk_group_df.to_csv(os.path.join(args.out_dir, "patient_risk_tertile_groups.csv"), index=False)

    high_case_id, low_case_id = resolve_case_ids(
        selected_cases_path=args.selected_cases_path,
        high_case_id=args.high_case_id,
        low_case_id=args.low_case_id
    )

    plot_global_importance(
        summary_df=summary_df,
        out_base_path=os.path.join(args.out_dir, "global_attribute_importance")
    )

    plot_summary_like_distribution(
        pert_df=pert_df,
        summary_df=summary_df,
        display_df=display_df,
        out_base_path=os.path.join(args.out_dir, "patient_level_delta_risk_summary_like"),
        max_display=args.max_display
    )

    # Separate group-level panels for c/d.
    group_vals = pd.to_numeric(group_summary_df["mean_delta_risk"], errors="coerce").dropna().values
    shared_xlim = max(np.max(np.abs(group_vals)) * 1.20, 0.2) if len(group_vals) > 0 else 0.2

    plot_group_contribution(
        group_summary_df=group_summary_df,
        group_name="High-risk group",
        out_base_path=os.path.join(args.out_dir, "high_risk_group_contribution"),
        title_prefix="High-risk group",
        shared_xlim=shared_xlim,
    )

    plot_group_contribution(
        group_summary_df=group_summary_df,
        group_name="Low-risk group",
        out_base_path=os.path.join(args.out_dir, "low_risk_group_contribution"),
        title_prefix="Low-risk group",
        shared_xlim=shared_xlim,
    )

    plot_combined_four_panel(
        pert_df=pert_df,
        summary_df=summary_df,
        display_df=display_df,
        high_case_id=high_case_id,
        low_case_id=low_case_id,
        out_base_path=os.path.join(args.out_dir, "combined_attribute_interpretation_4panel_group_cd"),
        max_display=args.max_display
    )

    print("=" * 100)
    print("All figures have been saved to:")
    print(args.out_dir)
    print(f"High-risk case: {high_case_id}")
    print(f"Low-risk case : {low_case_id}")
    print("=" * 100)


if __name__ == "__main__":
    main()

