import os
import sys
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold
from scipy.stats import wilcoxon

IMAGE_MODALITY_ATTR = "Image modality"

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.append(CURRENT_DIR)

from models.mmap_dualpath_v2_fullbag_surv import MMAPDualPathV2FullBagSurvNet


# =========================================================
# 1. 通用工具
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


def find_col(df, candidates):
    cols_lower = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        cand_lower = str(cand).strip().lower()
        if cand_lower in cols_lower:
            return cols_lower[cand_lower]
    return None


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


class FeatureStandardizer:
    def __init__(self):
        self.mean_ = None
        self.std_ = None
        self.cols_ = None

    def fit(self, df, cols):
        self.cols_ = list(cols)
        arr = df[self.cols_].astype(float)
        self.mean_ = arr.mean(axis=0)
        self.std_ = arr.std(axis=0).replace(0, 1.0)
        return self

    def transform_array(self, arr_1d):
        arr = np.asarray(arr_1d, dtype=np.float32)
        mean = self.mean_.values.astype(np.float32)
        std = self.std_.values.astype(np.float32)
        return (arr - mean) / std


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


# =========================================================
# 2. 细胞特征分组（与主模型保持一致）
# =========================================================
def build_cell_group_info(cell_cols):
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

    ordered = [
        "Cell spatial/location",
        "Cell count/mask",
        "Cell shape/size",
        "Cell gray statistics",
        "Cell color/texture",
        "Cell other",
    ]

    reordered_cols = []
    group_slices = []
    group_dims = []
    start = 0

    final_groups = {}
    for g in ordered:
        cols_this = groups[g]
        if len(cols_this) == 0:
            continue
        final_groups[g] = cols_this
        reordered_cols.extend(cols_this)

        end = start + len(cols_this)
        group_slices.append((start, end))
        group_dims.append(len(cols_this))
        start = end

    return reordered_cols, final_groups, group_slices, group_dims


# =========================================================
# 3. 准备数据
# =========================================================
def prepare_merged_dataframe(clinical_path, cell_feat_path, oof_path):
    cli_df = read_table(clinical_path)
    cell_df = read_table(cell_feat_path)
    oof_df = read_table(oof_path)

    cli_df["ID"] = cli_df["ID"].map(normalize_id)
    cell_df["ID"] = cell_df["ID"].map(normalize_id)
    oof_df["ID"] = oof_df["ID"].map(normalize_id)

    age_col = find_col(cli_df, ["Age", "年龄"])
    t_col = find_col(cli_df, ["T"])
    n_col = find_col(cli_df, ["N"])
    m_col = find_col(cli_df, ["M"])
    gleason_col = find_col(cli_df, ["Gleason"])
    time_col = find_col(cli_df, ["time"])
    status_col = find_col(cli_df, ["status"])

    if any(x is None for x in [age_col, t_col, n_col, m_col, gleason_col, time_col, status_col]):
        raise ValueError(f"Clinical columns missing. Current columns: {cli_df.columns.tolist()}")

    cli_df["Age"] = safe_numeric(cli_df[age_col])
    cli_df["T"] = cli_df[t_col].map(map_t_stage)
    cli_df["N"] = safe_numeric(cli_df[n_col])
    cli_df["M"] = safe_numeric(cli_df[m_col])
    cli_df["Gleason"] = safe_numeric(cli_df[gleason_col])
    cli_df["time"] = safe_numeric(cli_df[time_col])
    cli_df["status"] = safe_numeric(cli_df[status_col])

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

    df = cli_df[["ID", "time", "status"] + clinical_cols].merge(cell_df[["ID"] + cell_cols], on="ID", how="inner")
    df = df.merge(oof_df[["ID", "risk", "fold"]], on="ID", how="inner")

    for col in clinical_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    keep_cell_cols = []
    for col in cell_cols:
        na_ratio = df[col].isna().mean()
        if na_ratio <= 0.30:
            keep_cell_cols.append(col)
    cell_cols = keep_cell_cols

    for col in cell_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    reordered_cell_cols, cell_groups, group_slices, group_dims = build_cell_group_info(cell_cols)
    cell_cols = reordered_cell_cols

    df = df.dropna(subset=["time", "status", "risk"] + clinical_cols + cell_cols).reset_index(drop=True)

    return df, clinical_cols, cell_cols, cell_groups, group_slices, group_dims


def get_fold_train_valid_and_standardizers(df, clinical_cols, cell_cols, fold_id, random_state=42, n_splits=5):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = list(skf.split(df, df["status"]))
    train_idx, val_idx = splits[fold_id - 1]

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)

    cli_std = FeatureStandardizer().fit(train_df, clinical_cols)
    cell_std = FeatureStandardizer().fit(train_df, cell_cols)

    return train_df, val_df, cli_std, cell_std


# =========================================================
# 4. 读取 ResNet50 mmap patch 特征
# =========================================================
def normalize_numpy_dtype(dtype_str: str) -> str:
    s = str(dtype_str).strip().lower()
    dtype_alias = {
        "fp16": "float16",
        "float16": "float16",
        "half": "float16",
        "torch.float16": "float16",
        "np.float16": "float16",
        "fp32": "float32",
        "float32": "float32",
        "single": "float32",
        "torch.float32": "float32",
        "np.float32": "float32",
    }
    return dtype_alias.get(s, s)


def infer_resnet_subdir(case_dir: Path) -> Path:
    subdirs = [p for p in case_dir.iterdir() if p.is_dir()]
    if len(subdirs) == 0:
        raise FileNotFoundError(f"No subdir found under {case_dir}")
    return subdirs[0]


def load_resnet_mmap_case(case_dir: Path):
    feat_dir = infer_resnet_subdir(case_dir)

    meta_fp = feat_dir / "meta.json"
    coords_fp = feat_dir / "coords.int32.npy"
    mmap_candidates = list(feat_dir.glob("*.mmap"))

    if not meta_fp.exists():
        raise FileNotFoundError(f"Missing meta.json: {meta_fp}")
    if not coords_fp.exists():
        raise FileNotFoundError(f"Missing coords.int32.npy: {coords_fp}")
    if len(mmap_candidates) == 0:
        raise FileNotFoundError(f"No .mmap file found in {feat_dir}")

    mmap_fp = mmap_candidates[0]

    with open(meta_fp, "r", encoding="utf-8") as f:
        meta = json.load(f)

    coords = np.load(coords_fp, mmap_mode="r")
    coords = np.asarray(coords)
    n = int(coords.shape[0])

    feature_dim = None
    dtype = None

    for k in ["feature_dim", "feat_dim", "dim", "embedding_dim"]:
        if k in meta:
            feature_dim = int(meta[k])
            break

    for k in ["dtype", "feature_dtype", "feat_dtype"]:
        if k in meta:
            dtype = normalize_numpy_dtype(meta[k])
            break

    if feature_dim is None and "shape" in meta:
        shape = meta["shape"]
        if isinstance(shape, (list, tuple)) and len(shape) == 2:
            feature_dim = int(shape[1])

    if dtype is None:
        name = mmap_fp.name.lower()
        if "fp16" in name:
            dtype = "float16"
        elif "fp32" in name:
            dtype = "float32"
        else:
            dtype = "float32"

    dtype = normalize_numpy_dtype(dtype)

    if feature_dim is None:
        itemsize = np.dtype(dtype).itemsize
        file_size = mmap_fp.stat().st_size
        feature_dim = int(file_size // (n * itemsize))

    feats = np.memmap(
        mmap_fp,
        mode="r",
        dtype=np.dtype(dtype),
        shape=(n, feature_dim),
    )
    feats = np.asarray(feats, dtype=np.float32)

    return feats


def get_case_features(pid, feature_root, feature_cache):
    """读取并缓存单个患者的 ResNet50 mmap patch 特征。"""
    pid = normalize_id(pid)
    if pid not in feature_cache:
        case_dir = Path(feature_root) / pid
        feature_cache[pid] = load_resnet_mmap_case(case_dir)
    return feature_cache[pid]


def compute_fold_image_reference_mean(
    train_ids,
    feature_root,
    feature_cache,
    max_patches_per_patient=2000,
    random_state=42,
):
    """
    计算某一 fold 训练集的 patch 特征均值，用作图像模态遮蔽参考。
    只使用当前 fold 的训练患者，避免把验证患者图像信息泄漏到扰动参考中。
    """
    rng = np.random.default_rng(random_state)
    sampled = []

    for pid in train_ids:
        feats = get_case_features(pid, feature_root, feature_cache)
        n = feats.shape[0]
        if n == 0:
            continue
        if max_patches_per_patient is not None and n > max_patches_per_patient:
            idx = rng.choice(n, size=max_patches_per_patient, replace=False)
            feats_use = feats[idx]
        else:
            feats_use = feats
        sampled.append(feats_use.astype(np.float32, copy=False))

    if len(sampled) == 0:
        raise RuntimeError("No patch features available for computing image reference mean.")

    sampled = np.concatenate(sampled, axis=0)
    return sampled.mean(axis=0).astype(np.float32)


def mask_image_modality_with_mean(feats_np, image_mean):
    """
    图像模态遮蔽：保持患者 patch 数量不变，将每个 patch 的 2048 维特征替换为训练集均值向量。
    """
    return np.repeat(image_mean[None, :], repeats=feats_np.shape[0], axis=0).astype(np.float32)


# =========================================================
# 5. 模型加载与单例预测
# =========================================================
def build_model_from_ckpt(ckpt_path, d_img, d_cli, d_cell, cell_group_dims, device="cuda"):
    ckpt = torch.load(ckpt_path, map_location="cpu")

    model = MMAPDualPathV2FullBagSurvNet(
        d_img=d_img,
        d_cli=d_cli,
        d_cell=d_cell,
        cell_group_dims=cell_group_dims,
        d_model=256,
        n_heads=4,
        dropout=0.2,
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def predict_single_risk(model, feats_np, cli_raw, cell_raw, cli_std, cell_std, group_slices, device="cuda"):
    cli_np = cli_std.transform_array(cli_raw)
    cell_np = cell_std.transform_array(cell_raw)

    img_patches = torch.from_numpy(feats_np).unsqueeze(0).to(device)
    patch_mask = torch.ones((1, feats_np.shape[0]), dtype=torch.bool, device=device)
    cli_feat = torch.from_numpy(cli_np).unsqueeze(0).to(device)
    cell_feat = torch.from_numpy(cell_np).unsqueeze(0).to(device)

    risk, _ = model(
        img_patches=img_patches,
        cli_feat=cli_feat,
        cell_feat=cell_feat,
        group_slices=group_slices,
        patch_mask=patch_mask
    )
    return float(risk.squeeze().detach().cpu().item())


# =========================================================
# 6. 属性干预策略
# =========================================================
def get_training_reference_values(train_df, clinical_cols, cell_groups):
    refs = {}

    refs["Age"] = float(train_df["Age"].median())
    for c in ["T", "N", "M", "Gleason"]:
        mode_vals = train_df[c].mode(dropna=True)
        if len(mode_vals) > 0:
            refs[c] = float(mode_vals.iloc[0])
        else:
            refs[c] = float(train_df[c].median())

    for gname, cols in cell_groups.items():
        refs[gname] = train_df[cols].median(axis=0)

    return refs


def perturb_clinical(cli_raw, col_name, ref_value, clinical_cols):
    cli_new = np.array(cli_raw, dtype=np.float32).copy()
    idx = clinical_cols.index(col_name)
    cli_new[idx] = float(ref_value)
    return cli_new


def perturb_cell_group(cell_raw, gname, ref_series, cell_cols, cell_groups):
    cell_new = np.array(cell_raw, dtype=np.float32).copy()
    cols = cell_groups[gname]
    for c in cols:
        idx = cell_cols.index(c)
        cell_new[idx] = float(ref_series[c])
    return cell_new


# =========================================================
# 7. 作图（新版：对标 Nature 等顶刊严格风格）
# =========================================================
def _is_clinical_attr(attr_name: str) -> bool:
    return attr_name in ["Age", "T", "N", "M", "Gleason"]


def _is_image_attr(attr_name: str) -> bool:
    return attr_name == IMAGE_MODALITY_ATTR


def save_current_fig(base_path):
    plt.savefig(base_path + ".png", dpi=300, bbox_inches="tight")
    plt.savefig(base_path + ".pdf", bbox_inches="tight")
    plt.close()


def plot_global_importance_pretty(result_df, out_base_path):
    plot_df = result_df.copy().sort_values("mean_abs_delta_risk", ascending=True)

    colors = []
    for a in plot_df["attribute"]:
        if _is_image_attr(a):
            colors.append("#2CA02C")
        elif _is_clinical_attr(a):
            colors.append("#4C78A8")
        else:
            colors.append("#F58518")

    plt.figure(figsize=(9.2, 6.4))
    bars = plt.barh(
        plot_df["attribute"],
        plot_df["mean_abs_delta_risk"],
        color=colors,
        edgecolor="black",
        linewidth=0.5
    )

    for bar, val in zip(bars, plot_df["mean_abs_delta_risk"]):
        plt.text(
            bar.get_width() + 0.006,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center",
            ha="left",
            fontsize=9
        )

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#2CA02C", edgecolor="black", label="Image modality"),
        Patch(facecolor="#4C78A8", edgecolor="black", label="Clinical variables"),
        Patch(facecolor="#F58518", edgecolor="black", label="Cell morphology groups"),
    ]

    plt.legend(handles=legend_elements, frameon=False, loc="lower right", fontsize=10)
    plt.xlabel("Mean |Δ risk| after attribute perturbation", fontsize=12)
    plt.ylabel("")
    plt.title("Global contribution of image, clinical variables and cell morphology groups", fontsize=14, pad=10)

    plt.grid(axis="x", linestyle="--", alpha=0.25)
    plt.gca().spines["top"].set_visible(False)
    plt.gca().spines["right"].set_visible(False)

    plt.tight_layout()
    save_current_fig(out_base_path)


def plot_individual_waterfall_like(indiv_df, patient_id, out_base_path, title_prefix, xlim_abs=None):
    plot_df = indiv_df.copy().sort_values("abs_delta_risk", ascending=False).reset_index(drop=True)

    values = plot_df["delta_risk"].values.astype(float)
    labels = plot_df["attribute"].tolist()
    colors = ["#D62728" if v > 0 else "#1F77B4" for v in values]

    y = np.arange(len(values))

    plt.figure(figsize=(8.8, 6.2))
    bars = plt.barh(y, values, color=colors, edgecolor="black", linewidth=0.5)

    plt.yticks(y, labels, fontsize=11)
    plt.axvline(0, color="black", linewidth=1.0)

    for yi, v in zip(y, values):
        if v >= 0:
            plt.text(v + 0.01, yi, f"{v:.3f}", va="center", ha="left", fontsize=9)
        else:
            plt.text(v - 0.01, yi, f"{v:.3f}", va="center", ha="right", fontsize=9)

    if xlim_abs is not None and xlim_abs > 0:
        plt.xlim(-xlim_abs, xlim_abs)

    plt.xlabel("Δ risk after attribute perturbation", fontsize=12)
    plt.ylabel("")
    plt.title(f"{title_prefix}: {patient_id}", fontsize=14, pad=10)

    plt.grid(axis="x", linestyle="--", alpha=0.25)
    plt.gca().spines["top"].set_visible(False)
    plt.gca().spines["right"].set_visible(False)
    plt.gca().invert_yaxis()

    plt.tight_layout()
    save_current_fig(out_base_path)


# =========================================================
# 8. 主程序
# =========================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clinical_path", type=str, required=True)
    parser.add_argument("--cell_feat_path", type=str, required=True)
    parser.add_argument("--oof_path", type=str, required=True)
    parser.add_argument("--feature_root", type=str, required=True)
    parser.add_argument("--ckpt_root", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--high_case_id", type=str, default=None)
    parser.add_argument("--low_case_id", type=str, default=None)
    parser.add_argument("--max_patches_per_patient_for_image_ref", type=int, default=2000,
                        help="Max patches sampled per training patient when computing fold-wise image reference mean.")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    df, clinical_cols, cell_cols, cell_groups, group_slices, group_dims = prepare_merged_dataframe(
        clinical_path=args.clinical_path,
        cell_feat_path=args.cell_feat_path,
        oof_path=args.oof_path
    )

    attributes = [IMAGE_MODALITY_ATTR] + clinical_cols + list(cell_groups.keys())

    fold_cache = {}
    model_cache = {}
    feature_cache = {}

    baseline_risks = []
    times = []
    events = []
    patient_ids = []

    all_delta_rows = []

    for _, row in df.iterrows():
        pid = row["ID"]
        fold_id = int(row["fold"])

        if fold_id not in fold_cache:
            train_df, val_df, cli_std, cell_std = get_fold_train_valid_and_standardizers(
                df=df,
                clinical_cols=clinical_cols,
                cell_cols=cell_cols,
                fold_id=fold_id,
                random_state=args.random_state,
                n_splits=args.n_splits
            )
            refs = get_training_reference_values(train_df, clinical_cols, cell_groups)
            train_ids = train_df["ID"].map(normalize_id).tolist()
            image_ref_mean = compute_fold_image_reference_mean(
                train_ids=train_ids,
                feature_root=args.feature_root,
                feature_cache=feature_cache,
                max_patches_per_patient=args.max_patches_per_patient_for_image_ref,
                random_state=args.random_state + int(fold_id),
            )
            fold_cache[fold_id] = {
                "train_df": train_df,
                "cli_std": cli_std,
                "cell_std": cell_std,
                "refs": refs,
                "image_ref_mean": image_ref_mean,
            }

        if fold_id not in model_cache:
            ckpt_path = os.path.join(args.ckpt_root, f"fold_{fold_id}", "best_model.pt")
            model = build_model_from_ckpt(
                ckpt_path=ckpt_path,
                d_img=2048,
                d_cli=len(clinical_cols),
                d_cell=len(cell_cols),
                cell_group_dims=group_dims,
                device=args.device
            )
            model_cache[fold_id] = model

        feats_np = get_case_features(pid, args.feature_root, feature_cache)
        model = model_cache[fold_id]
        cli_std = fold_cache[fold_id]["cli_std"]
        cell_std = fold_cache[fold_id]["cell_std"]
        refs = fold_cache[fold_id]["refs"]
        image_ref_mean = fold_cache[fold_id]["image_ref_mean"]

        cli_raw = row[clinical_cols].values.astype(np.float32)
        cell_raw = row[cell_cols].values.astype(np.float32)

        baseline_risk = predict_single_risk(
            model=model,
            feats_np=feats_np,
            cli_raw=cli_raw,
            cell_raw=cell_raw,
            cli_std=cli_std,
            cell_std=cell_std,
            group_slices=group_slices,
            device=args.device
        )

        baseline_risks.append(baseline_risk)
        times.append(float(row["time"]))
        events.append(float(row["status"]))
        patient_ids.append(pid)

        for attr in attributes:
            if attr == IMAGE_MODALITY_ATTR:
                feats_new = mask_image_modality_with_mean(feats_np, image_ref_mean)
                cli_new = cli_raw.copy()
                cell_new = cell_raw.copy()
            elif attr in clinical_cols:
                feats_new = feats_np
                cli_new = perturb_clinical(cli_raw, attr, refs[attr], clinical_cols)
                cell_new = cell_raw.copy()
            else:
                feats_new = feats_np
                cli_new = cli_raw.copy()
                cell_new = perturb_cell_group(cell_raw, attr, refs[attr], cell_cols, cell_groups)

            pert_risk = predict_single_risk(
                model=model,
                feats_np=feats_new,
                cli_raw=cli_new,
                cell_raw=cell_new,
                cli_std=cli_std,
                cell_std=cell_std,
                group_slices=group_slices,
                device=args.device
            )

            delta = pert_risk - baseline_risk

            all_delta_rows.append({
                "ID": pid,
                "fold": fold_id,
                "time": float(row["time"]),
                "status": float(row["status"]),
                "baseline_risk": baseline_risk,
                "attribute": attr,
                "perturbed_risk": pert_risk,
                "delta_risk": delta,
                "abs_delta_risk": abs(delta),
            })

    all_delta_df = pd.DataFrame(all_delta_rows)
    baseline_df = pd.DataFrame({
        "ID": patient_ids,
        "time": times,
        "status": events,
        "baseline_risk_recomputed": baseline_risks
    })

    base_cindex = concordance_index_numpy(
        baseline_df["baseline_risk_recomputed"],
        baseline_df["time"],
        baseline_df["status"]
    )

    summary_rows = []
    for attr in attributes:
        sub = all_delta_df[all_delta_df["attribute"] == attr].copy()

        pert_cindex = concordance_index_numpy(sub["perturbed_risk"], sub["time"], sub["status"])
        delta_cindex = base_cindex - pert_cindex

        try:
            non_zero = sub["delta_risk"].values
            if np.allclose(non_zero, 0):
                stat, p = np.nan, np.nan
            else:
                stat, p = wilcoxon(non_zero, zero_method="wilcox", alternative="two-sided")
        except Exception:
            stat, p = np.nan, np.nan

        summary_rows.append({
            "attribute": attr,
            "mean_delta_risk": sub["delta_risk"].mean(),
            "mean_abs_delta_risk": sub["abs_delta_risk"].mean(),
            "median_abs_delta_risk": sub["abs_delta_risk"].median(),
            "baseline_cindex": base_cindex,
            "perturbed_cindex": pert_cindex,
            "delta_cindex": delta_cindex,
            "wilcoxon_stat": stat,
            "wilcoxon_p": p,
        })

    summary_df = pd.DataFrame(summary_rows).sort_values("mean_abs_delta_risk", ascending=False)

    high_case_df = baseline_df[baseline_df["status"] == 1].sort_values("baseline_risk_recomputed", ascending=False)
    low_case_df = baseline_df[baseline_df["status"] == 0].sort_values("baseline_risk_recomputed", ascending=True)

    if args.high_case_id is not None:
        high_id = normalize_id(args.high_case_id)
    else:
        high_id = high_case_df.iloc[0]["ID"] if len(high_case_df) > 0 else baseline_df.sort_values("baseline_risk_recomputed", ascending=False).iloc[0]["ID"]

    if args.low_case_id is not None:
        low_id = normalize_id(args.low_case_id)
    else:
        low_id = low_case_df.iloc[0]["ID"] if len(low_case_df) > 0 else baseline_df.sort_values("baseline_risk_recomputed", ascending=True).iloc[0]["ID"]

    if high_id not in set(all_delta_df["ID"]):
        raise ValueError(f"Specified high_case_id not found: {high_id}")
    if low_id not in set(all_delta_df["ID"]):
        raise ValueError(f"Specified low_case_id not found: {low_id}")

    indiv_high_df = all_delta_df[all_delta_df["ID"] == high_id][["attribute", "delta_risk", "abs_delta_risk"]].copy()
    indiv_low_df = all_delta_df[all_delta_df["ID"] == low_id][["attribute", "delta_risk", "abs_delta_risk"]].copy()

    baseline_df.to_csv(os.path.join(args.out_dir, "baseline_risks_recomputed.csv"), index=False)
    all_delta_df.to_csv(os.path.join(args.out_dir, "attribute_perturbation_all_patients.csv"), index=False)
    summary_df.to_csv(os.path.join(args.out_dir, "attribute_perturbation_summary.csv"), index=False)

    pd.DataFrame([
        {"case_type": "high_risk_event", "ID": high_id},
        {"case_type": "low_risk_censored", "ID": low_id},
    ]).to_csv(os.path.join(args.out_dir, "selected_individual_cases.csv"), index=False)

    plot_global_importance_pretty(
        result_df=summary_df,
        out_base_path=os.path.join(args.out_dir, "global_attribute_importance_pretty")
    )

    xlim_abs = max(
        float(np.max(np.abs(indiv_high_df["delta_risk"].values))),
        float(np.max(np.abs(indiv_low_df["delta_risk"].values)))
    )
    xlim_abs = max(0.1, xlim_abs * 1.10)

    plot_individual_waterfall_like(
        indiv_df=indiv_high_df,
        patient_id=high_id,
        out_base_path=os.path.join(args.out_dir, f"individual_attribute_contribution_high_{high_id}_waterfall"),
        title_prefix="High-risk case",
        xlim_abs=xlim_abs
    )

    plot_individual_waterfall_like(
        indiv_df=indiv_low_df,
        patient_id=low_id,
        out_base_path=os.path.join(args.out_dir, f"individual_attribute_contribution_low_{low_id}_waterfall"),
        title_prefix="Low-risk case",
        xlim_abs=xlim_abs
    )

    meta = {
        "n_patients": int(len(df)),
        "clinical_attributes": clinical_cols,
        "image_attribute": IMAGE_MODALITY_ATTR,
        "image_reference": "fold-wise training-patch mean feature",
        "max_patches_per_patient_for_image_ref": int(args.max_patches_per_patient_for_image_ref),
        "cell_groups": {k: len(v) for k, v in cell_groups.items()},
        "baseline_cindex_recomputed": float(base_cindex),
        "selected_high_risk_case": str(high_id),
        "selected_low_risk_case": str(low_id),
    }
    with open(os.path.join(args.out_dir, "run_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("=" * 100)
    print(f"N patients: {len(df)}")
    print(f"Baseline C-index (recomputed): {base_cindex:.6f}")
    print("Top attributes by mean |Δrisk|:")
    print(summary_df[["attribute", "mean_abs_delta_risk", "delta_cindex", "wilcoxon_p"]].head(10).to_string(index=False))
    print("=" * 100)
    print(f"Selected high-risk case: {high_id}")
    print(f"Selected low-risk case : {low_id}")
    print(f"Saved outputs to: {args.out_dir}")


if __name__ == "__main__":
    main()