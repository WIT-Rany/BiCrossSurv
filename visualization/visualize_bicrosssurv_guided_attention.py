import os
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold

from models.mmap_dualpath_v2_fullbag_surv import MMAPDualPathV2FullBagSurvNet


# =========================================================
# 1. 涓€浜涘熀纭€鍑芥暟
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
        maybe = s[:-2]
        if len(maybe) > 0:
            return maybe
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


def build_cell_group_slices(cell_cols):
    groups = {
        "spatial_xy": [],
        "count_mask": [],
        "shape_size": [],
        "gray_stats": [],
        "color_texture": [],
        "other": [],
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

    for idx, col in enumerate(cell_cols):
        c = col.lower()

        if c.startswith("x_") or c.startswith("y_"):
            groups["spatial_xy"].append(idx)
        elif "n_cells" in c or "has_mask" in c:
            groups["count_mask"].append(idx)
        elif any(k in c for k in shape_keywords):
            groups["shape_size"].append(idx)
        elif any(k in c for k in gray_keywords):
            groups["gray_stats"].append(idx)
        elif any(k in c for k in color_keywords):
            groups["color_texture"].append(idx)
        else:
            groups["other"].append(idx)

    ordered = ["spatial_xy", "count_mask", "shape_size", "gray_stats", "color_texture", "other"]

    group_names = []
    group_slices = []
    group_dims = []
    reordered_cols = []

    start = 0
    for gname in ordered:
        idxs = groups[gname]
        if len(idxs) == 0:
            continue
        cols_this = [cell_cols[i] for i in idxs]
        reordered_cols.extend(cols_this)

        end = start + len(cols_this)
        group_names.append(gname)
        group_slices.append((start, end))
        group_dims.append(len(cols_this))
        start = end

    return reordered_cols, group_names, group_slices, group_dims


# =========================================================
# 2. 閲嶅缓璁粌鏃剁殑 merged dataframe 鍜?fold 鏍囧噯鍖?# =========================================================
def prepare_merged_dataframe(clinical_path, cell_feat_path):
    cli_df = read_table(clinical_path)
    cell_df = read_table(cell_feat_path)

    cli_df["ID"] = cli_df["ID"].map(normalize_id)
    cell_df["ID"] = cell_df["ID"].map(normalize_id)

    age_col = find_col(cli_df, ["Age", "骞撮緞"])
    t_col = find_col(cli_df, ["T"])
    n_col = find_col(cli_df, ["N"])
    m_col = find_col(cli_df, ["M"])
    gleason_col = find_col(cli_df, ["Gleason"])
    time_col = find_col(cli_df, ["time"])
    status_col = find_col(cli_df, ["status"])

    if any(x is None for x in [age_col, t_col, n_col, m_col, gleason_col, time_col, status_col]):
        raise ValueError(f"Clinical columns missing. Current columns: {cli_df.columns.tolist()}")

    cli_df["age_num"] = safe_numeric(cli_df[age_col])
    cli_df["T_num"] = cli_df[t_col].map(map_t_stage)
    cli_df["N_num"] = safe_numeric(cli_df[n_col])
    cli_df["M_num"] = safe_numeric(cli_df[m_col])
    cli_df["gleason_num"] = safe_numeric(cli_df[gleason_col])
    cli_df["time"] = safe_numeric(cli_df[time_col])
    cli_df["status"] = safe_numeric(cli_df[status_col])

    cli_cols = ["age_num", "T_num", "N_num", "M_num", "gleason_num"]

    raw_cell_cols = [c for c in cell_df.columns if c != "ID"]
    cell_cols = []
    for c in raw_cell_cols:
        c_low = c.lower()
        if "case_id" in c_low:
            continue
        if c_low in {"id", "patient_id", "slide_id", "case_id"}:
            continue
        cell_cols.append(c)

    df = cli_df.merge(cell_df, on="ID", how="inner")

    for col in cli_cols:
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

    reordered_cell_cols, group_names, group_slices, group_dims = build_cell_group_slices(cell_cols)
    cell_cols = reordered_cell_cols

    df = df.dropna(subset=["time", "status"] + cli_cols + cell_cols).reset_index(drop=True)

    return df, cli_cols, cell_cols, group_names, group_slices, group_dims


def get_fold_standardizers(df, cli_cols, cell_cols, fold_id, random_state=42, n_splits=5):
    """
    fold_id: 1~5
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    splits = list(skf.split(df, df["status"]))
    train_idx, val_idx = splits[fold_id - 1]

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)

    cli_std = FeatureStandardizer().fit(train_df, cli_cols)
    cell_std = FeatureStandardizer().fit(train_df, cell_cols)

    return train_df, val_df, cli_std, cell_std


# =========================================================
# 3. 璇诲彇 ResNet50 mmap + coords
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


def load_resnet_mmap_case_with_coords(case_dir: Path):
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
        if n <= 0:
            raise ValueError(f"Invalid patch count n={n} for {case_dir}")
        feature_dim = int(file_size // (n * itemsize))

    feats = np.memmap(
        mmap_fp,
        mode="r",
        dtype=np.dtype(dtype),
        shape=(n, feature_dim),
    )
    feats = np.asarray(feats, dtype=np.float32)

    if feats.shape[0] != coords.shape[0]:
        raise ValueError(
            f"Feature rows != coords rows: {feats.shape[0]} vs {coords.shape[0]}"
        )

    return feats, coords, meta, feat_dir


# =========================================================
# 4. 鍔犺浇妯″瀷
# =========================================================
def build_model_from_ckpt(ckpt_path, d_img=2048, device="cuda"):
    ckpt = torch.load(ckpt_path, map_location="cpu")

    cli_cols = ckpt["cli_cols"]
    cell_cols = ckpt["cell_cols"]
    cell_group_dims = ckpt["cell_group_dims"]

    model = MMAPDualPathV2FullBagSurvNet(
        d_img=d_img,
        d_cli=len(cli_cols),
        d_cell=len(cell_cols),
        cell_group_dims=cell_group_dims,
        d_model=256,
        n_heads=4,
        dropout=0.2,
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model, ckpt


# =========================================================
# 5. attention 瀵煎嚭
# =========================================================
@torch.no_grad()
def extract_guided_attentions(model, feats_np, cli_np, cell_np, group_slices, device="cuda"):
    """
    杩斿洖:
      attn_path:      [N]
      attn_cli2path:  [N]  (瀵?clinical token 缁村害姹傚钩鍧?
      attn_cell2path: [N]  (瀵?cell token 缁村害姹傚钩鍧?
    """
    img_patches = torch.from_numpy(feats_np).unsqueeze(0).to(device)   # [1, N, D]
    patch_mask = torch.ones((1, feats_np.shape[0]), dtype=torch.bool, device=device)

    cli_feat = torch.from_numpy(cli_np).unsqueeze(0).to(device)        # [1, d_cli]
    cell_feat = torch.from_numpy(cell_np).unsqueeze(0).to(device)      # [1, d_cell]

    _, aux = model(
        img_patches=img_patches,
        cli_feat=cli_feat,
        cell_feat=cell_feat,
        group_slices=group_slices,
        patch_mask=patch_mask
    )

    attn_path = aux["attn_path"].squeeze(0).detach().cpu().numpy().astype(np.float32)  # [N]

    # attn_cli2path: [B, C, N]
    attn_cli2path = aux["attn_cli2path"].squeeze(0).detach().cpu().numpy().astype(np.float32)
    if attn_cli2path.ndim == 2:
        attn_cli2path = attn_cli2path.mean(axis=0)   # [N]
    else:
        raise ValueError(f"Unexpected attn_cli2path shape: {aux['attn_cli2path'].shape}")

    # attn_cell2path: [B, G, N]
    attn_cell2path = aux["attn_cell2path"].squeeze(0).detach().cpu().numpy().astype(np.float32)
    if attn_cell2path.ndim == 2:
        attn_cell2path = attn_cell2path.mean(axis=0) # [N]
    else:
        raise ValueError(f"Unexpected attn_cell2path shape: {aux['attn_cell2path'].shape}")

    return attn_path, attn_cli2path, attn_cell2path


# =========================================================
# 6. 鍒嗘暟鍙樻崲
# =========================================================
def to_percentile(attn):
    attn = np.asarray(attn, dtype=np.float32)
    order = np.argsort(np.argsort(attn))
    score = order.astype(np.float32) / max(len(attn) - 1, 1)
    return score


# =========================================================
# 7. 鍧愭爣杞簩缁寸儹鍥?# =========================================================
def infer_stride_from_coords(coords):
    xs = np.unique(coords[:, 0])
    ys = np.unique(coords[:, 1])

    dx = np.diff(np.sort(xs))
    dy = np.diff(np.sort(ys))

    dx = dx[dx > 0]
    dy = dy[dy > 0]

    candidates = []
    if len(dx) > 0:
        candidates.append(dx.min())
    if len(dy) > 0:
        candidates.append(dy.min())

    if len(candidates) == 0:
        return 1

    return int(min(candidates))


def make_attention_grid(coords, attn, stride=None):
    coords = np.asarray(coords)
    attn = np.asarray(attn)

    if stride is None:
        stride = infer_stride_from_coords(coords)

    x = coords[:, 0]
    y = coords[:, 1]

    x0 = int(x.min())
    y0 = int(y.min())

    gx = ((x - x0) / stride).round().astype(int)
    gy = ((y - y0) / stride).round().astype(int)

    W = int(gx.max()) + 1
    H = int(gy.max()) + 1

    grid = np.full((H, W), np.nan, dtype=np.float32)
    count = np.zeros((H, W), dtype=np.int32)

    for xx, yy, aa in zip(gx, gy, attn):
        if np.isnan(aa):
            continue
        if np.isnan(grid[yy, xx]):
            grid[yy, xx] = aa
        else:
            grid[yy, xx] += aa
        count[yy, xx] += 1

    mask = count > 0
    grid[mask] = grid[mask] / count[mask]

    return grid, x0, y0, stride


# =========================================================
# 8. 浣滃浘
# =========================================================
def plot_attention_heatmap(grid, save_path, title):
    plt.figure(figsize=(8, 8))
    cmap = plt.cm.jet.copy()
    cmap.set_bad(color="white")

    plt.imshow(grid, cmap=cmap, interpolation="nearest")
    plt.colorbar(label="Attention score")
    plt.title(title)
    plt.xlabel("Patch grid X")
    plt.ylabel("Patch grid Y")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


# =========================================================
# 9. 涓荤▼搴?# =========================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--patient_id", type=str, required=True)
    parser.add_argument("--fold_id", type=int, required=True, help="1~5")

    parser.add_argument(
        "--feature_root",
        type=str,
        default="/path/to/patch_features"
    )
    parser.add_argument(
        "--ckpt_path",
        type=str,
        required=True
    )
    parser.add_argument(
        "--clinical_path",
        type=str,
        default="/path/to/clinical_table.xlsx"
    )
    parser.add_argument(
        "--cell_feat_path",
        type=str,
        default="/path/to/patient_cell_features.csv"
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        required=True
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # 1) 鏁版嵁琛ㄤ笌鏍囧噯鍖栧櫒
    df, cli_cols, cell_cols, group_names, group_slices, group_dims = prepare_merged_dataframe(
        args.clinical_path,
        args.cell_feat_path
    )
    train_df, val_df, cli_std, cell_std = get_fold_standardizers(
        df, cli_cols, cell_cols, fold_id=args.fold_id, random_state=42, n_splits=5
    )

    pid = normalize_id(args.patient_id)
    row = df[df["ID"] == pid]
    if len(row) == 0:
        raise ValueError(f"Patient ID not found in merged dataframe: {pid}")
    row = row.iloc[0]

    cli_np = row[cli_cols].values.astype(np.float32)
    cli_np = cli_std.transform_array(cli_np)

    cell_np = row[cell_cols].values.astype(np.float32)
    cell_np = cell_std.transform_array(cell_np)

    # 2) 璇诲彇 patch 鐗瑰緛涓庡潗鏍?    case_dir = Path(args.feature_root) / pid
    feats, coords, meta, feat_dir = load_resnet_mmap_case_with_coords(case_dir)

    print("=" * 80)
    print(f"Patient ID   : {pid}")
    print(f"Fold ID      : {args.fold_id}")
    print(f"Feature dir  : {feat_dir}")
    print(f"Patch count  : {feats.shape[0]}")
    print(f"Feature dim  : {feats.shape[1]}")
    print(f"Coords shape : {coords.shape}")
    print("=" * 80)

    # 3) 鍔犺浇妯″瀷骞跺鍑轰笁绫?attention
    model, ckpt = build_model_from_ckpt(args.ckpt_path, d_img=feats.shape[1], device=args.device)

    attn_path, attn_cli2path, attn_cell2path = extract_guided_attentions(
        model=model,
        feats_np=feats,
        cli_np=cli_np,
        cell_np=cell_np,
        group_slices=group_slices,
        device=args.device
    )

    # 4) 缁熶竴杞?percentile锛屾洿閫傚悎灞曠ず
    pct_path = to_percentile(attn_path)
    pct_cli2path = to_percentile(attn_cli2path)
    pct_cell2path = to_percentile(attn_cell2path)

    # 5) 淇濆瓨琛?    df_scores = pd.DataFrame({
        "x": coords[:, 0],
        "y": coords[:, 1],
        "pathology_self_attention": attn_path,
        "clinical_guided_pathology_attention": attn_cli2path,
        "cell_guided_pathology_attention": attn_cell2path,
        "pathology_self_percentile": pct_path,
        "clinical_guided_percentile": pct_cli2path,
        "cell_guided_percentile": pct_cell2path,
    })
    csv_path = os.path.join(args.out_dir, f"{pid}_guided_patch_attention_scores.csv")
    df_scores.to_csv(csv_path, index=False)

    # 6) 鐢熸垚涓夊紶鐑浘
    grid_path, x0, y0, stride = make_attention_grid(coords, pct_path)
    grid_cli, _, _, _ = make_attention_grid(coords, pct_cli2path, stride=stride)
    grid_cell, _, _, _ = make_attention_grid(coords, pct_cell2path, stride=stride)

    print(f"Inferred stride: {stride}")
    print(f"Grid shape     : {grid_path.shape}")

    out_path = os.path.join(args.out_dir, f"{pid}_pathology_self_percentile.png")
    out_cli = os.path.join(args.out_dir, f"{pid}_clinical_guided_percentile.png")
    out_cell = os.path.join(args.out_dir, f"{pid}_cell_guided_percentile.png")

    plot_attention_heatmap(
        grid_path,
        out_path,
        title=f"{pid} | Pathology self-attention percentile map"
    )
    plot_attention_heatmap(
        grid_cli,
        out_cli,
        title=f"{pid} | Clinical-guided pathology attention percentile map"
    )
    plot_attention_heatmap(
        grid_cell,
        out_cell,
        title=f"{pid} | Morphology-guided pathology attention percentile map"
    )

    meta_out = {
        "patient_id": pid,
        "fold_id": args.fold_id,
        "patch_count": int(feats.shape[0]),
        "feature_dim": int(feats.shape[1]),
        "grid_shape": [int(grid_path.shape[0]), int(grid_path.shape[1])],
        "x0": int(x0),
        "y0": int(y0),
        "stride": int(stride),
        "ckpt_path": args.ckpt_path,
        "clinical_cols": cli_cols,
        "cell_cols_count": len(cell_cols),
        "cell_group_names": group_names,
        "group_slices": group_slices,
    }
    with open(os.path.join(args.out_dir, f"{pid}_guided_attention_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta_out, f, ensure_ascii=False, indent=2)

    print("\nDone.")
    print(f"Saved CSV       : {csv_path}")
    print(f"Saved pathology : {out_path}")
    print(f"Saved clinical  : {out_cli}")
    print(f"Saved cell      : {out_cell}")


if __name__ == "__main__":
    main()
