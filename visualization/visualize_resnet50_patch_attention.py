import os
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from models.mmap_dualpath_v2_fullbag_surv import MMAPDualPathV2FullBagSurvNet


# =========================================================
# 1. 璇诲彇 ResNet50 mmap 鐗瑰緛 + coords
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
    """
    杩斿洖:
      feats:  [N, D] float32
      coords: [N, 2]
      meta:   dict
      feat_dir: Path
    """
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
# 2. 鍔犺浇妯″瀷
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
# 3. 瀵煎嚭鐥呯悊 patch attention
# =========================================================
@torch.no_grad()
def extract_path_attention(model, feats_np, device="cuda"):
    """
    鍙彇鐥呯悊鍒嗘敮鍐呴儴 attention pooling 鐨?patch 鏉冮噸
    """
    x = torch.from_numpy(feats_np).unsqueeze(0).to(device)   # [1, N, D]
    patch_mask = torch.ones((1, feats_np.shape[0]), dtype=torch.bool, device=device)

    # 渚濊禆浣犲綋鍓嶆ā鍨嬪疄鐜颁腑鐨勫懡鍚?    path_tokens = model.img_proj(x)
    _, attn_path = model.path_pool(path_tokens, patch_mask)

    attn = attn_path.squeeze(0).detach().cpu().numpy().astype(np.float32)  # [N]
    return attn


# =========================================================
# 4. attention 鍒嗘暟鍙樻崲
# =========================================================
def transform_attention_scores(attn, mode="percentile", top_ratio=0.05):
    attn = np.asarray(attn, dtype=np.float32)

    if mode == "raw":
        return attn

    elif mode == "relative_to_mean":
        mean_attn = attn.mean()
        return attn / (mean_attn + 1e-12)

    elif mode == "zscore":
        return (attn - attn.mean()) / (attn.std() + 1e-12)

    elif mode == "percentile":
        order = np.argsort(np.argsort(attn))
        score = order.astype(np.float32) / max(len(attn) - 1, 1)
        return score

    elif mode == "topk_mask":
        k = max(1, int(len(attn) * top_ratio))
        idx = np.argsort(attn)[-k:]
        score = np.full_like(attn, np.nan, dtype=np.float32)
        score[idx] = attn[idx]
        return score

    else:
        raise ValueError(f"Unsupported mode: {mode}")


# =========================================================
# 5. 鍧愭爣杞簩缁寸儹鍥?# =========================================================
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
    """
    杩斿洖:
      grid: [H, W], NaN 琛ㄧず鏃?patch
      x0, y0, stride
    """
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
# 6. 浣滃浘
# =========================================================
def plot_attention_heatmap(grid, save_path, title="Patch attention heatmap"):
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


def plot_attention_scatter(coords, attn, save_path, title="Patch attention scatter"):
    x = coords[:, 0]
    y = coords[:, 1]

    plt.figure(figsize=(8, 8))
    plt.scatter(x, y, c=attn, s=8, cmap="jet")
    plt.gca().invert_yaxis()
    plt.colorbar(label="Attention score")
    plt.title(title)
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


# =========================================================
# 7. 涓荤▼搴?# =========================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--patient_id", type=str, required=True)
    parser.add_argument(
        "--feature_root",
        type=str,
        default="/path/to/patch_features"
    )
    parser.add_argument(
        "--ckpt_path",
        type=str,
        required=True,
        help="e.g. /mnt/.../runs_mmap_dualpath_v2_fullbag_5fold_ddp/fold_1/best_model.pt"
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="./attention_heatmap_output"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--top_ratio",
        type=float,
        default=0.05,
        help="Top ratio for topk_mask heatmap, default=0.05"
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    case_dir = Path(args.feature_root) / args.patient_id
    feats, coords, meta, feat_dir = load_resnet_mmap_case_with_coords(case_dir)

    print("=" * 80)
    print(f"Patient ID   : {args.patient_id}")
    print(f"Feature dir  : {feat_dir}")
    print(f"Patch count  : {feats.shape[0]}")
    print(f"Feature dim  : {feats.shape[1]}")
    print(f"Coords shape : {coords.shape}")
    print("=" * 80)

    model, ckpt = build_model_from_ckpt(args.ckpt_path, d_img=feats.shape[1], device=args.device)
    attn = extract_path_attention(model, feats, device=args.device)

    attn_rel = transform_attention_scores(attn, mode="relative_to_mean")
    attn_z = transform_attention_scores(attn, mode="zscore")
    attn_pct = transform_attention_scores(attn, mode="percentile")
    attn_top = transform_attention_scores(attn, mode="topk_mask", top_ratio=args.top_ratio)

    # 淇濆瓨 patch-level 鍒嗘暟琛?    df_scores = pd.DataFrame({
        "x": coords[:, 0],
        "y": coords[:, 1],
        "attention_raw": attn,
        "attention_rel_mean": attn_rel,
        "attention_zscore": attn_z,
        "attention_percentile": attn_pct,
        "attention_topk_mask": attn_top,
    }).sort_values("attention_raw", ascending=False).reset_index(drop=True)

    csv_path = os.path.join(args.out_dir, f"{args.patient_id}_patch_attention_scores.csv")
    df_scores.to_csv(csv_path, index=False)

    # 鐢熸垚浜岀淮鐑浘
    grid_raw, x0, y0, stride = make_attention_grid(coords, attn)
    grid_rel, _, _, _ = make_attention_grid(coords, attn_rel, stride=stride)
    grid_z, _, _, _ = make_attention_grid(coords, attn_z, stride=stride)
    grid_pct, _, _, _ = make_attention_grid(coords, attn_pct, stride=stride)
    grid_top, _, _, _ = make_attention_grid(coords, attn_top, stride=stride)

    print(f"Inferred stride: {stride}")
    print(f"Grid shape     : {grid_raw.shape}")
    print(f"Raw attention  : min={attn.min():.8f}, max={attn.max():.8f}, mean={attn.mean():.8f}")

    raw_heatmap_path = os.path.join(args.out_dir, f"{args.patient_id}_attention_heatmap_raw.png")
    rel_heatmap_path = os.path.join(args.out_dir, f"{args.patient_id}_attention_heatmap_relmean.png")
    z_heatmap_path = os.path.join(args.out_dir, f"{args.patient_id}_attention_heatmap_zscore.png")
    pct_heatmap_path = os.path.join(args.out_dir, f"{args.patient_id}_attention_heatmap_percentile.png")
    top_heatmap_path = os.path.join(args.out_dir, f"{args.patient_id}_attention_heatmap_top{int(args.top_ratio*100)}.png")
    scatter_path = os.path.join(args.out_dir, f"{args.patient_id}_attention_scatter_raw.png")

    plot_attention_heatmap(
        grid_raw,
        raw_heatmap_path,
        title=f"{args.patient_id} | Raw pathology patch attention"
    )
    plot_attention_heatmap(
        grid_rel,
        rel_heatmap_path,
        title=f"{args.patient_id} | Attention relative to mean"
    )
    plot_attention_heatmap(
        grid_z,
        z_heatmap_path,
        title=f"{args.patient_id} | Attention z-score"
    )
    plot_attention_heatmap(
        grid_pct,
        pct_heatmap_path,
        title=f"{args.patient_id} | Attention percentile map"
    )
    plot_attention_heatmap(
        grid_top,
        top_heatmap_path,
        title=f"{args.patient_id} | Top {int(args.top_ratio*100)}% pathology patches"
    )
    plot_attention_scatter(
        coords,
        attn,
        scatter_path,
        title=f"{args.patient_id} | Pathology patch attention scatter"
    )

    meta_out = {
        "patient_id": args.patient_id,
        "patch_count": int(feats.shape[0]),
        "feature_dim": int(feats.shape[1]),
        "grid_shape": [int(grid_raw.shape[0]), int(grid_raw.shape[1])],
        "x0": int(x0),
        "y0": int(y0),
        "stride": int(stride),
        "ckpt_path": args.ckpt_path,
        "top_ratio": float(args.top_ratio),
    }
    with open(os.path.join(args.out_dir, f"{args.patient_id}_attention_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta_out, f, ensure_ascii=False, indent=2)

    print("\nDone.")
    print(f"Saved CSV            : {csv_path}")
    print(f"Saved raw heatmap    : {raw_heatmap_path}")
    print(f"Saved rel heatmap    : {rel_heatmap_path}")
    print(f"Saved zscore heatmap : {z_heatmap_path}")
    print(f"Saved pct heatmap    : {pct_heatmap_path}")
    print(f"Saved top heatmap    : {top_heatmap_path}")
    print(f"Saved scatter        : {scatter_path}")


if __name__ == "__main__":
    main()
