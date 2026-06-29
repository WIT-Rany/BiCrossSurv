# -*- coding: utf-8 -*-
"""
Bi-CrossSurv fusion-path ablation training script.

Purpose
-------
Run 5-fold survival prediction experiments with different final-fusion variants:

1. pathology_global : [g_p]
2. cli_path         : [g_p, g_c2p, g_p2c]
3. cell_path        : [g_p, g_m2p, g_p2m]
4. full             : [g_p, g_c2p, g_p2c, g_m2p, g_p2m]
5. c2p              : [g_p, g_c2p]
6. p2c              : [g_p, g_p2c]
7. m2p              : [g_p, g_m2p]
8. p2m              : [g_p, g_p2m]

The default 'full' mode should match the original Bi-CrossSurv final fusion logic.

Recommended use
---------------
Run with torchrun, for example:

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
torchrun --nproc_per_node=2 train_bicrosssurv_ablation_fusion_modes.py \
  --fusion_mode cli_path \
  --use_amp

Run a quick loop:

for m in pathology_global cli_path cell_path full c2p p2c m2p p2m; do
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  torchrun --nproc_per_node=2 train_bicrosssurv_ablation_fusion_modes.py \
    --fusion_mode $m \
    --use_amp
 done
"""

import os
import sys
import random
import argparse
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist

from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.append(CURRENT_DIR)

# These imports follow your original project structure.
from models.mmap_dualpath_v2_fullbag_surv import (
    MaskedAttentionPool,
    BidirectionalCrossAttentionBlock,
    ClinicalTokenizer,
    CellTokenizer,
    cox_ph_loss,
)
from datasets.prostate_mmap_fullbag_surv_dataset import (
    read_table,
    normalize_id,
    map_t_stage,
    find_col,
    build_mmap_index_fullbag,
    FeatureStandardizer,
    ProstateMMAPFullBagSurvDataset,
    surv_fullbag_collate_fn,
)


# =========================================================
# 0. Basic utilities
# =========================================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def is_dist_ready():
    return dist.is_available() and dist.is_initialized()


def get_rank():
    return dist.get_rank() if is_dist_ready() else 0


def get_world_size():
    return dist.get_world_size() if is_dist_ready() else 1


def is_main_process():
    return get_rank() == 0


def print0(*args, **kwargs):
    if is_main_process():
        print(*args, **kwargs)


def setup_distributed_if_needed():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        local_rank = int(os.environ["LOCAL_RANK"])
        rank = int(os.environ["RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method="env://")
        device = torch.device(f"cuda:{local_rank}")
        return device, local_rank, rank, world_size

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return device, 0, 0, 1


def cleanup_distributed():
    if is_dist_ready():
        dist.barrier()
        dist.destroy_process_group()


@torch.no_grad()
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
    return num / den if den > 0 else 0.0


# =========================================================
# 1. Cell feature grouping, same as your original training script
# =========================================================
def build_cell_group_slices(cell_cols):
    """
    Group cell features by column-name keywords.
    Returns reordered columns and group metadata used by CellTokenizer.
    """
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
        "rgb", "hsv", "lab", "texture", "entropy", "contrast", "energy",
        "homogeneity", "correlation"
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

    group_names = []
    group_slices = []
    group_dims = []

    ordered = ["spatial_xy", "count_mask", "shape_size", "gray_stats", "color_texture", "other"]

    start = 0
    reordered_cols = []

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
# 2. Data preparation, same logic as original script but path-configurable
# =========================================================
def prepare_merged_dataframe(clinical_path, cell_feat_path, image_root):
    cli_df = read_table(clinical_path)
    cell_df = read_table(cell_feat_path)

    cli_df["ID"] = cli_df["ID"].map(normalize_id)
    cell_df["ID"] = cell_df["ID"].map(normalize_id)

    print0("Clinical columns:", cli_df.columns.tolist())

    age_col = find_col(cli_df, ["Age", "骞撮緞"])
    t_col = find_col(cli_df, ["T"])
    n_col = find_col(cli_df, ["N"])
    m_col = find_col(cli_df, ["M"])
    gleason_col = find_col(cli_df, ["Gleason"])
    time_col = find_col(cli_df, ["time"])
    status_col = find_col(cli_df, ["status"])

    if age_col is None:
        raise ValueError(f"Cannot find Age column. Current columns: {cli_df.columns.tolist()}")
    if t_col is None:
        raise ValueError(f"Cannot find T column. Current columns: {cli_df.columns.tolist()}")
    if n_col is None:
        raise ValueError(f"Cannot find N column. Current columns: {cli_df.columns.tolist()}")
    if m_col is None:
        raise ValueError(f"Cannot find M column. Current columns: {cli_df.columns.tolist()}")
    if gleason_col is None:
        raise ValueError(f"Cannot find Gleason column. Current columns: {cli_df.columns.tolist()}")
    if time_col is None:
        raise ValueError(f"Cannot find time column. Current columns: {cli_df.columns.tolist()}")
    if status_col is None:
        raise ValueError(f"Cannot find status column. Current columns: {cli_df.columns.tolist()}")

    cli_df["age_num"] = pd.to_numeric(cli_df[age_col], errors="coerce")
    cli_df["T_num"] = cli_df[t_col].map(map_t_stage)
    cli_df["N_num"] = pd.to_numeric(cli_df[n_col], errors="coerce")
    cli_df["M_num"] = pd.to_numeric(cli_df[m_col], errors="coerce")
    cli_df["gleason_num"] = pd.to_numeric(cli_df[gleason_col], errors="coerce")
    cli_df["time"] = pd.to_numeric(cli_df[time_col], errors="coerce")
    cli_df["status"] = pd.to_numeric(cli_df[status_col], errors="coerce")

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

    print0("Num clinical dims:", len(cli_cols))
    print0("Num cell dims after initial filtering:", len(cell_cols))
    print0("First 20 raw cell cols:", cell_cols[:20])

    print0("=" * 80)
    print0("Before merge")
    print0("Clinical unique patients:", cli_df["ID"].nunique())
    print0("Cell unique patients:", cell_df["ID"].nunique())

    df = cli_df.merge(cell_df, on="ID", how="inner")
    print0("After cli-cell merge:", df["ID"].nunique())

    image_index = build_mmap_index_fullbag(image_root)
    print0("Image-feature patients:", len(image_index))

    df = df[df["ID"].isin(image_index.keys())].copy()
    print0("After intersect with image feature root:", df["ID"].nunique())

    # clinical fillna
    for col in cli_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    # cell high-NA drop
    keep_cell_cols = []
    drop_cell_cols = []
    for col in cell_cols:
        na_ratio = df[col].isna().mean()
        if na_ratio > 0.30:
            drop_cell_cols.append(col)
        else:
            keep_cell_cols.append(col)
    cell_cols = keep_cell_cols

    for col in cell_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    print0("Dropped cell cols with NA ratio > 0.30:", len(drop_cell_cols))
    print0("Num cell dims after NA filtering:", len(cell_cols))

    reordered_cell_cols, group_names, group_slices, group_dims = build_cell_group_slices(cell_cols)
    cell_cols = reordered_cell_cols

    print0("Cell group names:", group_names)
    print0("Cell group dims:", group_dims)

    df = df.dropna(subset=["time", "status"] + cli_cols + cell_cols).reset_index(drop=True)

    print0("=" * 80)
    print0("Final usable patients:", df["ID"].nunique())
    print0("Final usable rows:", len(df))

    return df, image_index, cli_cols, cell_cols, group_names, group_slices, group_dims


# =========================================================
# 3. Ablation model
# =========================================================
FUSION_MODE_TO_REPS = {
    # Main variants
    "pathology_global": ["g_p"],
    "cli_path": ["g_p", "g_c2p", "g_p2c"],
    "cell_path": ["g_p", "g_m2p", "g_p2m"],
    "full": ["g_p", "g_c2p", "g_p2c", "g_m2p", "g_p2m"],

    # Optional direction-level variants
    "c2p": ["g_p", "g_c2p"],
    "p2c": ["g_p", "g_p2c"],
    "m2p": ["g_p", "g_m2p"],
    "p2m": ["g_p", "g_p2m"],
}


class MMAPDualPathV2FullBagSurvNetAblation(torch.nn.Module):
    """
    Same feature encoders and cross-attention blocks as the original Bi-CrossSurv,
    but the final fusion can be changed through fusion_mode.
    """
    def __init__(
        self,
        d_img: int,
        d_cli: int,
        d_cell: int,
        cell_group_dims,
        d_model: int = 256,
        n_heads: int = 4,
        dropout: float = 0.2,
        fusion_mode: str = "full",
    ):
        super().__init__()
        if fusion_mode not in FUSION_MODE_TO_REPS:
            raise ValueError(f"Unknown fusion_mode={fusion_mode}. Choices: {list(FUSION_MODE_TO_REPS.keys())}")

        self.d_cli = d_cli
        self.d_cell = d_cell
        self.cell_group_dims = cell_group_dims
        self.d_model = d_model
        self.fusion_mode = fusion_mode
        self.selected_reps = FUSION_MODE_TO_REPS[fusion_mode]

        # pathology token projection
        self.img_proj = torch.nn.Sequential(
            torch.nn.Linear(d_img, d_model),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout)
        )

        # pathology global pooling
        self.path_pool = MaskedAttentionPool(
            d_model=d_model,
            hidden_dim=d_model // 2,
            dropout=dropout
        )

        # tokenizers
        self.clinical_tokenizer = ClinicalTokenizer(
            num_clinical_features=d_cli,
            d_model=d_model,
            dropout=dropout
        )

        self.cell_tokenizer = CellTokenizer(
            cell_group_dims=cell_group_dims,
            d_model=d_model,
            dropout=dropout
        )

        # bidirectional cross-attention
        self.cli_path_block = BidirectionalCrossAttentionBlock(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout
        )

        self.cell_path_block = BidirectionalCrossAttentionBlock(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout
        )

        # sequence pooling after bidirectional interaction
        self.cli_pool = MaskedAttentionPool(
            d_model=d_model,
            hidden_dim=d_model // 2,
            dropout=dropout
        )
        self.cell_pool = MaskedAttentionPool(
            d_model=d_model,
            hidden_dim=d_model // 2,
            dropout=dropout
        )
        self.path_pool_pc = MaskedAttentionPool(
            d_model=d_model,
            hidden_dim=d_model // 2,
            dropout=dropout
        )
        self.path_pool_pm = MaskedAttentionPool(
            d_model=d_model,
            hidden_dim=d_model // 2,
            dropout=dropout
        )

        head_in_dim = d_model * len(self.selected_reps)
        self.head = torch.nn.Sequential(
            torch.nn.Linear(head_in_dim, d_model * 2),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(d_model * 2, d_model),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(d_model, 1)
        )

    def forward(self, img_patches, cli_feat, cell_feat, group_slices, patch_mask=None):
        # pathology tokens and global pathology representation
        path_tokens = self.img_proj(img_patches)          # [B, N, D]
        g_p, attn_path = self.path_pool(path_tokens, patch_mask)

        # clinical tokens
        cli_tokens, cli_mask = self.clinical_tokenizer(cli_feat)   # [B, C, D]

        # cell tokens
        cell_tokens, cell_mask = self.cell_tokenizer(cell_feat, group_slices)  # [B, G, D]

        # clinical <-> pathology
        cli_to_path_seq, path_to_cli_seq, attn_cli2path, attn_path2cli = self.cli_path_block(
            x_a=cli_tokens,
            x_b=path_tokens,
            mask_a=cli_mask,
            mask_b=patch_mask
        )
        g_c2p, attn_pool_cli = self.cli_pool(cli_to_path_seq, cli_mask)
        g_p2c, attn_pool_p2c = self.path_pool_pc(path_to_cli_seq, patch_mask)

        # cell <-> pathology
        cell_to_path_seq, path_to_cell_seq, attn_cell2path, attn_path2cell = self.cell_path_block(
            x_a=cell_tokens,
            x_b=path_tokens,
            mask_a=cell_mask,
            mask_b=patch_mask
        )
        g_m2p, attn_pool_cell = self.cell_pool(cell_to_path_seq, cell_mask)
        g_p2m, attn_pool_p2m = self.path_pool_pm(path_to_cell_seq, patch_mask)

        rep_dict = {
            "g_p": g_p,
            "g_c2p": g_c2p,
            "g_p2c": g_p2c,
            "g_m2p": g_m2p,
            "g_p2m": g_p2m,
        }
        fused = torch.cat([rep_dict[k] for k in self.selected_reps], dim=1)
        risk = self.head(fused).squeeze(1)

        aux = {
            "fusion_mode": self.fusion_mode,
            "selected_reps": self.selected_reps,
            "g_p": g_p,
            "g_c2p": g_c2p,
            "g_p2c": g_p2c,
            "g_m2p": g_m2p,
            "g_p2m": g_p2m,
            "attn_path": attn_path,
            "attn_cli2path": attn_cli2path,
            "attn_path2cli": attn_path2cli,
            "attn_cell2path": attn_cell2path,
            "attn_path2cell": attn_path2cell,
            "attn_pool_p2c": attn_pool_p2c,
            "attn_pool_p2m": attn_pool_p2m,
            "fused": fused,
        }
        return risk, aux


# =========================================================
# 4. Train and evaluate
# =========================================================
def reduce_loss_if_needed(total_loss, total_steps, device):
    if not is_dist_ready():
        return total_loss / max(total_steps, 1)
    loss_tensor = torch.tensor([total_loss, total_steps], dtype=torch.float64, device=device)
    dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
    return float(loss_tensor[0].item() / max(loss_tensor[1].item(), 1.0))


def train_one_epoch(model, loader, optimizer, scaler, device, group_slices, use_amp=False):
    model.train()
    total_loss = 0.0
    total_steps = 0

    for batch in loader:
        img_patches = batch["img_patches"].to(device, non_blocking=True)
        patch_mask = batch["patch_mask"].to(device, non_blocking=True)
        cli_feat = batch["cli_feat"].to(device, non_blocking=True)
        cell_feat = batch["cell_feat"].to(device, non_blocking=True)
        time = batch["time"].to(device, non_blocking=True)
        event = batch["event"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=use_amp):
            risk, _ = model(
                img_patches=img_patches,
                cli_feat=cli_feat,
                cell_feat=cell_feat,
                group_slices=group_slices,
                patch_mask=patch_mask
            )
            loss = cox_ph_loss(risk, time, event)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        total_loss += loss.item()
        total_steps += 1

    return reduce_loss_if_needed(total_loss, total_steps, device)


@torch.no_grad()
def evaluate(model, loader, device, group_slices, use_amp=False):
    model.eval()

    local_loss = 0.0
    local_steps = 0

    local_ids = []
    local_time = []
    local_event = []
    local_risk = []

    for batch in loader:
        img_patches = batch["img_patches"].to(device, non_blocking=True)
        patch_mask = batch["patch_mask"].to(device, non_blocking=True)
        cli_feat = batch["cli_feat"].to(device, non_blocking=True)
        cell_feat = batch["cell_feat"].to(device, non_blocking=True)
        time = batch["time"].to(device, non_blocking=True)
        event = batch["event"].to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=use_amp):
            risk, _ = model(
                img_patches=img_patches,
                cli_feat=cli_feat,
                cell_feat=cell_feat,
                group_slices=group_slices,
                patch_mask=patch_mask
            )
            loss = cox_ph_loss(risk, time, event)

        local_loss += loss.item()
        local_steps += 1

        local_ids.extend(batch["patient_id"])
        local_time.extend(time.cpu().numpy().tolist())
        local_event.extend(event.cpu().numpy().tolist())
        local_risk.extend(risk.cpu().numpy().tolist())

    payload = {
        "ids": local_ids,
        "time": local_time,
        "event": local_event,
        "risk": local_risk,
        "loss_sum": local_loss,
        "steps": local_steps,
    }

    if is_dist_ready():
        gathered = [None for _ in range(get_world_size())]
        dist.all_gather_object(gathered, payload)
    else:
        gathered = [payload]

    if is_main_process():
        all_ids = []
        all_time = []
        all_event = []
        all_risk = []
        loss_sum = 0.0
        steps = 0

        for g in gathered:
            all_ids.extend(g["ids"])
            all_time.extend(g["time"])
            all_event.extend(g["event"])
            all_risk.extend(g["risk"])
            loss_sum += g["loss_sum"]
            steps += g["steps"]

        pred_df = pd.DataFrame({
            "ID": all_ids,
            "time": all_time,
            "status": all_event,
            "risk": all_risk
        })
        pred_df = pred_df.drop_duplicates(subset=["ID"], keep="first").reset_index(drop=True)

        c_index = concordance_index_numpy(
            risk=pred_df["risk"].values,
            time=pred_df["time"].values,
            event=pred_df["status"].values
        )
        mean_loss = loss_sum / max(steps, 1)
        return mean_loss, c_index, pred_df

    return None, None, None


# =========================================================
# 5. Main
# =========================================================
def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--fusion_mode", type=str, default="full", choices=list(FUSION_MODE_TO_REPS.keys()))

    parser.add_argument("--clinical_path", type=str,
                        default="/path/to/clinical_table.xlsx")
    parser.add_argument("--cell_feat_path", type=str,
                        default="/path/to/patient_cell_features.csv")
    parser.add_argument("--image_root", type=str,
                        default="/path/to/patch_features")
    parser.add_argument("--save_root", type=str,
                        default="outcome/runs_mmap_dualpath_v2_fullbag_ablation")
    parser.add_argument("--run_name", type=str, default=None)

    parser.add_argument("--batch_size_per_gpu", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--use_amp", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr_main", type=float, default=5e-5)
    parser.add_argument("--lr_head", type=float, default=1e-4)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.2)

    return parser.parse_args()


def main():
    args = parse_args()

    device, local_rank, rank, world_size = setup_distributed_if_needed()
    set_seed(args.seed + rank)

    run_name = args.run_name or args.fusion_mode
    save_dir = os.path.join(args.save_root, run_name)
    if is_main_process():
        os.makedirs(save_dir, exist_ok=True)

    print0("=" * 100)
    print0("Bi-CrossSurv ablation training")
    print0(f"fusion_mode={args.fusion_mode}")
    print0(f"selected_reps={FUSION_MODE_TO_REPS[args.fusion_mode]}")
    print0(f"world_size={world_size}, local_rank={local_rank}, rank={rank}, device={device}")
    print0(f"save_dir={save_dir}")
    print0("=" * 100)

    df, image_index, cli_cols, cell_cols, group_names, group_slices, group_dims = prepare_merged_dataframe(
        clinical_path=args.clinical_path,
        cell_feat_path=args.cell_feat_path,
        image_root=args.image_root,
    )

    if len(df) < 50:
        raise ValueError("Too few usable patients. Stop and check alignment.")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)

    fold_scores = []
    oof_list = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(df, df["status"]), start=1):
        print0("\n" + "=" * 100)
        print0(f"Fusion mode: {args.fusion_mode} | Fold {fold}/5")
        print0("=" * 100)

        fold_dir = os.path.join(save_dir, f"fold_{fold}")
        if is_main_process():
            os.makedirs(fold_dir, exist_ok=True)

        train_df = df.iloc[train_idx].reset_index(drop=True)
        val_df = df.iloc[val_idx].reset_index(drop=True)

        print0("Train patients:", train_df["ID"].nunique())
        print0("Val patients:", val_df["ID"].nunique())

        cli_std = FeatureStandardizer().fit(train_df, cli_cols)
        cell_std = FeatureStandardizer().fit(train_df, cell_cols)

        train_set = ProstateMMAPFullBagSurvDataset(
            df=train_df,
            image_index=image_index,
            cli_cols=cli_cols,
            cell_cols=cell_cols,
            cli_std=cli_std,
            cell_std=cell_std,
            expected_feat_dim=2048,
            mmap_name="features_resnet50_fp16.mmap"
        )

        val_set = ProstateMMAPFullBagSurvDataset(
            df=val_df,
            image_index=image_index,
            cli_cols=cli_cols,
            cell_cols=cell_cols,
            cli_std=cli_std,
            cell_std=cell_std,
            expected_feat_dim=2048,
            mmap_name="features_resnet50_fp16.mmap"
        )

        if world_size > 1:
            train_sampler = DistributedSampler(
                train_set,
                num_replicas=world_size,
                rank=rank,
                shuffle=True,
                drop_last=False
            )
            val_sampler = DistributedSampler(
                val_set,
                num_replicas=world_size,
                rank=rank,
                shuffle=False,
                drop_last=False
            )
        else:
            train_sampler = None
            val_sampler = None

        train_loader = DataLoader(
            train_set,
            batch_size=args.batch_size_per_gpu,
            sampler=train_sampler,
            shuffle=(train_sampler is None),
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=(args.num_workers > 0),
            collate_fn=surv_fullbag_collate_fn
        )

        val_loader = DataLoader(
            val_set,
            batch_size=args.batch_size_per_gpu,
            sampler=val_sampler,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=(args.num_workers > 0),
            collate_fn=surv_fullbag_collate_fn
        )

        model = MMAPDualPathV2FullBagSurvNetAblation(
            d_img=2048,
            d_cli=len(cli_cols),
            d_cell=len(cell_cols),
            cell_group_dims=group_dims,
            d_model=args.d_model,
            n_heads=args.n_heads,
            dropout=args.dropout,
            fusion_mode=args.fusion_mode,
        ).to(device)

        if world_size > 1:
            # find_unused_parameters=True makes this robust for direction-level ablations.
            model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)
            raw_model = model.module
        else:
            raw_model = model

        head_params = list(raw_model.head.parameters())
        head_ids = set(id(p) for p in head_params)
        base_params = [p for p in model.parameters() if id(p) not in head_ids]

        optimizer = torch.optim.AdamW(
            [
                {"params": base_params, "lr": args.lr_main},
                {"params": head_params, "lr": args.lr_head},
            ],
            weight_decay=1e-4
        )

        scaler = torch.cuda.amp.GradScaler(enabled=args.use_amp)

        best_cindex = -1.0
        best_epoch = -1
        best_path = os.path.join(fold_dir, "best_model.pt")
        best_pred_df = None
        patience_counter = 0

        for epoch in range(1, args.epochs + 1):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)

            train_loss = train_one_epoch(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                scaler=scaler,
                device=device,
                group_slices=group_slices,
                use_amp=args.use_amp
            )

            val_loss, val_cindex, pred_df = evaluate(
                model=model,
                loader=val_loader,
                device=device,
                group_slices=group_slices,
                use_amp=args.use_amp
            )

            decision = {
                "improved": False,
                "stop": False,
                "best_cindex": best_cindex,
                "best_epoch": best_epoch,
            }

            if is_main_process():
                print0(
                    f"Fusion {args.fusion_mode} | Fold {fold} | Epoch [{epoch:02d}/{args.epochs}] | "
                    f"train_loss={train_loss:.4f} | "
                    f"val_loss={val_loss:.4f} | "
                    f"val_cindex={val_cindex:.4f}"
                )

                if val_cindex > best_cindex:
                    best_cindex = val_cindex
                    best_epoch = epoch
                    best_pred_df = pred_df.copy()
                    patience_counter = 0
                    decision["improved"] = True
                    decision["best_cindex"] = best_cindex
                    decision["best_epoch"] = best_epoch

                    torch.save({
                        "model_state_dict": raw_model.state_dict(),
                        "fusion_mode": args.fusion_mode,
                        "selected_reps": FUSION_MODE_TO_REPS[args.fusion_mode],
                        "cli_cols": cli_cols,
                        "cell_cols": cell_cols,
                        "cell_group_names": group_names,
                        "cell_group_slices": group_slices,
                        "cell_group_dims": group_dims,
                        "best_cindex": best_cindex,
                        "best_epoch": best_epoch,
                        "args": vars(args),
                    }, best_path)

                    print0(f"Saved best fold model to: {best_path}")
                else:
                    patience_counter += 1
                    decision["best_cindex"] = best_cindex
                    decision["best_epoch"] = best_epoch

                if patience_counter >= args.patience:
                    decision["stop"] = True

            if is_dist_ready():
                obj_list = [decision]
                dist.broadcast_object_list(obj_list, src=0)
                decision = obj_list[0]

            best_cindex = decision["best_cindex"]
            best_epoch = decision["best_epoch"]

            if decision["stop"]:
                print0(f"Early stopping on fusion {args.fusion_mode}, fold {fold} at epoch {epoch}.")
                break

        if is_main_process():
            print0(f"Fusion {args.fusion_mode} | Fold {fold} best c-index: {best_cindex:.4f} (epoch {best_epoch})")
            fold_scores.append(best_cindex)

            best_pred_df["fold"] = fold
            best_pred_df["fusion_mode"] = args.fusion_mode
            oof_list.append(best_pred_df)
            best_pred_df.to_csv(os.path.join(fold_dir, "best_val_predictions.csv"), index=False)

        if is_dist_ready():
            dist.barrier()

    if is_main_process():
        mean_c = float(np.mean(fold_scores))
        std_c = float(np.std(fold_scores))

        print0("\n" + "=" * 100)
        print0(f"5-fold results | fusion_mode={args.fusion_mode}")
        print0("=" * 100)
        for i, s in enumerate(fold_scores, start=1):
            print0(f"Fold {i}: {s:.4f}")
        print0(f"Mean C-index: {mean_c:.4f}")
        print0(f"Std  C-index: {std_c:.4f}")

        oof_df = pd.concat(oof_list, axis=0, ignore_index=True)
        oof_path = os.path.join(save_dir, "oof_predictions_all_folds.csv")
        oof_df.to_csv(oof_path, index=False)

        summary_df = pd.DataFrame({
            "fusion_mode": [args.fusion_mode] * 5,
            "selected_reps": ["+".join(FUSION_MODE_TO_REPS[args.fusion_mode])] * 5,
            "fold": [1, 2, 3, 4, 5],
            "c_index": fold_scores
        })
        summary_df.loc[len(summary_df)] = [args.fusion_mode, "+".join(FUSION_MODE_TO_REPS[args.fusion_mode]), "mean", mean_c]
        summary_df.loc[len(summary_df)] = [args.fusion_mode, "+".join(FUSION_MODE_TO_REPS[args.fusion_mode]), "std", std_c]
        summary_path = os.path.join(save_dir, "cv_summary.csv")
        summary_df.to_csv(summary_path, index=False)

        print0(f"\nSaved OOF predictions to: {oof_path}")
        print0(f"Saved summary to: {summary_path}")

    cleanup_distributed()


if __name__ == "__main__":
    main()


