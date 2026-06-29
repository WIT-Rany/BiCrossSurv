# -*- coding: utf-8 -*-
"""
External survival baselines on the PCa multimodal cohort.

Models supported
----------------
1. deepattnmisl
   Pathology-only attention MIL Cox baseline.
   Input: patient-level full core-biopsy patch features.

2. porpoise_style
   Lightweight PORPOISE-style multimodal Cox baseline.
   Input: pathology patch features + clinical variables + cell morphology features.
   Fusion: pathology attention pooling + tabular MLP + gated fusion.

3. mcat_adapted
   MCAT-adapted multimodal co-attention Cox baseline.
   Input: pathology patch tokens + clinical/cell tokens.
   Fusion: co-attention between pathology tokens and tabular tokens.

Design principle
----------------
This script follows the data preparation, fold splitting, DDP training logic,
Cox loss, and output style of your original:
train_mmap_dualpath_v2_fullbag_surv_5fold_ddp.py

Outputs
-------
For each model:
- fold_k/best_model.pt
- fold_k/best_val_predictions.csv
- oof_predictions_all_folds.csv
- cv_summary.csv

Recommended commands
--------------------
cd .

# MCAT-adapted
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
torchrun --nproc_per_node=1 train_external_survival_baselines_5fold_ddp.py \
  --model_name mcat_adapted \
  --batch_size_per_gpu 4 \
  --use_amp

# PORPOISE-style
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
torchrun --nproc_per_node=1 train_external_survival_baselines_5fold_ddp.py \
  --model_name porpoise_style \
  --batch_size_per_gpu 4 \
  --use_amp

# DeepAttnMISL / ABMIL-Cox
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
torchrun --nproc_per_node=1 train_external_survival_baselines_5fold_ddp.py \
  --model_name deepattnmisl \
  --batch_size_per_gpu 4 \
  --use_amp
"""

import os
import sys
import random
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.distributed as dist

from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.append(CURRENT_DIR)

# Reuse the original project code.
from models.mmap_dualpath_v2_fullbag_surv import cox_ph_loss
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
# 0. General utilities
# =========================================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def is_main_process():
    return (not dist.is_available()) or (not dist.is_initialized()) or dist.get_rank() == 0


def print0(*args, **kwargs):
    if is_main_process():
        print(*args, **kwargs)


def setup_ddp():
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", init_method="env://")
    return local_rank, rank, world_size


def cleanup_ddp():
    if dist.is_available() and dist.is_initialized():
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
# 1. Cell feature grouping, consistent with original script
# =========================================================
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
# 2. Data preparation, consistent with original script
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

    for col in cli_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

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
# 3. Model blocks
# =========================================================
class MaskedAttentionPool(nn.Module):
    def __init__(self, d_model=256, hidden_dim=128, dropout=0.2):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, mask=None):
        # x: [B, N, D]
        scores = self.attn(x).squeeze(-1)  # [B, N]
        if mask is not None:
            mask_value = -1e4 if scores.dtype in (torch.float16, torch.bfloat16) else -1e9
            scores = scores.masked_fill(~mask.bool(), mask_value)
        weights = torch.softmax(scores, dim=1)
        pooled = torch.sum(weights.unsqueeze(-1) * x, dim=1)
        return pooled, weights


class ClinicalTokenizer(nn.Module):
    def __init__(self, num_features, d_model=256, dropout=0.2):
        super().__init__()
        self.num_features = num_features
        self.proj = nn.ModuleList([
            nn.Sequential(
                nn.Linear(1, d_model),
                nn.ReLU(),
                nn.Dropout(dropout),
            ) for _ in range(num_features)
        ])
        self.field_embed = nn.Parameter(torch.randn(num_features, d_model) * 0.02)

    def forward(self, x):
        # x: [B, C]
        tokens = []
        for i in range(self.num_features):
            tok = self.proj[i](x[:, i:i + 1]) + self.field_embed[i].unsqueeze(0)
            tokens.append(tok)
        tokens = torch.stack(tokens, dim=1)  # [B, C, D]
        mask = torch.ones(tokens.shape[:2], device=tokens.device, dtype=torch.bool)
        return tokens, mask


class CellGroupTokenizer(nn.Module):
    def __init__(self, group_dims, d_model=256, dropout=0.2):
        super().__init__()
        self.group_dims = list(group_dims)
        self.proj = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, d_model),
                nn.ReLU(),
                nn.Dropout(dropout),
            ) for dim in self.group_dims
        ])
        self.group_embed = nn.Parameter(torch.randn(len(self.group_dims), d_model) * 0.02)

    def forward(self, x, group_slices):
        # x: [B, total_cell_dim]
        tokens = []
        for i, (start, end) in enumerate(group_slices):
            tok = self.proj[i](x[:, start:end]) + self.group_embed[i].unsqueeze(0)
            tokens.append(tok)
        tokens = torch.stack(tokens, dim=1)  # [B, G, D]
        mask = torch.ones(tokens.shape[:2], device=tokens.device, dtype=torch.bool)
        return tokens, mask


class TabularTokenizer(nn.Module):
    """Clinical tokens + cell morphology group tokens."""
    def __init__(self, num_clinical, cell_group_dims, d_model=256, dropout=0.2):
        super().__init__()
        self.clinical_tokenizer = ClinicalTokenizer(num_clinical, d_model=d_model, dropout=dropout)
        self.cell_tokenizer = CellGroupTokenizer(cell_group_dims, d_model=d_model, dropout=dropout)

    def forward(self, cli_feat, cell_feat, group_slices):
        cli_tokens, cli_mask = self.clinical_tokenizer(cli_feat)
        cell_tokens, cell_mask = self.cell_tokenizer(cell_feat, group_slices)
        tokens = torch.cat([cli_tokens, cell_tokens], dim=1)
        mask = torch.cat([cli_mask, cell_mask], dim=1)
        return tokens, mask


class CrossAttentionBlock(nn.Module):
    def __init__(self, d_model=256, n_heads=4, dropout=0.2):
        super().__init__()
        self.attn_ab = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.attn_ba = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_a1 = nn.LayerNorm(d_model)
        self.norm_b1 = nn.LayerNorm(d_model)
        self.ffn_a = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_model * 2, d_model))
        self.ffn_b = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_model * 2, d_model))
        self.norm_a2 = nn.LayerNorm(d_model)
        self.norm_b2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, a, b, mask_a=None, mask_b=None):
        # a attends to b, and b attends to a.
        key_padding_b = None if mask_b is None else ~mask_b.bool()
        key_padding_a = None if mask_a is None else ~mask_a.bool()

        a2, attn_ab = self.attn_ab(query=a, key=b, value=b, key_padding_mask=key_padding_b, need_weights=True)
        b2, attn_ba = self.attn_ba(query=b, key=a, value=a, key_padding_mask=key_padding_a, need_weights=True)

        a = self.norm_a1(a + self.dropout(a2))
        b = self.norm_b1(b + self.dropout(b2))
        a = self.norm_a2(a + self.dropout(self.ffn_a(a)))
        b = self.norm_b2(b + self.dropout(self.ffn_b(b)))
        return a, b, attn_ab, attn_ba


# =========================================================
# 4. Baseline models
# =========================================================
class DeepAttnMISLCox(nn.Module):
    """Pathology-only attention MIL Cox baseline."""
    def __init__(self, d_img=2048, d_model=256, dropout=0.2):
        super().__init__()
        self.img_proj = nn.Sequential(
            nn.Linear(d_img, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.pool = MaskedAttentionPool(d_model=d_model, hidden_dim=d_model // 2, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, img_patches, cli_feat=None, cell_feat=None, group_slices=None, patch_mask=None):
        path_tokens = self.img_proj(img_patches)
        g_p, attn = self.pool(path_tokens, patch_mask)
        risk = self.head(g_p).squeeze(1)
        return risk, {"g_p": g_p, "attn_path": attn}


class PORPOISEStyleCox(nn.Module):
    """Lightweight PORPOISE-style pathology + tabular gated fusion Cox baseline."""
    def __init__(self, d_img=2048, d_cli=5, d_cell=656, d_model=256, dropout=0.2):
        super().__init__()
        self.img_proj = nn.Sequential(
            nn.Linear(d_img, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.path_pool = MaskedAttentionPool(d_model=d_model, hidden_dim=d_model // 2, dropout=dropout)

        self.tab_mlp = nn.Sequential(
            nn.Linear(d_cli + d_cell, d_model * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2),
            nn.Sigmoid(),
        )

        self.head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, img_patches, cli_feat, cell_feat, group_slices=None, patch_mask=None):
        path_tokens = self.img_proj(img_patches)
        g_p, attn = self.path_pool(path_tokens, patch_mask)
        tab = torch.cat([cli_feat, cell_feat], dim=1)
        g_tab = self.tab_mlp(tab)
        fused_raw = torch.cat([g_p, g_tab], dim=1)
        fused = fused_raw * self.gate(fused_raw)
        risk = self.head(fused).squeeze(1)
        return risk, {"g_p": g_p, "g_tab": g_tab, "fused": fused, "attn_path": attn}


class MCATAdaptedCox(nn.Module):
    """MCAT-adapted co-attention Cox baseline.

    Pathology patch tokens interact with tabular tokens, where tabular tokens are
    constructed from five clinical variables plus semantic cell morphology groups.
    """
    def __init__(self, d_img=2048, d_cli=5, d_cell=656, cell_group_dims=None, d_model=256, n_heads=4, dropout=0.2):
        super().__init__()
        if cell_group_dims is None:
            raise ValueError("cell_group_dims must be provided for MCATAdaptedCox.")

        self.img_proj = nn.Sequential(
            nn.Linear(d_img, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.tab_tokenizer = TabularTokenizer(d_cli, cell_group_dims, d_model=d_model, dropout=dropout)
        self.coattn = CrossAttentionBlock(d_model=d_model, n_heads=n_heads, dropout=dropout)

        self.path_pool = MaskedAttentionPool(d_model=d_model, hidden_dim=d_model // 2, dropout=dropout)
        self.tab_pool = MaskedAttentionPool(d_model=d_model, hidden_dim=d_model // 2, dropout=dropout)

        self.head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, img_patches, cli_feat, cell_feat, group_slices, patch_mask=None):
        path_tokens = self.img_proj(img_patches)
        tab_tokens, tab_mask = self.tab_tokenizer(cli_feat, cell_feat, group_slices)

        tab_updated, path_updated, attn_tab2path, attn_path2tab = self.coattn(
            a=tab_tokens,
            b=path_tokens,
            mask_a=tab_mask,
            mask_b=patch_mask,
        )

        g_tab, attn_tab_pool = self.tab_pool(tab_updated, tab_mask)
        g_path, attn_path_pool = self.path_pool(path_updated, patch_mask)
        fused = torch.cat([g_path, g_tab], dim=1)
        risk = self.head(fused).squeeze(1)
        return risk, {
            "g_path": g_path,
            "g_tab": g_tab,
            "fused": fused,
            "attn_tab2path": attn_tab2path,
            "attn_path2tab": attn_path2tab,
            "attn_path_pool": attn_path_pool,
            "attn_tab_pool": attn_tab_pool,
        }




class MMAIInspiredCox(nn.Module):
    """MMAI-inspired pathology + clinical Cox baseline.

    This is not the original MMAI implementation. It is a reproducible
    pathology-clinical fusion baseline inspired by the MMAI idea:
    digital pathology + clinical variables -> survival risk.

    Input used:
    - img_patches: patient-level full-bag pathology patch features
    - cli_feat: five clinical variables
    - cell_feat is ignored intentionally
    """
    def __init__(self, d_img=2048, d_cli=5, d_model=256, dropout=0.2):
        super().__init__()
        self.img_proj = nn.Sequential(
            nn.Linear(d_img, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.path_pool = MaskedAttentionPool(
            d_model=d_model,
            hidden_dim=d_model // 2,
            dropout=dropout,
        )

        self.clinical_mlp = nn.Sequential(
            nn.Linear(d_cli, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # A lightweight gated fusion, similar in spirit to multimodal fusion heads.
        self.gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2),
            nn.Sigmoid(),
        )

        self.head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, img_patches, cli_feat, cell_feat=None, group_slices=None, patch_mask=None):
        path_tokens = self.img_proj(img_patches)
        g_path, attn_path = self.path_pool(path_tokens, patch_mask)
        g_cli = self.clinical_mlp(cli_feat)

        fused_raw = torch.cat([g_path, g_cli], dim=1)
        fused = fused_raw * self.gate(fused_raw)
        risk = self.head(fused).squeeze(1)
        return risk, {
            "g_path": g_path,
            "g_cli": g_cli,
            "fused": fused,
            "attn_path": attn_path,
        }


# =========================================================
# 5. Training and evaluation
# =========================================================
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
                patch_mask=patch_mask,
            )
            loss = cox_ph_loss(risk, time, event)

        if use_amp:
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        total_loss += loss.item()
        total_steps += 1

    loss_tensor = torch.tensor([total_loss, total_steps], dtype=torch.float64, device=device)
    dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
    mean_loss = float(loss_tensor[0].item() / max(loss_tensor[1].item(), 1.0))
    return mean_loss


@torch.no_grad()
def evaluate(model, loader, device, rank, world_size, group_slices, use_amp=False):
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
                patch_mask=patch_mask,
            )
            loss = cox_ph_loss(risk, time, event)

        local_loss += loss.item()
        local_steps += 1
        local_ids.extend(batch["patient_id"])
        local_time.extend(time.cpu().numpy().tolist())
        local_event.extend(event.cpu().numpy().tolist())
        local_risk.extend(risk.cpu().numpy().tolist())

    gathered = [None for _ in range(world_size)]
    payload = {
        "ids": local_ids,
        "time": local_time,
        "event": local_event,
        "risk": local_risk,
        "loss_sum": local_loss,
        "steps": local_steps,
    }
    dist.all_gather_object(gathered, payload)

    if rank == 0:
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
            "risk": all_risk,
        })
        pred_df = pred_df.drop_duplicates(subset=["ID"], keep="first").reset_index(drop=True)

        c_index = concordance_index_numpy(
            risk=pred_df["risk"].values,
            time=pred_df["time"].values,
            event=pred_df["status"].values,
        )
        mean_loss = loss_sum / max(steps, 1)
        return mean_loss, c_index, pred_df

    return None, None, None


# =========================================================
# 6. Argument parsing and model factory
# =========================================================
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="mcat_adapted",
                        choices=["mcat_adapted", "porpoise_style", "deepattnmisl", "mmai_inspired"])
    parser.add_argument("--batch_size_per_gpu", type=int, default=4)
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
    parser.add_argument("--save_root", type=str,
                        default="outcome/runs_external_survival_baselines_5fold")
    parser.add_argument("--clinical_path", type=str,
                        default="/path/to/clinical_table.xlsx")
    parser.add_argument("--cell_feat_path", type=str,
                        default="/path/to/patient_cell_features.csv")
    parser.add_argument("--image_root", type=str,
                        default="/path/to/patch_features")
    return parser.parse_args()


def build_model(args, d_cli, d_cell, group_dims):
    if args.model_name == "deepattnmisl":
        return DeepAttnMISLCox(
            d_img=2048,
            d_model=args.d_model,
            dropout=args.dropout,
        )
    if args.model_name == "mmai_inspired":
        return MMAIInspiredCox(
            d_img=2048,
            d_cli=d_cli,
            d_model=args.d_model,
            dropout=args.dropout,
        )
    if args.model_name == "porpoise_style":
        return PORPOISEStyleCox(
            d_img=2048,
            d_cli=d_cli,
            d_cell=d_cell,
            d_model=args.d_model,
            dropout=args.dropout,
        )
    if args.model_name == "mcat_adapted":
        return MCATAdaptedCox(
            d_img=2048,
            d_cli=d_cli,
            d_cell=d_cell,
            cell_group_dims=group_dims,
            d_model=args.d_model,
            n_heads=args.n_heads,
            dropout=args.dropout,
        )
    raise ValueError(args.model_name)


# =========================================================
# 7. Main
# =========================================================
def main():
    args = parse_args()
    local_rank, rank, world_size = setup_ddp()
    device = torch.device(f"cuda:{local_rank}")
    set_seed(args.seed + rank)

    save_dir = os.path.join(args.save_root, args.model_name)
    if rank == 0:
        os.makedirs(save_dir, exist_ok=True)

    print0("=" * 100)
    print0("External survival baseline training")
    print0(f"model_name={args.model_name}")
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

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_scores = []
    oof_list = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(df, df["status"]), start=1):
        print0("\n" + "=" * 100)
        print0(f"Model {args.model_name} | Fold {fold}/5")
        print0("=" * 100)

        fold_dir = os.path.join(save_dir, f"fold_{fold}")
        if rank == 0:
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
            mmap_name="features_resnet50_fp16.mmap",
        )

        val_set = ProstateMMAPFullBagSurvDataset(
            df=val_df,
            image_index=image_index,
            cli_cols=cli_cols,
            cell_cols=cell_cols,
            cli_std=cli_std,
            cell_std=cell_std,
            expected_feat_dim=2048,
            mmap_name="features_resnet50_fp16.mmap",
        )

        train_sampler = DistributedSampler(
            train_set,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            drop_last=False,
        )
        val_sampler = DistributedSampler(
            val_set,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
            drop_last=False,
        )

        train_loader = DataLoader(
            train_set,
            batch_size=args.batch_size_per_gpu,
            sampler=train_sampler,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=(args.num_workers > 0),
            collate_fn=surv_fullbag_collate_fn,
        )

        val_loader = DataLoader(
            val_set,
            batch_size=args.batch_size_per_gpu,
            sampler=val_sampler,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=(args.num_workers > 0),
            collate_fn=surv_fullbag_collate_fn,
        )

        model = build_model(args, d_cli=len(cli_cols), d_cell=len(cell_cols), group_dims=group_dims).to(device)
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

        # Use a slightly larger LR for head if it exists; keep the original optimizer style.
        if hasattr(model.module, "head"):
            head_params = list(model.module.head.parameters())
            head_ids = set(id(p) for p in head_params)
            base_params = [p for p in model.parameters() if id(p) not in head_ids]
            param_groups = [
                {"params": base_params, "lr": args.lr_main},
                {"params": head_params, "lr": args.lr_head},
            ]
        else:
            param_groups = [{"params": model.parameters(), "lr": args.lr_main}]

        optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)
        scaler = torch.cuda.amp.GradScaler(enabled=args.use_amp)

        best_cindex = -1.0
        best_epoch = -1
        best_path = os.path.join(fold_dir, "best_model.pt")
        best_pred_df = None
        patience_counter = 0

        for epoch in range(1, args.epochs + 1):
            train_sampler.set_epoch(epoch)

            train_loss = train_one_epoch(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                scaler=scaler,
                device=device,
                group_slices=group_slices,
                use_amp=args.use_amp,
            )

            val_loss, val_cindex, pred_df = evaluate(
                model=model,
                loader=val_loader,
                device=device,
                rank=rank,
                world_size=world_size,
                group_slices=group_slices,
                use_amp=args.use_amp,
            )

            decision = {
                "improved": False,
                "stop": False,
                "best_cindex": best_cindex,
                "best_epoch": best_epoch,
            }

            if rank == 0:
                print0(
                    f"Model {args.model_name} | Fold {fold} | Epoch [{epoch:02d}/{args.epochs}] | "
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
                        "model_state_dict": model.module.state_dict(),
                        "model_name": args.model_name,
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

            obj_list = [decision]
            dist.broadcast_object_list(obj_list, src=0)
            decision = obj_list[0]

            best_cindex = decision["best_cindex"]
            best_epoch = decision["best_epoch"]

            if decision["stop"]:
                if rank == 0:
                    print0(f"Early stopping on fold {fold} at epoch {epoch}.")
                break

        if rank == 0:
            print0(f"Model {args.model_name} | Fold {fold} best c-index: {best_cindex:.4f} (epoch {best_epoch})")
            fold_scores.append(best_cindex)

            best_pred_df["fold"] = fold
            best_pred_df["model_name"] = args.model_name
            oof_list.append(best_pred_df)
            best_pred_df.to_csv(os.path.join(fold_dir, "best_val_predictions.csv"), index=False)

        dist.barrier()

    if rank == 0:
        mean_c = float(np.mean(fold_scores))
        std_c = float(np.std(fold_scores))

        print0("\n" + "=" * 100)
        print0(f"5-fold results | model={args.model_name}")
        print0("=" * 100)
        for i, s in enumerate(fold_scores, start=1):
            print0(f"Fold {i}: {s:.4f}")
        print0(f"Mean C-index: {mean_c:.4f}")
        print0(f"Std  C-index: {std_c:.4f}")

        oof_df = pd.concat(oof_list, axis=0, ignore_index=True)
        oof_path = os.path.join(save_dir, "oof_predictions_all_folds.csv")
        oof_df.to_csv(oof_path, index=False)

        summary_df = pd.DataFrame({
            "model_name": [args.model_name] * 5,
            "fold": [1, 2, 3, 4, 5],
            "c_index": fold_scores,
        })
        summary_df.loc[len(summary_df)] = [args.model_name, "mean", mean_c]
        summary_df.loc[len(summary_df)] = [args.model_name, "std", std_c]
        summary_path = os.path.join(save_dir, "cv_summary.csv")
        summary_df.to_csv(summary_path, index=False)

        print0(f"\nSaved OOF predictions to: {oof_path}")
        print0(f"Saved summary to: {summary_path}")

    cleanup_ddp()


if __name__ == "__main__":
    main()

