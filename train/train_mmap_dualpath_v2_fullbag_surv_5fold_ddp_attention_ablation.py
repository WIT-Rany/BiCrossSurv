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

from models.mmap_dualpath_v2_fullbag_surv import MMAPDualPathV2FullBagSurvNet as BaseMMAPDualPathV2FullBagSurvNet, cox_ph_loss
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


FUSION_MODE_TO_REPS = {
    # Original full Bi-CrossSurv
    "full": ["g_p", "g_c2p", "g_p2c", "g_m2p", "g_p2m"],

    # Ablation requested by the supervisor:
    # attention-based clinical-pathology model
    "clinical_pathology": ["g_p", "g_c2p", "g_p2c"],

    # attention-based cell-pathology model
    "cell_pathology": ["g_p", "g_m2p", "g_p2m"],

    # Optional sanity-check baseline using only global pathology representation
    "pathology_global": ["g_p"],
}


class MMAPDualPathV2FullBagSurvNet(BaseMMAPDualPathV2FullBagSurvNet):
    """
    Minimal ablation wrapper around the original Bi-CrossSurv model.

    It keeps the original encoders, cross-attention blocks, attention pooling,
    training loop and data pipeline unchanged. The only controlled change is the
    final set of patient-level representations concatenated before the MLP risk head.

    Modes:
        full:
            g_p + g_c2p + g_p2c + g_m2p + g_p2m
        clinical_pathology:
            g_p + g_c2p + g_p2c
        cell_pathology:
            g_p + g_m2p + g_p2m
        pathology_global:
            g_p
    """

    def __init__(self, *args, fusion_mode="full", d_model=256, **kwargs):
        super().__init__(*args, d_model=d_model, **kwargs)

        if fusion_mode not in FUSION_MODE_TO_REPS:
            raise ValueError(
                f"Unknown fusion_mode={fusion_mode}. "
                f"Choices: {list(FUSION_MODE_TO_REPS.keys())}"
            )

        self.fusion_mode = fusion_mode
        self.selected_reps = FUSION_MODE_TO_REPS[fusion_mode]
        fusion_in_dim = d_model * len(self.selected_reps)

        # Replace only the input dimension of the original risk head.
        # The remaining hidden layers are kept the same as the original model.
        if not hasattr(self, "head"):
            raise AttributeError("The base model does not have attribute `head`.")

        if isinstance(self.head, torch.nn.Sequential):
            modules = list(self.head.children())
            first_linear_idx = None
            for i, m in enumerate(modules):
                if isinstance(m, torch.nn.Linear):
                    first_linear_idx = i
                    break

            if first_linear_idx is None:
                raise RuntimeError("Cannot find the first Linear layer in self.head.")

            old_first = modules[first_linear_idx]
            modules[first_linear_idx] = torch.nn.Linear(
                fusion_in_dim,
                old_first.out_features,
                bias=(old_first.bias is not None),
            )
            self.head = torch.nn.Sequential(*modules)
        elif isinstance(self.head, torch.nn.Linear):
            self.head = torch.nn.Linear(
                fusion_in_dim,
                self.head.out_features,
                bias=(self.head.bias is not None),
            )
        else:
            raise TypeError(
                f"Unsupported head type: {type(self.head)}. "
                "Please manually adjust the risk head input dimension."
            )

    def forward(self, img_patches, cli_feat, cell_feat, group_slices, patch_mask=None):
        # Pathology branch: patch features -> pathology tokens -> global pathology representation
        path_tokens = self.img_proj(img_patches)
        g_p, attn_path = self.path_pool(path_tokens, patch_mask)

        # Clinical branch: 5 clinical variables -> clinical tokens
        cli_tokens, cli_mask = self.clinical_tokenizer(cli_feat)

        # Cell morphology branch: grouped cell features -> cell tokens
        cell_tokens, cell_mask = self.cell_tokenizer(cell_feat, group_slices)

        # Clinical <-> pathology bidirectional cross-attention
        cli_to_path_seq, path_to_cli_seq, attn_cli2path, attn_path2cli = self.cli_path_block(
            x_a=cli_tokens,
            x_b=path_tokens,
            mask_a=cli_mask,
            mask_b=patch_mask,
        )
        g_c2p, attn_pool_cli = self.cli_pool(cli_to_path_seq, cli_mask)
        g_p2c, attn_pool_p2c = self.path_pool_pc(path_to_cli_seq, patch_mask)

        # Cell <-> pathology bidirectional cross-attention
        cell_to_path_seq, path_to_cell_seq, attn_cell2path, attn_path2cell = self.cell_path_block(
            x_a=cell_tokens,
            x_b=path_tokens,
            mask_a=cell_mask,
            mask_b=patch_mask,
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



def build_cell_group_slices(cell_cols):
    """
    鎸夊垪鍚嶅墠缂€鍋?cell 澶?token 鍒嗙粍
    杩斿洖:
      group_names: list[str]
      group_slices: list[(start,end)]
      group_dims: list[int]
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

    # 閲嶆帓 cell 鍒楅『搴忥紝浣垮悓涓€缁勮繛缁紝渚夸簬 group_slices
    reordered_cell_cols, group_names, group_slices, group_dims = build_cell_group_slices(cell_cols)
    cell_cols = reordered_cell_cols

    print0("Cell group names:", group_names)
    print0("Cell group dims:", group_dims)

    df = df.dropna(subset=["time", "status"] + cli_cols + cell_cols).reset_index(drop=True)

    print0("=" * 80)
    print0("Final usable patients:", df["ID"].nunique())
    print0("Final usable rows:", len(df))

    return df, image_index, cli_cols, cell_cols, group_names, group_slices, group_dims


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
                patch_mask=patch_mask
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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size_per_gpu", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--use_amp", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr_main", type=float, default=5e-5)
    parser.add_argument("--lr_head", type=float, default=1e-4)
    parser.add_argument(
        "--fusion_mode",
        type=str,
        default="full",
        choices=["full", "clinical_pathology", "cell_pathology", "pathology_global"],
        help=(
            "Ablation mode for final fusion: full, clinical_pathology, "
            "cell_pathology, or pathology_global."
        )
    )
    parser.add_argument(
        "--save_root",
        type=str,
        default="outcome/runs_mmap_dualpath_v2_fullbag_attention_path_ablation",
        help="Root directory for attention-path ablation runs."
    )
    return parser.parse_args()


def main():
    args = parse_args()

    local_rank, rank, world_size = setup_ddp()
    device = torch.device(f"cuda:{local_rank}")
    set_seed(args.seed + rank)

    print0("=" * 100)
    print0("DDP setup")
    print0(f"world_size={world_size}, local_rank={local_rank}, rank={rank}, device={device}")
    print0(f"fusion_mode={args.fusion_mode}")
    print0(f"selected_reps={FUSION_MODE_TO_REPS[args.fusion_mode]}")
    print0("=" * 100)

    clinical_path = "/path/to/clinical_table.xlsx"
    cell_feat_path = "/path/to/patient_cell_features.csv"
    image_root = "/path/to/patch_features"

    save_dir = os.path.join(args.save_root, args.fusion_mode)
    os.makedirs(save_dir, exist_ok=True)

    df, image_index, cli_cols, cell_cols, group_names, group_slices, group_dims = prepare_merged_dataframe(
        clinical_path=clinical_path,
        cell_feat_path=cell_feat_path,
        image_root=image_root
    )

    if len(df) < 50:
        raise ValueError("Too few usable patients. Stop and check alignment.")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    fold_scores = []
    oof_list = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(df, df["status"]), start=1):
        print0("\n" + "=" * 100)
        print0(f"Fold {fold}/5")
        print0("=" * 100)

        fold_dir = os.path.join(save_dir, f"fold_{fold}")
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

        train_loader = DataLoader(
            train_set,
            batch_size=args.batch_size_per_gpu,
            sampler=train_sampler,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=(args.num_workers > 0),
            collate_fn=surv_fullbag_collate_fn
        )

        val_loader = DataLoader(
            val_set,
            batch_size=args.batch_size_per_gpu,
            sampler=val_sampler,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=(args.num_workers > 0),
            collate_fn=surv_fullbag_collate_fn
        )

        model = MMAPDualPathV2FullBagSurvNet(
            d_img=2048,
            d_cli=len(cli_cols),
            d_cell=len(cell_cols),
            cell_group_dims=group_dims,
            d_model=256,
            n_heads=4,
            dropout=0.2,
            fusion_mode=args.fusion_mode
        ).to(device)

        # In ablation modes, some attention branches are intentionally not connected to the loss.
        # Therefore DDP must allow unused parameters.
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=(args.fusion_mode != "full"))

        # 缁?head 绋嶅ぇ涓€鐐?lr锛屽叾浠栧眰灏忎竴鐐?lr
        head_params = list(model.module.head.parameters())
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
                rank=rank,
                world_size=world_size,
                group_slices=group_slices,
                use_amp=args.use_amp
            )

            decision = {
                "improved": False,
                "stop": False,
                "best_cindex": best_cindex,
                "best_epoch": best_epoch,
            }

            if rank == 0:
                print0(
                    f"Fold {fold} | Epoch [{epoch:02d}/{args.epochs}] | "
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
                        "cli_cols": cli_cols,
                        "cell_cols": cell_cols,
                        "cell_group_names": group_names,
                        "cell_group_slices": group_slices,
                        "cell_group_dims": group_dims,
                        "fusion_mode": args.fusion_mode,
                        "selected_reps": FUSION_MODE_TO_REPS[args.fusion_mode],
                        "best_cindex": best_cindex,
                        "best_epoch": best_epoch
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
            print0(f"Fold {fold} best c-index: {best_cindex:.4f} (epoch {best_epoch})")
            fold_scores.append(best_cindex)

            best_pred_df["fold"] = fold
            best_pred_df["fusion_mode"] = args.fusion_mode
            best_pred_df["selected_reps"] = "+".join(FUSION_MODE_TO_REPS[args.fusion_mode])
            oof_list.append(best_pred_df)
            best_pred_df.to_csv(os.path.join(fold_dir, "best_val_predictions.csv"), index=False)

        dist.barrier()

    if rank == 0:
        mean_c = float(np.mean(fold_scores))
        std_c = float(np.std(fold_scores))

        print0("\n" + "=" * 100)
        print0("5-fold results")
        print0("=" * 100)
        for i, s in enumerate(fold_scores, start=1):
            print0(f"Fold {i}: {s:.4f}")
        print0(f"Mean C-index: {mean_c:.4f}")
        print0(f"Std  C-index: {std_c:.4f}")

        oof_df = pd.concat(oof_list, axis=0, ignore_index=True)
        oof_df.to_csv(os.path.join(save_dir, "oof_predictions_all_folds.csv"), index=False)

        summary_df = pd.DataFrame({
            "fusion_mode": [args.fusion_mode] * 5,
            "selected_reps": ["+".join(FUSION_MODE_TO_REPS[args.fusion_mode])] * 5,
            "fold": [1, 2, 3, 4, 5],
            "c_index": fold_scores
        })
        summary_df.loc[len(summary_df)] = [args.fusion_mode, "+".join(FUSION_MODE_TO_REPS[args.fusion_mode]), "mean", mean_c]
        summary_df.loc[len(summary_df)] = [args.fusion_mode, "+".join(FUSION_MODE_TO_REPS[args.fusion_mode]), "std", std_c]
        summary_df.to_csv(os.path.join(save_dir, "cv_summary.csv"), index=False)

        print0(f"\nSaved OOF predictions to: {os.path.join(save_dir, 'oof_predictions_all_folds.csv')}")
        print0(f"Saved summary to: {os.path.join(save_dir, 'cv_summary.csv')}")

    cleanup_ddp()


if __name__ == "__main__":
    main()
