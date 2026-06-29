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

from models.image_only_fullbag_surv import MeanPoolFullBagSurvNet, cox_ph_loss
from datasets.prostate_mmap_fullbag_surv_dataset import (
    read_table,
    normalize_id,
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


def prepare_merged_dataframe(clinical_path, cell_feat_path, image_root):
    """
    涓轰簡鍜屼富妯″瀷/concat 淇濇寔鍚?cohort锛?    浠嶇劧瑕佹眰 clinical 鈭?cell 鈭?image 涓夎€呬氦闆?    浣?image-only 妯″瀷鏈韩鍙娇鐢?time/status 鍜?pathology bag
    """
    cli_df = read_table(clinical_path)
    cell_df = read_table(cell_feat_path)

    cli_df["ID"] = cli_df["ID"].map(normalize_id)
    cell_df["ID"] = cell_df["ID"].map(normalize_id)

    print0("Clinical columns:", cli_df.columns.tolist())

    if "time" not in cli_df.columns or "status" not in cli_df.columns:
        raise ValueError("Clinical table must contain 'time' and 'status' columns.")

    cli_df["time"] = pd.to_numeric(cli_df["time"], errors="coerce")
    cli_df["status"] = pd.to_numeric(cli_df["status"], errors="coerce")

    print0("=" * 80)
    print0("Before merge")
    print0("Clinical unique patients:", cli_df["ID"].nunique())
    print0("Cell unique patients:", cell_df["ID"].nunique())

    df = cli_df[["ID", "time", "status"]].merge(
        cell_df[["ID"]].drop_duplicates(),
        on="ID",
        how="inner"
    )
    print0("After cli-cell merge:", df["ID"].nunique())

    image_index = build_mmap_index_fullbag(image_root)
    print0("Image-feature patients:", len(image_index))

    df = df[df["ID"].isin(image_index.keys())].copy()
    print0("After intersect with image feature root:", df["ID"].nunique())

    df = df.dropna(subset=["time", "status"]).reset_index(drop=True)

    print0("=" * 80)
    print0("Final usable patients:", df["ID"].nunique())
    print0("Final usable rows:", len(df))

    return df, image_index


def train_one_epoch(model, loader, optimizer, scaler, device, use_amp=False):
    model.train()
    total_loss = 0.0
    total_steps = 0

    for batch in loader:
        img_patches = batch["img_patches"].to(device, non_blocking=True)
        patch_mask = batch["patch_mask"].to(device, non_blocking=True)
        time = batch["time"].to(device, non_blocking=True)
        event = batch["event"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=use_amp):
            risk, _ = model(
                img_patches=img_patches,
                patch_mask=patch_mask
            )
            loss = cox_ph_loss(risk, time, event)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += loss.item()
        total_steps += 1

    loss_tensor = torch.tensor([total_loss, total_steps], dtype=torch.float64, device=device)
    dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
    mean_loss = float(loss_tensor[0].item() / max(loss_tensor[1].item(), 1.0))
    return mean_loss


@torch.no_grad()
def evaluate(model, loader, device, rank, world_size, use_amp=False):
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
        time = batch["time"].to(device, non_blocking=True)
        event = batch["event"].to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=use_amp):
            risk, _ = model(
                img_patches=img_patches,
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
    return parser.parse_args()


def main():
    args = parse_args()

    local_rank, rank, world_size = setup_ddp()
    device = torch.device(f"cuda:{local_rank}")
    set_seed(args.seed + rank)

    print0("=" * 100)
    print0("DDP setup")
    print0(f"world_size={world_size}, local_rank={local_rank}, rank={rank}, device={device}")
    print0("=" * 100)

    clinical_path = "/path/to/clinical_table.xlsx"
    cell_feat_path = "/path/to/patient_cell_features.csv"
    image_root = "/path/to/patch_features"

    save_dir = "outcome/runs_image_only_mean_fullbag_5fold_ddp"
    os.makedirs(save_dir, exist_ok=True)

    df, image_index = prepare_merged_dataframe(
        clinical_path=clinical_path,
        cell_feat_path=cell_feat_path,
        image_root=image_root
    )

    if len(df) < 50:
        raise ValueError("Too few usable patients. Stop and check alignment.")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    fold_scores = []
    oof_list = []

    dummy_cols = ["dummy"]
    dummy_fit_df = pd.DataFrame({"dummy": [0.0]})
    dummy_std = FeatureStandardizer().fit(dummy_fit_df, dummy_cols)

    for fold, (train_idx, val_idx) in enumerate(skf.split(df, df["status"]), start=1):
        print0("\n" + "=" * 100)
        print0(f"Fold {fold}/5")
        print0("=" * 100)

        fold_dir = os.path.join(save_dir, f"fold_{fold}")
        os.makedirs(fold_dir, exist_ok=True)

        train_df = df.iloc[train_idx].reset_index(drop=True).copy()
        val_df = df.iloc[val_idx].reset_index(drop=True).copy()

        # 澶嶇敤 full-bag dataset锛岄渶瑕佺粰 dummy cli/cell
        train_df["dummy"] = 0.0
        val_df["dummy"] = 0.0

        print0("Train patients:", train_df["ID"].nunique())
        print0("Val patients:", val_df["ID"].nunique())

        train_set = ProstateMMAPFullBagSurvDataset(
            df=train_df,
            image_index=image_index,
            cli_cols=dummy_cols,
            cell_cols=dummy_cols,
            cli_std=dummy_std,
            cell_std=dummy_std,
            expected_feat_dim=2048,
            mmap_name="features_resnet50_fp16.mmap"
        )

        val_set = ProstateMMAPFullBagSurvDataset(
            df=val_df,
            image_index=image_index,
            cli_cols=dummy_cols,
            cell_cols=dummy_cols,
            cli_std=dummy_std,
            cell_std=dummy_std,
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

        model = MeanPoolFullBagSurvNet(
            d_img=2048,
            d_model=256,
            dropout=0.2
        ).to(device)

        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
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
                use_amp=args.use_amp
            )

            val_loss, val_cindex, pred_df = evaluate(
                model=model,
                loader=val_loader,
                device=device,
                rank=rank,
                world_size=world_size,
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
            "fold": [1, 2, 3, 4, 5],
            "c_index": fold_scores
        })
        summary_df.loc[len(summary_df)] = ["mean", mean_c]
        summary_df.loc[len(summary_df)] = ["std", std_c]
        summary_df.to_csv(os.path.join(save_dir, "cv_summary.csv"), index=False)

        print0(f"\nSaved OOF predictions to: {os.path.join(save_dir, 'oof_predictions_all_folds.csv')}")
        print0(f"Saved summary to: {os.path.join(save_dir, 'cv_summary.csv')}")

    cleanup_ddp()


if __name__ == "__main__":
    main()
