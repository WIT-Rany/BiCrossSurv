import os
import sys
import random
import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.append(CURRENT_DIR)

from models.image_only_surv import MeanPoolSurvNet, cox_ph_loss
from datasets.prostate_mmap_surv_dataset import (
    read_table,
    normalize_id,
    map_t_stage,
    find_col,
    build_mmap_index,
    FeatureStandardizer,
    ProstateMMAPSurvDataset,
    surv_collate_fn,
)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def concordance_index_torch(risk, time, event):
    risk = risk.detach().cpu().numpy()
    time = time.detach().cpu().numpy()
    event = event.detach().cpu().numpy()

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
    涓轰簡鍜屼富妯″瀷鐢ㄥ悓涓€鎵规偅鑰咃紝杩欓噷浠嶇劧淇濈暀 clinical/cell/image 涓夎€呬氦闆嗐€?    """
    cli_df = read_table(clinical_path)
    cell_df = read_table(cell_feat_path)

    cli_df["ID"] = cli_df["ID"].map(normalize_id)
    cell_df["ID"] = cell_df["ID"].map(normalize_id)

    print("Clinical columns:", cli_df.columns.tolist())

    age_col = find_col(cli_df, ["Age", "骞撮緞"])
    t_col = find_col(cli_df, ["T"])
    n_col = find_col(cli_df, ["N"])
    m_col = find_col(cli_df, ["M"])
    gleason_col = find_col(cli_df, ["Gleason"])
    time_col = find_col(cli_df, ["time"])
    status_col = find_col(cli_df, ["status"])

    if age_col is None or t_col is None or n_col is None or m_col is None or gleason_col is None:
        raise ValueError("Clinical columns not found.")
    if time_col is None or status_col is None:
        raise ValueError("time/status columns not found.")

    cli_df["age_num"] = pd.to_numeric(cli_df[age_col], errors="coerce")
    cli_df["T_num"] = cli_df[t_col].map(map_t_stage)
    cli_df["N_num"] = pd.to_numeric(cli_df[n_col], errors="coerce")
    cli_df["M_num"] = pd.to_numeric(cli_df[m_col], errors="coerce")
    cli_df["gleason_num"] = pd.to_numeric(cli_df[gleason_col], errors="coerce")
    cli_df["time"] = pd.to_numeric(cli_df[time_col], errors="coerce")
    cli_df["status"] = pd.to_numeric(cli_df[status_col], errors="coerce")

    raw_cell_cols = [c for c in cell_df.columns if c != "ID"]
    cell_cols = []
    for c in raw_cell_cols:
        c_low = c.lower()
        if "case_id" in c_low:
            continue
        if c_low in {"id", "patient_id", "slide_id", "case_id"}:
            continue
        cell_cols.append(c)

    print("=" * 80)
    print("Before merge")
    print("Clinical unique patients:", cli_df["ID"].nunique())
    print("Cell unique patients:", cell_df["ID"].nunique())

    df = cli_df.merge(cell_df[["ID"] + cell_cols], on="ID", how="inner")
    print("After cli-cell merge:", df["ID"].nunique())

    image_index = build_mmap_index(image_root)
    print("Image-feature patients:", len(image_index))

    df = df[df["ID"].isin(image_index.keys())].copy()
    print("After intersect with image feature root:", df["ID"].nunique())

    # 涓轰簡涓庝富妯″瀷 cohort 淇濇寔涓€鑷达紝杩欓噷涔熸寜鍚屾牱鏂瑰紡澶勭悊 cell 鐨勯珮缂哄け鍒?    keep_cell_cols = []
    for col in cell_cols:
        if df[col].isna().mean() <= 0.30:
            keep_cell_cols.append(col)
    cell_cols = keep_cell_cols

    for col in cell_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    # image-only 鏈韩涓嶄娇鐢?clinical/cell 鐗瑰緛锛屼絾涓轰簡淇濇寔 cohort 涓€鑷达紝浠嶆部鐢ㄥ悓鏍风殑杩囨护鎬濇兂
    df = df.dropna(subset=["time", "status"]).reset_index(drop=True)

    print("=" * 80)
    print("Final usable patients:", df["ID"].nunique())
    print("Final usable rows:", len(df))

    return df, image_index


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0

    for batch in loader:
        img_patches = batch["img_patches"].to(device)
        patch_mask = batch["patch_mask"].to(device)
        time = batch["time"].to(device)
        event = batch["event"].to(device)

        optimizer.zero_grad()
        risk = model(img_patches, patch_mask)
        loss = cox_ph_loss(risk, time, event)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / max(len(loader), 1)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()

    total_loss = 0.0
    all_risk = []
    all_time = []
    all_event = []
    all_ids = []

    for batch in loader:
        img_patches = batch["img_patches"].to(device)
        patch_mask = batch["patch_mask"].to(device)
        time = batch["time"].to(device)
        event = batch["event"].to(device)

        risk = model(img_patches, patch_mask)
        loss = cox_ph_loss(risk, time, event)
        total_loss += loss.item()

        all_risk.append(risk.cpu())
        all_time.append(time.cpu())
        all_event.append(event.cpu())
        all_ids.extend(batch["patient_id"])

    all_risk = torch.cat(all_risk, dim=0)
    all_time = torch.cat(all_time, dim=0)
    all_event = torch.cat(all_event, dim=0)

    c_index = concordance_index_torch(all_risk, all_time, all_event)

    pred_df = pd.DataFrame({
        "ID": all_ids,
        "time": all_time.numpy(),
        "status": all_event.numpy(),
        "risk": all_risk.numpy()
    })
    return total_loss / max(len(loader), 1), c_index, pred_df


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    clinical_path = "/path/to/clinical_table.xlsx"
    cell_feat_path = "/path/to/patient_cell_features.csv"
    image_root = "/path/to/patch_features"

    save_dir = "outcome/runs_image_only_mean_5fold"
    os.makedirs(save_dir, exist_ok=True)

    df, image_index = prepare_merged_dataframe(clinical_path, cell_feat_path, image_root)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    fold_scores = []
    oof_list = []

    # 杩欓噷闅忎究缁欎竴涓崰浣嶆爣鍑嗗寲鍣紝dataset 闇€瑕侊紝浣?image-only 涓嶄細鐪熺殑鐢?cli/cell
    dummy_cols = ["dummy"]
    dummy_train = pd.DataFrame({"dummy": [0.0]})
    dummy_std = FeatureStandardizer().fit(dummy_train, dummy_cols)

    for fold, (train_idx, val_idx) in enumerate(skf.split(df, df["status"]), start=1):
        print("\n" + "=" * 100)
        print(f"Fold {fold}/5")
        print("=" * 100)

        fold_dir = os.path.join(save_dir, f"fold_{fold}")
        os.makedirs(fold_dir, exist_ok=True)

        train_df = df.iloc[train_idx].reset_index(drop=True).copy()
        val_df = df.iloc[val_idx].reset_index(drop=True).copy()

        # 缁?dataset 鍗犱綅鍒?        train_df["dummy"] = 0.0
        val_df["dummy"] = 0.0

        train_set = ProstateMMAPSurvDataset(
            df=train_df,
            image_index=image_index,
            cli_cols=dummy_cols,
            cell_cols=dummy_cols,
            cli_std=dummy_std,
            cell_std=dummy_std,
            max_patches=256,
            training=True,
            expected_feat_dim=2048,
            mmap_name="features_resnet50_fp16.mmap"
        )

        val_set = ProstateMMAPSurvDataset(
            df=val_df,
            image_index=image_index,
            cli_cols=dummy_cols,
            cell_cols=dummy_cols,
            cli_std=dummy_std,
            cell_std=dummy_std,
            max_patches=256,
            training=False,
            expected_feat_dim=2048,
            mmap_name="features_resnet50_fp16.mmap"
        )

        train_loader = DataLoader(
            train_set, batch_size=8, shuffle=True, num_workers=4, pin_memory=True, collate_fn=surv_collate_fn
        )
        val_loader = DataLoader(
            val_set, batch_size=8, shuffle=False, num_workers=4, pin_memory=True, collate_fn=surv_collate_fn
        )

        model = MeanPoolSurvNet(
            d_img=2048,
            d_model=256,
            dropout=0.2
        ).to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)

        best_cindex = -1.0
        best_epoch = -1
        best_pred_df = None
        best_path = os.path.join(fold_dir, "best_model.pt")

        patience = 8
        patience_counter = 0
        epochs = 40

        for epoch in range(1, epochs + 1):
            train_loss = train_one_epoch(model, train_loader, optimizer, device)
            val_loss, val_cindex, pred_df = evaluate(model, val_loader, device)

            print(
                f"Fold {fold} | Epoch [{epoch:02d}/{epochs}] | "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_cindex={val_cindex:.4f}"
            )

            if val_cindex > best_cindex:
                best_cindex = val_cindex
                best_epoch = epoch
                best_pred_df = pred_df.copy()
                patience_counter = 0

                torch.save({
                    "model_state_dict": model.state_dict(),
                    "best_cindex": best_cindex,
                    "best_epoch": best_epoch,
                }, best_path)
                print(f"Saved best fold model to: {best_path}")
            else:
                patience_counter += 1

            if patience_counter >= patience:
                print(f"Early stopping on fold {fold} at epoch {epoch}.")
                break

        print(f"Fold {fold} best c-index: {best_cindex:.4f} (epoch {best_epoch})")

        fold_scores.append(best_cindex)
        best_pred_df["fold"] = fold
        oof_list.append(best_pred_df)
        best_pred_df.to_csv(os.path.join(fold_dir, "best_val_predictions.csv"), index=False)

    mean_c = float(np.mean(fold_scores))
    std_c = float(np.std(fold_scores))

    print("\n" + "=" * 100)
    print("5-fold results")
    print("=" * 100)
    for i, s in enumerate(fold_scores, start=1):
        print(f"Fold {i}: {s:.4f}")
    print(f"Mean C-index: {mean_c:.4f}")
    print(f"Std  C-index: {std_c:.4f}")

    oof_df = pd.concat(oof_list, axis=0, ignore_index=True)
    oof_df.to_csv(os.path.join(save_dir, "oof_predictions_all_folds.csv"), index=False)

    summary_df = pd.DataFrame({
        "fold": [1, 2, 3, 4, 5],
        "c_index": fold_scores
    })
    summary_df.loc[len(summary_df)] = ["mean", mean_c]
    summary_df.loc[len(summary_df)] = ["std", std_c]
    summary_df.to_csv(os.path.join(save_dir, "cv_summary.csv"), index=False)


if __name__ == "__main__":
    main()
