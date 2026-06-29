import os
import sys
import random
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.model_selection import StratifiedKFold
from torch.utils.data import Dataset, DataLoader

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.append(CURRENT_DIR)

from models.mmap_dualpath_v2_fullbag_surv import MMAPDualPathV2FullBagSurvNet, cox_ph_loss


# =========================================================
# 1. 鍩虹宸ュ叿
# =========================================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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


def safe_numeric(x):
    return pd.to_numeric(x, errors="coerce")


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
# 2. 缁嗚優鐗瑰緛鍒嗙粍锛堝拰涓绘ā鍨嬩繚鎸佷竴鑷达級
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
# 3. 璇诲彇涓夌 pt 鐗瑰緛
# =========================================================
def load_pt_features(pt_path: Path):
    obj = torch.load(pt_path, map_location="cpu")

    if isinstance(obj, dict):
        if "features" in obj:
            x = obj["features"]
        elif "feat" in obj:
            x = obj["feat"]
        else:
            # 鍏滃簳锛氬彇绗竴涓?tensor
            found = None
            for v in obj.values():
                if torch.is_tensor(v) or isinstance(v, np.ndarray):
                    found = v
                    break
            if found is None:
                raise ValueError(f"No tensor-like feature found in dict: {pt_path}")
            x = found
    else:
        x = obj

    if not torch.is_tensor(x):
        x = torch.as_tensor(x)

    x = x.float()

    if x.ndim == 1:
        x = x.unsqueeze(0)

    if x.ndim != 2:
        raise ValueError(f"Expected 2D feature matrix [N, D], got {tuple(x.shape)} from {pt_path}")

    return x.cpu().numpy().astype(np.float32)


def load_case_features(case_id, encoder_name, feature_root):
    feature_root = Path(feature_root)

    if encoder_name in ["conch", "virchow"]:
        pt_path = feature_root / f"{case_id}.pt"
        if not pt_path.exists():
            raise FileNotFoundError(f"Missing pt file: {pt_path}")
        return load_pt_features(pt_path)

    elif encoder_name == "uni":
        case_dir = feature_root / case_id
        if not case_dir.exists():
            raise FileNotFoundError(f"Missing UNI case dir: {case_dir}")

        pt_files = sorted(case_dir.rglob("*.pt"))
        if len(pt_files) == 0:
            raise FileNotFoundError(f"No .pt found under: {case_dir}")

        return load_pt_features(pt_files[0])

    else:
        raise ValueError(f"Unsupported encoder_name: {encoder_name}")


def infer_feature_dim(df, encoder_name, feature_root):
    for pid in df["ID"].tolist():
        try:
            x = load_case_features(pid, encoder_name, feature_root)
            return int(x.shape[1])
        except Exception:
            continue
    raise RuntimeError("Failed to infer pathology feature dim from all patients.")


# =========================================================
# 4. 鏁版嵁闆?# =========================================================
class ProstatePTFullBagDataset(Dataset):
    def __init__(
        self,
        df,
        cli_cols,
        cell_cols,
        cli_std,
        cell_std,
        encoder_name,
        feature_root,
    ):
        self.df = df.reset_index(drop=True).copy()
        self.cli_cols = list(cli_cols)
        self.cell_cols = list(cell_cols)
        self.cli_std = cli_std
        self.cell_std = cell_std
        self.encoder_name = encoder_name
        self.feature_root = feature_root

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        pid = row["ID"]
        img_patches = load_case_features(pid, self.encoder_name, self.feature_root)  # [N, D]

        cli_feat = row[self.cli_cols].values.astype(np.float32)
        cli_feat = self.cli_std.transform_array(cli_feat)

        cell_feat = row[self.cell_cols].values.astype(np.float32)
        cell_feat = self.cell_std.transform_array(cell_feat)

        time = float(row["time"])
        event = float(row["status"])

        return {
            "patient_id": pid,
            "img_patches": img_patches,
            "cli_feat": cli_feat,
            "cell_feat": cell_feat,
            "time": time,
            "event": event,
        }


def surv_fullbag_collate_fn(batch):
    B = len(batch)
    max_n = max(x["img_patches"].shape[0] for x in batch)
    feat_dim = batch[0]["img_patches"].shape[1]

    img_patches = np.zeros((B, max_n, feat_dim), dtype=np.float32)
    patch_mask = np.zeros((B, max_n), dtype=bool)

    cli_feat = np.stack([x["cli_feat"] for x in batch], axis=0).astype(np.float32)
    cell_feat = np.stack([x["cell_feat"] for x in batch], axis=0).astype(np.float32)
    time = np.array([x["time"] for x in batch], dtype=np.float32)
    event = np.array([x["event"] for x in batch], dtype=np.float32)
    patient_id = [x["patient_id"] for x in batch]

    for i, x in enumerate(batch):
        n = x["img_patches"].shape[0]
        img_patches[i, :n] = x["img_patches"]
        patch_mask[i, :n] = True

    return {
        "patient_id": patient_id,
        "img_patches": torch.from_numpy(img_patches),
        "patch_mask": torch.from_numpy(patch_mask),
        "cli_feat": torch.from_numpy(cli_feat),
        "cell_feat": torch.from_numpy(cell_feat),
        "time": torch.from_numpy(time),
        "event": torch.from_numpy(event),
    }


# =========================================================
# 5. 鍑嗗涓村簥 + 缁嗚優
# =========================================================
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


# =========================================================
# 6. 璁粌 / 楠岃瘉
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

    return total_loss / max(total_steps, 1)


@torch.no_grad()
def evaluate(model, loader, device, group_slices, use_amp=False):
    model.eval()

    all_ids = []
    all_time = []
    all_event = []
    all_risk = []
    loss_list = []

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

        loss_list.append(loss.item())
        all_ids.extend(batch["patient_id"])
        all_time.extend(time.cpu().numpy().tolist())
        all_event.extend(event.cpu().numpy().tolist())
        all_risk.extend(risk.cpu().numpy().tolist())

    pred_df = pd.DataFrame({
        "ID": all_ids,
        "time": all_time,
        "status": all_event,
        "risk": all_risk
    }).drop_duplicates(subset=["ID"], keep="first").reset_index(drop=True)

    c_index = concordance_index_numpy(
        risk=pred_df["risk"].values,
        time=pred_df["time"].values,
        event=pred_df["status"].values
    )
    mean_loss = float(np.mean(loss_list)) if len(loss_list) > 0 else np.nan
    return mean_loss, c_index, pred_df


# =========================================================
# 7. 涓荤▼搴?# =========================================================
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder_name", type=str, required=True, choices=["conch", "uni", "virchow"])
    parser.add_argument("--feature_root", type=str, required=True)

    parser.add_argument("--clinical_path", type=str,
                        default="/path/to/clinical_table.xlsx")
    parser.add_argument("--cell_feat_path", type=str,
                        default="/path/to/patient_cell_features.csv")

    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=4)   # 鎬?batch锛屼笉鏄?per GPU
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--use_amp", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr_main", type=float, default=5e-5)
    parser.add_argument("--lr_head", type=float, default=1e-4)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_gpu = torch.cuda.device_count()

    print("=" * 100)
    print(f"Encoder name : {args.encoder_name}")
    print(f"Feature root : {args.feature_root}")
    print(f"Device       : {device}")
    print(f"Num GPUs     : {n_gpu}")
    print("=" * 100)

    os.makedirs(args.save_dir, exist_ok=True)

    df, cli_cols, cell_cols, group_names, group_slices, group_dims = prepare_merged_dataframe(
        clinical_path=args.clinical_path,
        cell_feat_path=args.cell_feat_path
    )

    # 鍙繚鐣欏湪 feature root 閲屽疄闄呭瓨鍦ㄧ殑鎮ｈ€?    valid_ids = []
    for pid in df["ID"].tolist():
        try:
            _ = load_case_features(pid, args.encoder_name, args.feature_root)
            valid_ids.append(pid)
        except Exception:
            continue

    df = df[df["ID"].isin(valid_ids)].reset_index(drop=True)

    print(f"Final usable patients for {args.encoder_name}: {len(df)}")
    if len(df) < 50:
        raise ValueError("Too few usable patients after feature matching.")

    d_img = infer_feature_dim(df, args.encoder_name, args.feature_root)
    print(f"Inferred pathology feature dim for {args.encoder_name}: {d_img}")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    fold_scores = []
    oof_list = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(df, df["status"]), start=1):
        print("\n" + "=" * 100)
        print(f"Fold {fold}/5")
        print("=" * 100)

        fold_dir = os.path.join(args.save_dir, f"fold_{fold}")
        os.makedirs(fold_dir, exist_ok=True)

        train_df = df.iloc[train_idx].reset_index(drop=True)
        val_df = df.iloc[val_idx].reset_index(drop=True)

        cli_std = FeatureStandardizer().fit(train_df, cli_cols)
        cell_std = FeatureStandardizer().fit(train_df, cell_cols)

        train_set = ProstatePTFullBagDataset(
            df=train_df,
            cli_cols=cli_cols,
            cell_cols=cell_cols,
            cli_std=cli_std,
            cell_std=cell_std,
            encoder_name=args.encoder_name,
            feature_root=args.feature_root,
        )
        val_set = ProstatePTFullBagDataset(
            df=val_df,
            cli_cols=cli_cols,
            cell_cols=cell_cols,
            cli_std=cli_std,
            cell_std=cell_std,
            encoder_name=args.encoder_name,
            feature_root=args.feature_root,
        )

        train_loader = DataLoader(
            train_set,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=(args.num_workers > 0),
            collate_fn=surv_fullbag_collate_fn
        )
        val_loader = DataLoader(
            val_set,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=(args.num_workers > 0),
            collate_fn=surv_fullbag_collate_fn
        )

        model = MMAPDualPathV2FullBagSurvNet(
            d_img=d_img,
            d_cli=len(cli_cols),
            d_cell=len(cell_cols),
            cell_group_dims=group_dims,
            d_model=256,
            n_heads=4,
            dropout=0.2
        ).to(device)

        if n_gpu > 1:
            model = nn.DataParallel(model)

        # 鍒嗗紑 head lr
        model_ref = model.module if hasattr(model, "module") else model
        head_params = list(model_ref.head.parameters())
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
        best_pred_df = None
        patience_counter = 0
        best_path = os.path.join(fold_dir, "best_model.pt")

        for epoch in range(1, args.epochs + 1):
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

            print(
                f"Fold {fold} | Epoch [{epoch:02d}/{args.epochs}] | "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_cindex={val_cindex:.4f}"
            )

            if val_cindex > best_cindex:
                best_cindex = val_cindex
                best_epoch = epoch
                best_pred_df = pred_df.copy()
                patience_counter = 0

                torch.save({
                    "model_state_dict": model_ref.state_dict(),
                    "cli_cols": cli_cols,
                    "cell_cols": cell_cols,
                    "cell_group_names": group_names,
                    "cell_group_slices": group_slices,
                    "cell_group_dims": group_dims,
                    "d_img": d_img,
                    "encoder_name": args.encoder_name,
                    "feature_root": args.feature_root,
                    "best_cindex": best_cindex,
                    "best_epoch": best_epoch
                }, best_path)
                print(f"Saved best model to: {best_path}")
            else:
                patience_counter += 1

            if patience_counter >= args.patience:
                print(f"Early stopping on fold {fold} at epoch {epoch}")
                break

        print(f"Fold {fold} best C-index: {best_cindex:.4f} (epoch {best_epoch})")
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
    oof_df.to_csv(os.path.join(args.save_dir, "oof_predictions_all_folds.csv"), index=False)

    summary_df = pd.DataFrame({
        "fold": [1, 2, 3, 4, 5],
        "c_index": fold_scores
    })
    summary_df.loc[len(summary_df)] = ["mean", mean_c]
    summary_df.loc[len(summary_df)] = ["std", std_c]
    summary_df.to_csv(os.path.join(args.save_dir, "cv_summary.csv"), index=False)

    print(f"\nSaved OOF predictions to: {os.path.join(args.save_dir, 'oof_predictions_all_folds.csv')}")
    print(f"Saved summary to: {os.path.join(args.save_dir, 'cv_summary.csv')}")


if __name__ == "__main__":
    main()
