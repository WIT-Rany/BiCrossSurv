import os
import sys
import random
import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import StratifiedKFold
from torch.utils.data import Dataset, DataLoader

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.append(CURRENT_DIR)

from models.stacking_surv import StackingCoxNet, cox_ph_loss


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


class Standardizer:
    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, x):
        x = np.asarray(x, dtype=np.float32)
        self.mean = x.mean(axis=0)
        self.std = x.std(axis=0)
        self.std[self.std < 1e-8] = 1.0
        return self

    def transform(self, x):
        x = np.asarray(x, dtype=np.float32)
        return (x - self.mean) / self.std


class StackingDataset(Dataset):
    def __init__(self, df, feat_cols, scaler=None):
        self.df = df.reset_index(drop=True).copy()
        self.feat_cols = feat_cols
        self.scaler = scaler

        x = self.df[self.feat_cols].values.astype(np.float32)
        if self.scaler is not None:
            x = self.scaler.transform(x)

        self.x = x
        self.time = self.df["time"].values.astype(np.float32)
        self.event = self.df["status"].values.astype(np.float32)
        self.ids = self.df["ID"].astype(str).tolist()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        return {
            "ID": self.ids[idx],
            "x": torch.tensor(self.x[idx], dtype=torch.float32),
            "time": torch.tensor(self.time[idx], dtype=torch.float32),
            "event": torch.tensor(self.event[idx], dtype=torch.float32),
        }


def stacking_collate_fn(batch):
    return {
        "ID": [item["ID"] for item in batch],
        "x": torch.stack([item["x"] for item in batch], dim=0),
        "time": torch.stack([item["time"] for item in batch], dim=0),
        "event": torch.stack([item["event"] for item in batch], dim=0),
    }


def read_oof(path, risk_name):
    df = pd.read_csv(path)
    required_cols = {"ID", "time", "status", "risk"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"{path} missing required columns: {required_cols - set(df.columns)}")

    df = df[["ID", "time", "status", "risk"]].copy()
    df = df.rename(columns={"risk": risk_name})
    return df


def prepare_stacking_dataframe(
    clinical_oof_path,
    cell_oof_path,
    image_oof_path
):
    cli_df = read_oof(clinical_oof_path, "clinical_risk")
    cell_df = read_oof(cell_oof_path, "cell_risk")
    img_df = read_oof(image_oof_path, "image_risk")

    df = cli_df.merge(cell_df[["ID", "cell_risk"]], on="ID", how="inner")
    df = df.merge(img_df[["ID", "image_risk"]], on="ID", how="inner")

    df = df.dropna().reset_index(drop=True)

    print("=" * 80)
    print("Stacking input dataframe")
    print("Patients:", df["ID"].nunique())
    print("Rows:", len(df))
    print(df.head())

    return df


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0

    for batch in loader:
        x = batch["x"].to(device)
        time = batch["time"].to(device)
        event = batch["event"].to(device)

        optimizer.zero_grad()
        risk = model(x)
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
        x = batch["x"].to(device)
        time = batch["time"].to(device)
        event = batch["event"].to(device)

        risk = model(x)
        loss = cox_ph_loss(risk, time, event)
        total_loss += loss.item()

        all_risk.append(risk.cpu())
        all_time.append(time.cpu())
        all_event.append(event.cpu())
        all_ids.extend(batch["ID"])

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

    # 榛樿鐢?image-only(mean) 鍋?stacking 鐨勫浘鍍忓垎鏀?    clinical_oof_path = "outcome/runs_clinical_only_5fold/oof_predictions_all_folds.csv"
    cell_oof_path = "outcome/runs_cell_only_5fold/oof_predictions_all_folds.csv"
    image_oof_path = "outcome/runs_image_only_mean_5fold/oof_predictions_all_folds.csv"

    save_dir = "outcome/runs_stacking_baseline_5fold"
    os.makedirs(save_dir, exist_ok=True)

    df = prepare_stacking_dataframe(
        clinical_oof_path=clinical_oof_path,
        cell_oof_path=cell_oof_path,
        image_oof_path=image_oof_path
    )

    feat_cols = ["clinical_risk", "cell_risk", "image_risk"]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    fold_scores = []
    oof_list = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(df, df["status"]), start=1):
        print("\n" + "=" * 100)
        print(f"Fold {fold}/5")
        print("=" * 100)

        fold_dir = os.path.join(save_dir, f"fold_{fold}")
        os.makedirs(fold_dir, exist_ok=True)

        train_df = df.iloc[train_idx].reset_index(drop=True)
        val_df = df.iloc[val_idx].reset_index(drop=True)

        print("Train patients:", train_df["ID"].nunique())
        print("Val patients:", val_df["ID"].nunique())

        scaler = Standardizer().fit(train_df[feat_cols].values)

        train_set = StackingDataset(train_df, feat_cols, scaler=scaler)
        val_set = StackingDataset(val_df, feat_cols, scaler=scaler)

        train_loader = DataLoader(
            train_set,
            batch_size=32,
            shuffle=True,
            num_workers=2,
            pin_memory=True,
            collate_fn=stacking_collate_fn
        )
        val_loader = DataLoader(
            val_set,
            batch_size=32,
            shuffle=False,
            num_workers=2,
            pin_memory=True,
            collate_fn=stacking_collate_fn
        )

        model = StackingCoxNet(in_dim=len(feat_cols)).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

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
                    "feat_cols": feat_cols,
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

    print(f"\nSaved OOF predictions to: {os.path.join(save_dir, 'oof_predictions_all_folds.csv')}")
    print(f"Saved summary to: {os.path.join(save_dir, 'cv_summary.csv')}")


if __name__ == "__main__":
    main()
