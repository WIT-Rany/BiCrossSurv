import os
import sys
import random
import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.append(CURRENT_DIR)

from models.end2end_multimodal_surv import MultiModalEnd2EndSurv, cox_ph_loss
from datasets.prostate_end2end_dataset import (
    read_table,
    normalize_id,
    map_t_stage,
    build_patch_index,
    FeatureStandardizer,
    ProstateEnd2EndDataset,
    surv_collate_fn,
)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def find_col(df, candidates):
    cols_lower = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        cand_lower = str(cand).strip().lower()
        if cand_lower in cols_lower:
            return cols_lower[cand_lower]
    return None


@torch.no_grad()
def concordance_index_torch(risk, time, event):
    """
    绠€鍖栫増 C-index
    risk 瓒婂ぇ锛岄闄╄秺楂?    """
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


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0

    for batch in loader:
        patch_images = batch["patch_images"].to(device)
        patch_mask = batch["patch_mask"].to(device)
        cli_feat = batch["cli_feat"].to(device)
        cell_feat = batch["cell_feat"].to(device)
        time = batch["time"].to(device)
        event = batch["event"].to(device)

        optimizer.zero_grad()

        risk, _ = model(
            patch_images=patch_images,
            cell_feat=cell_feat,
            cli_feat=cli_feat,
            patch_mask=patch_mask
        )

        loss = cox_ph_loss(risk, time, event)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / max(len(loader), 1)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()

    all_risk = []
    all_time = []
    all_event = []
    total_loss = 0.0

    for batch in loader:
        patch_images = batch["patch_images"].to(device)
        patch_mask = batch["patch_mask"].to(device)
        cli_feat = batch["cli_feat"].to(device)
        cell_feat = batch["cell_feat"].to(device)
        time = batch["time"].to(device)
        event = batch["event"].to(device)

        risk, _ = model(
            patch_images=patch_images,
            cell_feat=cell_feat,
            cli_feat=cli_feat,
            patch_mask=patch_mask
        )

        loss = cox_ph_loss(risk, time, event)
        total_loss += loss.item()

        all_risk.append(risk)
        all_time.append(time)
        all_event.append(event)

    all_risk = torch.cat(all_risk, dim=0)
    all_time = torch.cat(all_time, dim=0)
    all_event = torch.cat(all_event, dim=0)

    c_index = concordance_index_torch(all_risk, all_time, all_event)
    return total_loss / max(len(loader), 1), c_index


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ========= 璺緞 =========
    clinical_path = "/path/to/clinical_table.xlsx"
    cell_feat_path = "/path/to/patient_cell_features.csv"
    patch_root = "/path/to/patch_images"

    save_dir = "outcome/runs_end2end_multimodal"
    os.makedirs(save_dir, exist_ok=True)

    # ========= 璇昏〃 =========
    cli_df = read_table(clinical_path)
    cell_df = read_table(cell_feat_path)

    cli_df["ID"] = cli_df["ID"].map(normalize_id)
    cell_df["ID"] = cell_df["ID"].map(normalize_id)

    print("Clinical columns:", cli_df.columns.tolist())

    # ========= 涓村簥瀛楁鑷姩璇嗗埆 =========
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

    # 淇濊瘉 time/status 鏄爣鍑嗗垪鍚?    if time_col != "time":
        cli_df["time"] = pd.to_numeric(cli_df[time_col], errors="coerce")
    else:
        cli_df["time"] = pd.to_numeric(cli_df["time"], errors="coerce")

    if status_col != "status":
        cli_df["status"] = pd.to_numeric(cli_df[status_col], errors="coerce")
    else:
        cli_df["status"] = pd.to_numeric(cli_df["status"], errors="coerce")

    cli_cols = ["age_num", "T_num", "N_num", "M_num", "gleason_num"]

    # ========= 缁嗚優鐗瑰緛鍒楃瓫閫?=========
    raw_cell_cols = [c for c in cell_df.columns if c != "ID"]

    cell_cols = []
    for c in raw_cell_cols:
        c_low = c.lower()
        if "case_id" in c_low:
            continue
        if c_low in {"id", "patient_id", "slide_id", "case_id"}:
            continue
        cell_cols.append(c)

    print("Num clinical dims:", len(cli_cols))
    print("Num cell dims after initial filtering:", len(cell_cols))
    print("First 20 cell cols:", cell_cols[:20])

    # ========= 鍚堝苟 =========
    print("=" * 80)
    print("Before merge")
    print("Clinical unique patients:", cli_df["ID"].nunique())
    print("Cell unique patients:", cell_df["ID"].nunique())

    df = cli_df.merge(cell_df, on="ID", how="inner")
    print("After cli-cell merge:", df["ID"].nunique())

    # ========= 鍥惧儚鐩綍绱㈠紩 =========
    patch_map = build_patch_index(patch_root)
    print("Patch patients:", len(patch_map))

    df = df[df["ID"].isin(patch_map.keys())].copy()
    print("After intersect with patch root:", df["ID"].nunique())

    # ========= 涓村簥缂哄け濉ˉ =========
    for col in cli_cols:
        if df[col].isna().any():
            med = df[col].median()
            df[col] = df[col].fillna(med)

    # ========= 缁嗚優鐗瑰緛缂哄け澶勭悊 =========
    # 鍏堝垹鎺夌己澶辨瘮渚嬭繃楂樼殑鍒?    keep_cell_cols = []
    drop_cell_cols = []

    for col in cell_cols:
        na_ratio = df[col].isna().mean()
        if na_ratio > 0.30:
            drop_cell_cols.append(col)
        else:
            keep_cell_cols.append(col)

    cell_cols = keep_cell_cols

    # 瀵逛繚鐣欎笅鏉ョ殑缁嗚優鐗瑰緛鍋氫腑浣嶆暟濉ˉ
    for col in cell_cols:
        if df[col].isna().any():
            med = df[col].median()
            df[col] = df[col].fillna(med)

    print("Dropped cell cols with NA ratio > 0.30:", len(drop_cell_cols))
    if len(drop_cell_cols) > 0:
        print("First 20 dropped cols:", drop_cell_cols[:20])

    print("Num cell dims after NA filtering:", len(cell_cols))

    # ========= 鏈€缁堝垹闄ゆ瀬灏戞暟浠嶆湁缂哄け鐨勬牱鏈?=========
    df = df.dropna(subset=["time", "status"] + cli_cols + cell_cols).reset_index(drop=True)

    print("=" * 80)
    print("Final usable patients:", df["ID"].nunique())
    print("Final usable rows:", len(df))

    if len(df) < 20:
        raise ValueError("Usable patients are too few after filtering. Please check data alignment and missing values.")

    # ========= 鍒掑垎 =========
    stratify_col = df["status"] if df["status"].nunique() > 1 else None

    train_df, val_df = train_test_split(
        df,
        test_size=0.2,
        random_state=42,
        stratify=stratify_col
    )

    print("Train patients:", train_df["ID"].nunique())
    print("Val patients:", val_df["ID"].nunique())

    # ========= 鏍囧噯鍖栵紙鍙湪璁粌闆嗘嫙鍚堬級 =========
    cli_std = FeatureStandardizer().fit(train_df, cli_cols)
    cell_std = FeatureStandardizer().fit(train_df, cell_cols)

    train_set = ProstateEnd2EndDataset(
        df=train_df,
        patch_map=patch_map,
        cli_cols=cli_cols,
        cell_cols=cell_cols,
        cli_std=cli_std,
        cell_std=cell_std,
        image_size=224,
        max_patches=128,
        training=True
    )

    val_set = ProstateEnd2EndDataset(
        df=val_df,
        patch_map=patch_map,
        cli_cols=cli_cols,
        cell_cols=cell_cols,
        cli_std=cli_std,
        cell_std=cell_std,
        image_size=224,
        max_patches=128,
        training=False
    )

    train_loader = DataLoader(
        train_set,
        batch_size=4,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        collate_fn=surv_collate_fn
    )

    val_loader = DataLoader(
        val_set,
        batch_size=4,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        collate_fn=surv_collate_fn
    )

    # ========= 妯″瀷 =========
    model = MultiModalEnd2EndSurv(
        d_cell=len(cell_cols),
        d_cli=len(cli_cols),
        d_model=256,
        n_heads=4,
        dropout=0.2,
        pretrained_backbone=False
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)

    best_cindex = -1.0
    best_path = os.path.join(save_dir, "best_model.pt")

    epochs = 30
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_loss, val_cindex = evaluate(model, val_loader, device)

        print(
            f"Epoch [{epoch:02d}/{epochs}] | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_cindex={val_cindex:.4f}"
        )

        if val_cindex > best_cindex:
            best_cindex = val_cindex
            torch.save({
                "model_state_dict": model.state_dict(),
                "cli_cols": cli_cols,
                "cell_cols": cell_cols,
                "best_cindex": best_cindex,
            }, best_path)
            print(f"Saved best model to: {best_path}")

    print("Training done. Best val c-index:", best_cindex)


if __name__ == "__main__":
    main()
