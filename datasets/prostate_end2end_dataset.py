import os
import glob
import random
import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision import transforms


IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def read_table(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in [".xlsx", ".xls"]:
        return pd.read_excel(path)
    if ext == ".csv":
        return pd.read_csv(path)
    if ext == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported table format: {path}")


def normalize_id(x):
    return str(x).strip()


def map_t_stage(x):
    """
    你表里 T 有 3a / 3b / 4 这种情况，先映射成有序数值
    """
    if pd.isna(x):
        return np.nan
    x = str(x).strip().lower()
    stage_map = {
        "1": 1.0, "1a": 1.1, "1b": 1.2, "1c": 1.3,
        "2": 2.0, "2a": 2.1, "2b": 2.2, "2c": 2.3,
        "3": 3.0, "3a": 3.1, "3b": 3.2,
        "4": 4.0
    }
    return stage_map.get(x, np.nan)


def build_patch_index(patch_root):
    """
    默认假设:
      patch_root/
        P001/
            xxx.png
            ...
        P002/
            ...
    或者更深层嵌套都可以，递归找图片
    """
    patch_map = {}
    if not os.path.isdir(patch_root):
        raise FileNotFoundError(patch_root)

    patient_dirs = [
        os.path.join(patch_root, d)
        for d in os.listdir(patch_root)
        if os.path.isdir(os.path.join(patch_root, d))
    ]

    for pdir in patient_dirs:
        pid = os.path.basename(pdir)
        files = []
        for fp in glob.glob(os.path.join(pdir, "**", "*"), recursive=True):
            if os.path.isfile(fp) and os.path.splitext(fp)[1].lower() in IMG_EXTS:
                files.append(fp)

        if len(files) > 0:
            patch_map[normalize_id(pid)] = sorted(files)

    return patch_map


class FeatureStandardizer:
    """
    只对训练集拟合均值方差，然后给 train/val/test 共用
    """
    def __init__(self):
        self.mean = None
        self.std = None
        self.cols = None

    def fit(self, df, cols):
        self.cols = cols
        arr = df[cols].values.astype(np.float32)
        self.mean = arr.mean(axis=0)
        self.std = arr.std(axis=0)
        self.std[self.std < 1e-8] = 1.0
        return self

    def transform_row(self, row):
        arr = row[self.cols].values.astype(np.float32)
        return (arr - self.mean) / self.std


class ProstateEnd2EndDataset(Dataset):
    def __init__(
        self,
        df,
        patch_map,
        cli_cols,
        cell_cols,
        cli_std,
        cell_std,
        image_size=224,
        max_patches=128,
        training=True
    ):
        self.df = df.reset_index(drop=True).copy()
        self.patch_map = patch_map
        self.cli_cols = cli_cols
        self.cell_cols = cell_cols
        self.cli_std = cli_std
        self.cell_std = cell_std
        self.max_patches = max_patches
        self.training = training

        if training:
            self.tf = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
                transforms.ToTensor(),
            ])
        else:
            self.tf = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
            ])

    def __len__(self):
        return len(self.df)

    def _load_patch_images(self, patient_id):
        files = self.patch_map[patient_id]

        if len(files) >= self.max_patches:
            if self.training:
                files = random.sample(files, self.max_patches)
            else:
                files = files[:self.max_patches]

        images = []
        for fp in files:
            img = Image.open(fp).convert("RGB")
            img = self.tf(img)
            images.append(img)

        return torch.stack(images, dim=0)  # [N,3,H,W]

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        pid = normalize_id(row["ID"])

        patch_images = self._load_patch_images(pid)
        cli_feat = torch.tensor(self.cli_std.transform_row(row), dtype=torch.float32)
        cell_feat = torch.tensor(self.cell_std.transform_row(row), dtype=torch.float32)

        time = torch.tensor(float(row["time"]), dtype=torch.float32)
        event = torch.tensor(float(row["status"]), dtype=torch.float32)

        return {
            "patient_id": pid,
            "patch_images": patch_images,   # [N,3,H,W]
            "cli_feat": cli_feat,           # [D_cli]
            "cell_feat": cell_feat,         # [D_cell]
            "time": time,
            "event": event
        }


def surv_collate_fn(batch):
    batch_size = len(batch)
    max_n = max(item["patch_images"].shape[0] for item in batch)
    c, h, w = batch[0]["patch_images"].shape[1:]

    patch_images = torch.zeros(batch_size, max_n, c, h, w, dtype=torch.float32)
    patch_mask = torch.zeros(batch_size, max_n, dtype=torch.bool)

    cli_feat = []
    cell_feat = []
    time = []
    event = []
    patient_id = []

    for i, item in enumerate(batch):
        n = item["patch_images"].shape[0]
        patch_images[i, :n] = item["patch_images"]
        patch_mask[i, :n] = True

        cli_feat.append(item["cli_feat"])
        cell_feat.append(item["cell_feat"])
        time.append(item["time"])
        event.append(item["event"])
        patient_id.append(item["patient_id"])

    return {
        "patient_id": patient_id,
        "patch_images": patch_images,          # [B,N,3,H,W]
        "patch_mask": patch_mask,              # [B,N]
        "cli_feat": torch.stack(cli_feat, 0),  # [B,D_cli]
        "cell_feat": torch.stack(cell_feat, 0),# [B,D_cell]
        "time": torch.stack(time, 0),          # [B]
        "event": torch.stack(event, 0),        # [B]
    }
