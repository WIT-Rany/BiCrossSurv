import os
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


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
    s = str(x).strip()
    s = s.replace("—", "-").replace("_", "-")
    return s


def map_t_stage(x):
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


def find_col(df, candidates):
    cols_lower = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        cand_lower = str(cand).strip().lower()
        if cand_lower in cols_lower:
            return cols_lower[cand_lower]
    return None


def build_mmap_index(image_root, mmap_name="features_resnet50_fp16.mmap"):
    """
    这里只是为了拿到“哪些患者有图像特征”，从而保证 baseline 和主模型用同一批患者。
    """
    patient_to_slide_dirs = {}

    patient_dirs = [
        os.path.join(image_root, d)
        for d in os.listdir(image_root)
        if os.path.isdir(os.path.join(image_root, d))
    ]

    for pdir in sorted(patient_dirs):
        pid = normalize_id(os.path.basename(pdir))
        slide_dirs = []

        for root, dirs, files in os.walk(pdir):
            if mmap_name in files:
                slide_dirs.append(root)

        if len(slide_dirs) > 0:
            patient_to_slide_dirs[pid] = sorted(slide_dirs)

    return patient_to_slide_dirs


class FeatureStandardizer:
    """
    只在训练集上拟合 mean/std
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


class ProstateTabularSurvDataset(Dataset):
    """
    clinical-only / cell-only 共用
    """
    def __init__(self, df, feat_cols, feat_std):
        self.df = df.reset_index(drop=True).copy()
        self.feat_cols = feat_cols
        self.feat_std = feat_std

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        pid = normalize_id(row["ID"])

        x = self.feat_std.transform_row(row)
        time = float(row["time"])
        event = float(row["status"])

        return {
            "patient_id": pid,
            "feat": torch.tensor(x, dtype=torch.float32),
            "time": torch.tensor(time, dtype=torch.float32),
            "event": torch.tensor(event, dtype=torch.float32),
        }


def tabular_collate_fn(batch):
    feat = torch.stack([item["feat"] for item in batch], dim=0)
    time = torch.stack([item["time"] for item in batch], dim=0)
    event = torch.stack([item["event"] for item in batch], dim=0)
    patient_id = [item["patient_id"] for item in batch]

    return {
        "patient_id": patient_id,
        "feat": feat,
        "time": time,
        "event": event,
    }