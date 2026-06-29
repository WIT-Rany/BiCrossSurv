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
    扫描:
    tiff_all_patch_features_ssl/
      P001/
        Slide_A/
          features_resnet50_fp16.mmap
          meta.json
    返回:
      {
        patient_id: [slide_dir1, slide_dir2, ...]
      }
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


def infer_mmap_shape(meta_path, mmap_path, expected_dim=2048):
    """
    尽量从 meta.json 读 shape；
    如果没有，就用文件大小和 expected_dim 反推。
    """
    n_patches = None
    feat_dim = None

    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if isinstance(meta, dict):
                if "shape" in meta and isinstance(meta["shape"], (list, tuple)) and len(meta["shape"]) == 2:
                    n_patches, feat_dim = int(meta["shape"][0]), int(meta["shape"][1])
                if n_patches is None:
                    n_patches = meta.get("n_patches", meta.get("num_patches", None))
                if feat_dim is None:
                    feat_dim = meta.get("feat_dim", meta.get("feature_dim", None))
        except Exception:
            pass

    if feat_dim is None:
        feat_dim = expected_dim

    if n_patches is None:
        bytes_size = os.path.getsize(mmap_path)
        # float16 = 2 bytes
        n_patches = bytes_size // (2 * feat_dim)

    return int(n_patches), int(feat_dim)


class FeatureStandardizer:
    """
    只用训练集拟合 mean/std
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


class ProstateMMAPSurvDataset(Dataset):
    """
    一个样本 = 一个病人
    输入:
      - patch-level SSL image features (mmap)
      - patient-level cell features
      - patient-level clinical features
    """
    def __init__(
        self,
        df,
        image_index,
        cli_cols,
        cell_cols,
        cli_std,
        cell_std,
        max_patches=256,
        training=True,
        expected_feat_dim=2048,
        mmap_name="features_resnet50_fp16.mmap"
    ):
        self.df = df.reset_index(drop=True).copy()
        self.image_index = image_index
        self.cli_cols = cli_cols
        self.cell_cols = cell_cols
        self.cli_std = cli_std
        self.cell_std = cell_std
        self.max_patches = max_patches
        self.training = training
        self.expected_feat_dim = expected_feat_dim
        self.mmap_name = mmap_name

    def __len__(self):
        return len(self.df)

    def _load_one_slide_mmap(self, slide_dir):
        mmap_path = os.path.join(slide_dir, self.mmap_name)
        meta_path = os.path.join(slide_dir, "meta.json")

        n_patches, feat_dim = infer_mmap_shape(
            meta_path=meta_path,
            mmap_path=mmap_path,
            expected_dim=self.expected_feat_dim
        )

        arr = np.memmap(
            mmap_path,
            mode="r",
            dtype=np.float16,
            shape=(n_patches, feat_dim)
        )
        return arr

    def _sample_indices(self, n_total):
        if n_total <= self.max_patches:
            return np.arange(n_total)

        if self.training:
            return np.random.choice(n_total, self.max_patches, replace=False)
        else:
            # 验证时固定均匀采样
            return np.linspace(0, n_total - 1, self.max_patches, dtype=int)

    def _load_patient_img_features(self, patient_id):
        slide_dirs = self.image_index[patient_id]
        feats = []

        for sdir in slide_dirs:
            arr = self._load_one_slide_mmap(sdir)  # memmap [N, D]
            arr = np.asarray(arr, dtype=np.float32)
            feats.append(arr)

        feat_all = np.concatenate(feats, axis=0)  # [N_total, D]
        idx = self._sample_indices(len(feat_all))
        feat_all = feat_all[idx]
        return feat_all.astype(np.float32)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        pid = normalize_id(row["ID"])

        img_patches = self._load_patient_img_features(pid)  # [N, D_img]
        cli_feat = self.cli_std.transform_row(row)
        cell_feat = self.cell_std.transform_row(row)

        time = float(row["time"])
        event = float(row["status"])

        return {
            "patient_id": pid,
            "img_patches": torch.tensor(img_patches, dtype=torch.float32),
            "cli_feat": torch.tensor(cli_feat, dtype=torch.float32),
            "cell_feat": torch.tensor(cell_feat, dtype=torch.float32),
            "time": torch.tensor(time, dtype=torch.float32),
            "event": torch.tensor(event, dtype=torch.float32),
        }


def surv_collate_fn(batch):
    batch_size = len(batch)
    max_n = max(item["img_patches"].shape[0] for item in batch)
    d_img = batch[0]["img_patches"].shape[1]

    img_patches = torch.zeros(batch_size, max_n, d_img, dtype=torch.float32)
    patch_mask = torch.zeros(batch_size, max_n, dtype=torch.bool)

    cli_feat = []
    cell_feat = []
    time = []
    event = []
    patient_id = []

    for i, item in enumerate(batch):
        n = item["img_patches"].shape[0]
        img_patches[i, :n] = item["img_patches"]
        patch_mask[i, :n] = True

        cli_feat.append(item["cli_feat"])
        cell_feat.append(item["cell_feat"])
        time.append(item["time"])
        event.append(item["event"])
        patient_id.append(item["patient_id"])

    return {
        "patient_id": patient_id,
        "img_patches": img_patches,            # [B,N,D_img]
        "patch_mask": patch_mask,              # [B,N]
        "cli_feat": torch.stack(cli_feat, 0),  # [B,D_cli]
        "cell_feat": torch.stack(cell_feat, 0),# [B,D_cell]
        "time": torch.stack(time, 0),          # [B]
        "event": torch.stack(event, 0),        # [B]
    }
