import os
import json
import math
import random
import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, Sampler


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


def infer_mmap_shape(meta_path, mmap_path, expected_dim=2048):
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


def build_mmap_index_fullbag(image_root, mmap_name="features_resnet50_fp16.mmap", expected_feat_dim=2048):
    """
    返回:
    patient_to_slides = {
        patient_id: [
            {
                "slide_dir": ...,
                "mmap_path": ...,
                "meta_path": ...,
                "n_patches": ...,
                "feat_dim": ...
            },
            ...
        ]
    }
    """
    patient_to_slides = {}

    patient_dirs = [
        os.path.join(image_root, d)
        for d in os.listdir(image_root)
        if os.path.isdir(os.path.join(image_root, d))
    ]

    for pdir in sorted(patient_dirs):
        pid = normalize_id(os.path.basename(pdir))
        slide_infos = []

        for root, dirs, files in os.walk(pdir):
            if mmap_name in files:
                mmap_path = os.path.join(root, mmap_name)
                meta_path = os.path.join(root, "meta.json")
                n_patches, feat_dim = infer_mmap_shape(
                    meta_path=meta_path,
                    mmap_path=mmap_path,
                    expected_dim=expected_feat_dim
                )
                slide_infos.append({
                    "slide_dir": root,
                    "mmap_path": mmap_path,
                    "meta_path": meta_path,
                    "n_patches": n_patches,
                    "feat_dim": feat_dim
                })

        if len(slide_infos) > 0:
            patient_to_slides[pid] = sorted(slide_infos, key=lambda x: x["slide_dir"])

    return patient_to_slides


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


class ProstateMMAPFullBagSurvDataset(Dataset):
    """
    full-bag 版：
    每个患者使用全部 patch-level SSL 特征
    """
    def __init__(
        self,
        df,
        image_index,
        cli_cols,
        cell_cols,
        cli_std,
        cell_std,
        expected_feat_dim=2048,
        mmap_name="features_resnet50_fp16.mmap"
    ):
        self.df = df.reset_index(drop=True).copy()
        self.image_index = image_index
        self.cli_cols = cli_cols
        self.cell_cols = cell_cols
        self.cli_std = cli_std
        self.cell_std = cell_std
        self.expected_feat_dim = expected_feat_dim
        self.mmap_name = mmap_name

        self.patient_ids = [normalize_id(x) for x in self.df["ID"].tolist()]
        self.bag_lengths = [self._get_patient_bag_length(pid) for pid in self.patient_ids]

    def _get_patient_bag_length(self, patient_id):
        slide_infos = self.image_index[patient_id]
        return int(sum(x["n_patches"] for x in slide_infos))

    def __len__(self):
        return len(self.df)

    def _load_one_slide_mmap(self, slide_info):
        mmap_path = slide_info["mmap_path"]
        n_patches = slide_info["n_patches"]
        feat_dim = slide_info["feat_dim"]

        arr = np.memmap(
            mmap_path,
            mode="r",
            dtype=np.float16,
            shape=(n_patches, feat_dim)
        )
        return np.asarray(arr, dtype=np.float32)

    def _load_patient_img_features(self, patient_id):
        slide_infos = self.image_index[patient_id]
        feats = [self._load_one_slide_mmap(s) for s in slide_infos]
        feat_all = np.concatenate(feats, axis=0).astype(np.float32)
        return feat_all

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        pid = normalize_id(row["ID"])

        img_patches = self._load_patient_img_features(pid)   # [N, 2048]
        cli_feat = self.cli_std.transform_row(row)           # [d_cli]
        cell_feat = self.cell_std.transform_row(row)         # [d_cell]

        time = float(row["time"])
        event = float(row["status"])

        return {
            "patient_id": pid,
            "img_patches": torch.tensor(img_patches, dtype=torch.float32),
            "cli_feat": torch.tensor(cli_feat, dtype=torch.float32),
            "cell_feat": torch.tensor(cell_feat, dtype=torch.float32),
            "time": torch.tensor(time, dtype=torch.float32),
            "event": torch.tensor(event, dtype=torch.float32),
            "bag_len": img_patches.shape[0],
        }


def surv_fullbag_collate_fn(batch):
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
    bag_len = []

    for i, item in enumerate(batch):
        n = item["img_patches"].shape[0]
        img_patches[i, :n] = item["img_patches"]
        patch_mask[i, :n] = True

        cli_feat.append(item["cli_feat"])
        cell_feat.append(item["cell_feat"])
        time.append(item["time"])
        event.append(item["event"])
        patient_id.append(item["patient_id"])
        bag_len.append(item["bag_len"])

    return {
        "patient_id": patient_id,
        "img_patches": img_patches,              # [B, Nmax, 2048]
        "patch_mask": patch_mask,                # [B, Nmax]
        "cli_feat": torch.stack(cli_feat, 0),    # [B, d_cli]
        "cell_feat": torch.stack(cell_feat, 0),  # [B, d_cell]
        "time": torch.stack(time, 0),            # [B]
        "event": torch.stack(event, 0),          # [B]
        "bag_len": torch.tensor(bag_len, dtype=torch.long)
    }


class LengthAwareBatchSampler(Sampler):
    """
    按 bag 长度排序后再分 batch，减少 padding 浪费。
    """
    def __init__(self, lengths, batch_size=2, shuffle=True, drop_last=False, seed=42):
        self.lengths = list(lengths)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __iter__(self):
        n = len(self.lengths)
        indices = list(range(n))
        indices.sort(key=lambda i: self.lengths[i])

        batches = [
            indices[i:i + self.batch_size]
            for i in range(0, n, self.batch_size)
        ]

        if self.drop_last:
            batches = [b for b in batches if len(b) == self.batch_size]

        if self.shuffle:
            rng = random.Random(self.seed + self.epoch)
            rng.shuffle(batches)

        for batch in batches:
            yield batch

    def __len__(self):
        n = len(self.lengths)
        if self.drop_last:
            return n // self.batch_size
        return math.ceil(n / self.batch_size)