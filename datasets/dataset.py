"""Portable patient-level feature bags joined by ID, never by row position.

One numeric .npy bag per patient is located by a manifest. Explicit feature
lists exclude outcomes from predictors. See docs/data_format.md.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from .prostate_mmap_fullbag_surv_dataset import surv_fullbag_collate_fn


class TrainingStandardizer:
    """Fit medians and population z-scores exclusively on training rows."""

    def fit(self, values):
        """Fit [patients, features]; reject infinite/all-missing training columns."""
        values = np.asarray(values, dtype=np.float32)
        if np.isinf(values).any() or np.isnan(values).all(axis=0).any():
            raise ValueError('Infinite or entirely missing training feature')
        self.median = np.nanmedian(values, axis=0)
        filled = np.where(np.isnan(values), self.median, values)
        self.mean, self.std = filled.mean(axis=0), filled.std(axis=0)
        self.std[self.std < 1e-8] = 1.0  # Do not divide by zero for constant columns.
        return self

    def transform(self, values):
        """Apply fitted statistics without learning from validation/test patients."""
        values = np.asarray(values, dtype=np.float32)
        if np.isinf(values).any():
            raise ValueError('Infinite feature value')
        return (np.where(np.isnan(values), self.median, values) - self.mean) / self.std

    def state(self):
        """Return JSON-serializable parameters for repeatable inference."""
        return {k: getattr(self, k).tolist() for k in ('median', 'mean', 'std')}


class BiCrossSurvDataset(Dataset):
    """Join clinical, morphology, survival and pathology-manifest CSVs.

    Clinical and morphology columns must be explicitly specified. Call
    fit_preprocessing after establishing train/validation/test membership.
    """

    def __init__(self, clinical_csv, morphology_csv, survival_csv,
                 patch_manifest_csv, clinical_columns, morphology_columns):
        self.cli_cols, self.cell_cols = list(clinical_columns), list(morphology_columns)
        reserved = {'patient_id', 'ID', 'time', 'event', 'status', 'fold'}
        if not self.cli_cols or not self.cell_cols or reserved.intersection(self.cli_cols + self.cell_cols):
            raise ValueError('Feature lists must be nonempty and exclude identifiers/outcomes')
        paths = [clinical_csv, morphology_csv, survival_csv, patch_manifest_csv]
        tables = [pd.read_csv(p, dtype={'patient_id': str}) for p in paths]
        for table in tables:
            if 'patient_id' not in table or table.patient_id.isna().any() or not table.patient_id.is_unique:
                raise ValueError('Every table requires unique, nonmissing patient_id values')
        ids = tables[2].patient_id.tolist()  # Survival table defines the patient order.
        if any(set(t.patient_id) != set(ids) for t in tables):
            raise ValueError('Patient ID sets differ between tables')
        clinical, morphology, survival, manifest = [t.set_index('patient_id').loc[ids] for t in tables]
        self.ids = ids
        self.clinical = clinical[self.cli_cols].to_numpy(dtype=np.float32)
        self.morphology = morphology[self.cell_cols].to_numpy(dtype=np.float32)
        self.time = survival['time'].to_numpy(dtype=np.float32)
        self.event = survival['event'].to_numpy(dtype=np.float32)
        if not np.isfinite(self.time).all() or not (self.time > 0).all() or not np.isin(self.event, [0, 1]).all():
            raise ValueError('time must be finite/positive and event must be 0 or 1')
        base = Path(patch_manifest_csv).resolve().parent
        self.bag_paths = [(base / str(p)).resolve() for p in manifest['path']]
        self.d_img = None
        for path in self.bag_paths:
            bag = np.load(path, mmap_mode='r', allow_pickle=False)
            if bag.ndim != 2 or min(bag.shape) == 0 or not np.isfinite(bag).all():
                raise ValueError(f'Expected nonempty finite [patches, features] bag: {path}')
            self.d_img = self.d_img or bag.shape[1]
            if bag.shape[1] != self.d_img:
                raise ValueError('All pathology bags must share one feature dimension')
        self.cli_scaler = self.cell_scaler = None

    def fit_preprocessing(self, train_indices):
        """Learn imputation and scaling from the supplied training indices only."""
        self.cli_scaler = TrainingStandardizer().fit(self.clinical[train_indices])
        self.cell_scaler = TrainingStandardizer().fit(self.morphology[train_indices])

    def __len__(self):
        """Return patient count, not patch count."""
        return len(self.ids)

    def __getitem__(self, index):
        """Return a full pathology bag and matched tabular inputs/outcome."""
        if self.cli_scaler is None:
            raise RuntimeError('Fit preprocessing on training patients first')
        bag = np.load(self.bag_paths[index], allow_pickle=False).astype(np.float32)
        return dict(patient_id=self.ids[index], img_patches=torch.from_numpy(bag),
                    cli_feat=torch.from_numpy(self.cli_scaler.transform(self.clinical[index])),
                    cell_feat=torch.from_numpy(self.cell_scaler.transform(self.morphology[index])),
                    time=torch.tensor(self.time[index]), event=torch.tensor(self.event[index]), bag_len=len(bag))


# Research collator: True marks real patches and False marks padding.
collate_patients = surv_fullbag_collate_fn
