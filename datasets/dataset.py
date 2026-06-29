"""Dataset loading utilities for BiCrossSurv."""


class BiCrossSurvDataset:
    """Placeholder dataset scaffold."""

    def __init__(self, clinical_csv, morphology_csv, survival_csv, patch_features_npy):
        self.clinical_csv = clinical_csv
        self.morphology_csv = morphology_csv
        self.survival_csv = survival_csv
        self.patch_features_npy = patch_features_npy

    def __len__(self):
        raise NotImplementedError("Replace scaffold code with dataset length logic.")

    def __getitem__(self, index):
        raise NotImplementedError("Replace scaffold code with dataset loading logic.")
