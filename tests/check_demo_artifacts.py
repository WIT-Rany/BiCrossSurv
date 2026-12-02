"""Audit completed synthetic-run splits, threshold and saved checkpoint."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from models.bicrosssurv import BiCrossSurv
from datasets.dataset import BiCrossSurvDataset, collate_patients

root = Path('demo_run')
pred = pd.read_csv(root / 'predictions.csv')
assert len(pred) == 60 and pred.patient_id.is_unique
assert pred.groupby('split').size().to_dict() == dict(test=12, train=36, validation=12)
metrics = json.loads((root / 'metrics.json').read_text())
cutoff = pred.loc[pred.split == 'train', 'risk'].median()
assert abs(cutoff - metrics['training_median_cutoff']) < 1e-7
assert np.array_equal(pred.high_risk, pred.risk >= cutoff)
prep = json.loads((root / 'preprocessing.json').read_text())
assert set(prep['training_ids']) == set(pred.loc[pred.split == 'train', 'patient_id'])
checkpoint = torch.load(root / 'model.pt', map_location='cpu', weights_only=True)
model = BiCrossSurv(**checkpoint['model_args']).eval()
model.load_state_dict(checkpoint['state_dict'], strict=True)
cfg = json.loads(Path('demo_data/config.json').read_text())
ds = BiCrossSurvDataset(**{k:Path('demo_data')/cfg[k] for k in
    ('clinical_csv','morphology_csv','survival_csv','patch_manifest_csv')},
    clinical_columns=cfg['clinical_columns'], morphology_columns=cfg['morphology_columns'])
train = [i for i,p in enumerate(ds.ids) if p in prep['training_ids']]
ds.fit_preprocessing(train)
b = collate_patients([ds[i] for i in range(len(ds))])
with torch.no_grad():
    risk = model(b['img_patches'],b['cli_feat'],b['cell_feat'],checkpoint['group_slices'],b['patch_mask'])[0].numpy()
np.testing.assert_allclose(risk,pred.set_index('patient_id').loc[ds.ids,'risk'],atol=1e-6,rtol=1e-5)
print('PASS: patient disjointness, saved training-only statistics, median cutoff and checkpoint reload')
