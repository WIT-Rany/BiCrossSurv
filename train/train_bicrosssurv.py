"""Small, executable feature-level training example using the research model.

Training-only preprocessing and validation-only checkpoint selection precede
one test evaluation. This example is not the manuscript's five-fold experiment.
"""
import argparse
import copy
import json
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from lifelines.utils import concordance_index
from sklearn.model_selection import train_test_split
from datasets.dataset import BiCrossSurvDataset, collate_patients
from models.bicrosssurv import BiCrossSurv
from models.losses import cox_partial_likelihood


def main():
    """Train from a JSON configuration and save auditable split/prediction files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--epochs', type=int)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding='utf-8'))
    seed = int(cfg.get('seed', 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    device = torch.device(cfg.get('device', 'cpu'))
    epochs = args.epochs if args.epochs is not None else int(cfg.get('epochs', 3))
    if epochs < 1:
        raise ValueError('epochs must be positive')
    paths = {k: args.config.resolve().parent / cfg[k] for k in
             ('clinical_csv', 'morphology_csv', 'survival_csv', 'patch_manifest_csv')}
    ds = BiCrossSurvDataset(**paths, clinical_columns=cfg['clinical_columns'],
                           morphology_columns=cfg['morphology_columns'])
    dims = cfg['group_dims']
    if any(type(d) is not int or d <= 0 for d in dims) or sum(dims) != len(ds.cell_cols):
        raise ValueError('Positive group_dims must partition the morphology columns')
    boundaries = np.cumsum([0] + dims).tolist()
    slices = list(zip(boundaries[:-1], boundaries[1:]))
    # Patient IDs are split once; outcomes never enter predictor arrays.
    development, test = train_test_split(np.arange(len(ds)), test_size=.2,
                                        stratify=ds.event, random_state=seed)
    train, validation = train_test_split(development, test_size=.25,
                                        stratify=ds.event[development], random_state=seed + 1)
    ds.fit_preprocessing(train)
    subsets = dict(train=train, validation=validation, test=test)

    def batch(indices):
        """Use a complete subset risk set; intended only for small feature bags."""
        result = collate_patients([ds[int(i)] for i in indices])
        return {k: v.to(device) if torch.is_tensor(v) else v for k, v in result.items()}

    model_args = dict(d_img=ds.d_img, d_cli=len(ds.cli_cols), d_cell=len(ds.cell_cols),
                      cell_group_dims=dims, d_model=cfg.get('d_model', 32),
                      n_heads=cfg.get('n_heads', 4), dropout=cfg.get('dropout', .2))
    model = BiCrossSurv(**model_args).to(device)

    def predict(data):
        """Return one scalar log-risk per patient, respecting the padding mask."""
        return model(data['img_patches'], data['cli_feat'], data['cell_feat'],
                     slices, patch_mask=data['patch_mask'])[0]

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.get('learning_rate', .001),
                                 weight_decay=cfg.get('weight_decay', .0001))
    train_batch, val_batch = batch(train), batch(validation)
    best_score, best_state, best_epoch = -float('inf'), None, None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        loss = cox_partial_likelihood(predict(train_batch), train_batch['time'], train_batch['event'])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val_risk = predict(val_batch).cpu().numpy()
        score = float(concordance_index(ds.time[validation], -val_risk, ds.event[validation]))
        history.append(dict(epoch=epoch, train_loss=float(loss.detach()), validation_c_index=score))
        if score > best_score:  # A tie keeps the earlier checkpoint.
            best_score, best_epoch, best_state = score, epoch, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    predictions = {}
    with torch.no_grad():
        for name, indices in subsets.items():
            predictions[name] = predict(batch(indices)).cpu().numpy()
    # Freeze the training median before assigning held-out patients to groups.
    cutoff = float(np.median(predictions['train']))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    rows, metrics = [], dict(scope='synthetic/feature-level execution example; not manuscript results',
                             selected_epoch=best_epoch, training_median_cutoff=cutoff)
    for name, indices in subsets.items():
        risk = predictions[name]
        metrics[name] = dict(n=len(indices), events=int(ds.event[indices].sum()),
                            c_index=float(concordance_index(ds.time[indices], -risk, ds.event[indices])))
        rows.extend(dict(patient_id=ds.ids[i], split=name, time=float(ds.time[i]),
                         event=int(ds.event[i]), risk=float(r), high_risk=bool(r >= cutoff))
                    for i, r in zip(indices, risk))
    pd.DataFrame(rows).to_csv(args.output_dir / 'predictions.csv', index=False)
    pd.DataFrame(rows)[['patient_id', 'split']].to_csv(args.output_dir / 'splits.csv', index=False)
    pd.DataFrame(history).to_csv(args.output_dir / 'history.csv', index=False)
    preprocess = dict(clinical=ds.cli_scaler.state(), morphology=ds.cell_scaler.state(),
                      clinical_columns=ds.cli_cols, morphology_columns=ds.cell_cols,
                      training_ids=[ds.ids[i] for i in train])
    for filename, content in [('metrics.json', metrics), ('preprocessing.json', preprocess),
                              ('config.json', dict(cfg, epochs=epochs))]:
        (args.output_dir / filename).write_text(json.dumps(content, indent=2), encoding='utf-8')
    torch.save(dict(state_dict={k: v.cpu() for k, v in best_state.items()}, model_args=model_args,
                    group_slices=slices, cutoff=cutoff), args.output_dir / 'model.pt')
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
