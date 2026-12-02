"""Generate fictional tables and variable-length feature bags for a CPU demo."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    """Write a reproducible dataset and config; refuse to overwrite existing data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--patients', type=int, default=60)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.patients < 30:
        parser.error('Use at least 30 fictional patients for stratified demonstration splits')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    bags = args.output_dir / 'bags'; bags.mkdir()
    rng = np.random.default_rng(args.seed)
    ids = [f'SYN{i:04d}' for i in range(args.patients)]
    clinical = rng.normal(size=(args.patients, 5)).astype(np.float32)
    morphology = rng.normal(size=(args.patients, 12)).astype(np.float32)
    cli_cols = [f'clinical_{i}' for i in range(5)]
    morph_cols = [f'morphology_{i}' for i in range(12)]
    for name, array, columns in [('clinical', clinical, cli_cols), ('morphology', morphology, morph_cols)]:
        table = pd.DataFrame(array, columns=columns)
        table.insert(0, 'patient_id', ids)
        table.to_csv(args.output_dir / f'{name}.csv', index=False)
    # Synthetic survival and censoring times do not describe real participants.
    event_time = rng.exponential(np.exp(-.5 * clinical[:, 0]) * 20) + .1
    censor_time = rng.exponential(30, args.patients) + .1
    pd.DataFrame(dict(patient_id=ids, time=np.minimum(event_time, censor_time),
                      event=(event_time <= censor_time).astype(int))).to_csv(args.output_dir / 'survival.csv', index=False)
    for i, pid in enumerate(ids):
        bag = rng.normal(size=(int(rng.integers(5, 17)), 32)).astype(np.float32)
        bag[:, 0] += clinical[i, 0]  # Weak artificial signal to exercise training.
        np.save(bags / f'{pid}.npy', bag, allow_pickle=False)
    pd.DataFrame(dict(patient_id=ids, path=[f'bags/{p}.npy' for p in ids])).to_csv(args.output_dir / 'patch_manifest.csv', index=False)
    config = dict(seed=args.seed, device='cpu', clinical_csv='clinical.csv', morphology_csv='morphology.csv',
                  survival_csv='survival.csv', patch_manifest_csv='patch_manifest.csv',
                  clinical_columns=cli_cols, morphology_columns=morph_cols, group_dims=[2, 2, 3, 3, 2],
                  d_model=32, n_heads=4, dropout=.2, epochs=3, learning_rate=.001, weight_decay=.0001)
    (args.output_dir / 'config.json').write_text(json.dumps(config, indent=2))
    print(f'Fictional dataset ready: {args.output_dir / "config.json"}')


if __name__ == '__main__':
    main()
