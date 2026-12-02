"""Compute Harrell's C-index for one split of the example prediction file."""
import argparse
import json
import numpy as np
import pandas as pd
from lifelines.utils import concordance_index

def main():
    """Treat higher model scores as higher risk, hence shorter survival."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', required=True)
    parser.add_argument('--split', default='test', choices=['train', 'validation', 'test'])
    args = parser.parse_args()
    data = pd.read_csv(args.predictions)
    data = data.loc[data['split'] == args.split]
    if data.empty or not data.patient_id.is_unique:
        raise ValueError('Expected unique patients in a nonempty split')
    if not np.isfinite(data[['time', 'event', 'risk']].to_numpy()).all():
        raise ValueError('Nonfinite prediction or outcome')
    print(json.dumps(dict(split=args.split, n=len(data), c_index=float(
        concordance_index(data.time, -data.risk, data.event))), indent=2))

if __name__ == '__main__':
    main()
