# Datasets

This directory contains dataset loading and preprocessing code only.

## Not Included

The following are intentionally excluded from the public repository:

- raw biopsy WSIs
- patient-level clinical records
- patient-level survival outcomes
- patient-level cell morphology feature tables
- any file containing real patient identifiers

## Expected Inputs

The public pipeline expects four logical inputs:

- `clinical.csv`
- `morphology.csv`
- `survival.csv`
- `patch_features.npy`

See `docs/data_format.md` and `examples/` for toy examples and templates.
