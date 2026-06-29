# Reproduction Guide

## Recommended Public Release Workflow

1. Replace scaffold files with the final model, preprocessing, training, and evaluation code.
2. Keep all paths configurable through YAML files or command-line arguments.
3. Verify that no patient identifiers, raw data, real feature matrices, or internal paths remain in the repository.
4. Use only synthetic toy files in `examples/`.
5. Run a clean end-to-end dry run using toy inputs before publication.

## Pre-Publication Checklist

- remove hard-coded absolute paths
- remove internal server names
- remove real WSI filenames and case identifiers
- remove debug outputs that reveal local file structure
- confirm that `.pt`, `.npy`, `.csv`, and visualization outputs do not contain real data
- confirm that repository history does not contain sensitive files

## Suggested Commands

```bash
python train/train_bicrosssurv.py --config configs/train_config.yaml
python evaluation/evaluate_survival.py --config configs/eval_config.yaml
python visualization/attention_visualization.py --config configs/eval_config.yaml
```
