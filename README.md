# BiCrossSurv: Integration of Biopsy Whole-Slide Images via Multimodal Deep Learning Enhances Prognosis Prediction in Prostate Cancer

This repository contains the public code release of **BiCrossSurv**, developed for the study *Integration of Biopsy Whole-Slide Images via Multimodal Deep Learning Enhances Prognosis Prediction in Prostate Cancer*.

BiCrossSurv integrates multimodal information from:

- biopsy whole-slide image features
- clinical variables
- cell morphology features

## Repository Scope

This repository is intended to provide:

- model implementation
- training and evaluation pipelines
- attention visualization and perturbation analysis scripts
- input format documentation
- toy example files for reproducibility

This repository does **not** publish any real patient-level data.

## Current Code Coverage

The repository currently includes public copies of the main experiment source files for:

- multimodal survival models
- unimodal and late-fusion baselines
- training scripts for 5-fold experiments
- evaluation and comparison scripts
- attention visualization and interpretability scripts
- utility shell scripts and model comparison configs

Main code directories:

- `models/`
- `datasets/`
- `train/`
- `evaluation/`
- `visualization/`
- `configs/`

## Model Architecture

BiCrossSurv is designed to model cross-modal interactions among pathology, clinical, and morphology signals through bidirectional cross-modal attention, followed by survival risk prediction under a Cox objective.

## Installation

### Option 1: pip

```bash
pip install -r requirements.txt
```

### Option 2: conda

```bash
conda env create -f environment.yml
conda activate bicrosssurv
```

## Data Format

See:

- `docs/data_format.md`
- `datasets/README.md`
- `examples/`

## Training

Example entry points:

```bash
python train/train_bicrosssurv.py --config configs/train_config.yaml
python train/train_mmap_dualpath_v2_fullbag_surv_5fold_ddp.py
python train/train_concat_fullbag_surv_5fold_ddp.py
python train/train_clinical_only_5fold.py
```

## Evaluation

Example entry points:

```bash
python evaluation/evaluate_survival.py --config configs/eval_config.yaml
python evaluation/evaluate_oof_survival.py
python evaluation/compare_oof_uno_cindex_multi.py
```

## Attention Visualization

Example entry points:

```bash
python visualization/attention_visualization.py --config configs/eval_config.yaml
python visualization/visualize_bicrosssurv_guided_attention.py
python visualization/make_case_interpretability_panel.py
```

## Public Release Notes

- Public copies were sanitized to remove server-specific absolute paths.
- Example case identifiers in public-facing script comments were replaced with synthetic placeholders such as `P001`.
- Real outputs, checkpoints, patient-level tables, and review artifacts were intentionally excluded.
- Some scripts still reflect research-stage organization and may be further standardized in later cleanup passes.

## Data Availability

Due to institutional privacy regulations and restrictions on patient-level clinical and pathological data, the raw biopsy WSIs, clinical records, survival outcomes, and cell morphology features used in this study are not publicly available. The source code, model implementation, and example data format are provided in this repository to facilitate reproducibility.

## Citation

If you use this repository, please cite the corresponding paper once the manuscript details are finalized.

## License

This repository is released under the MIT License. See `LICENSE`.
