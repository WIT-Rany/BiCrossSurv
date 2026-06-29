# BiCrossSurv: Cross-Modal Integration of Pathology, Clinical Variables, and Cell Morphology for Prostate Cancer-Specific Survival Prediction

This repository contains the public code release scaffold for **BiCrossSurv**, a multimodal survival prediction framework for prostate cancer-specific prognosis.

BiCrossSurv integrates:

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

Example command:

```bash
python train/train_bicrosssurv.py --config configs/train_config.yaml
```

## Evaluation

Example command:

```bash
python evaluation/evaluate_survival.py --config configs/eval_config.yaml
```

## Attention Visualization

Example command:

```bash
python visualization/attention_visualization.py --config configs/eval_config.yaml
```

## Data Availability

Due to institutional privacy regulations and restrictions on patient-level clinical and pathological data, the raw biopsy WSIs, clinical records, survival outcomes, and cell morphology features used in this study are not publicly available. The source code, model implementation, and example data format are provided in this repository to facilitate reproducibility.

## Citation

If you use this repository, please cite the corresponding paper once the manuscript details are finalized.
