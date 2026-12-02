# BiCrossSurv

Multimodal survival prediction from pathology feature bags, clinical variables,
and grouped cell-morphology features. The working example below calls the actual
`MMAPDualPathV2FullBagSurvNet` model through `models/bicrosssurv.py`.

## Install and run a complete example

Use Python 3.10 or later in a clean virtual environment. Install a compatible
PyTorch/torchvision pair for your hardware if needed; the example uses CPU.
From the repository root:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m examples.make_dummy_data --output-dir demo_data
python -m train.train_bicrosssurv --config demo_data/config.json --output-dir demo_run
python -m evaluation.evaluate_survival --predictions demo_run/predictions.csv --split test
python -m unittest discover -s tests -v
```

Use new output directories when repeating these commands. The generator creates
60 fictional patients and small variable-length numeric feature bags. No clinical
records or WSI pixels are included. Its performance is an execution check, not a
clinical result or reproduction of the manuscript's C-index.

The run saves `model.pt`, `preprocessing.json`, `config.json`, `history.csv`,
`splits.csv`, `predictions.csv`, and `metrics.json`. Higher risk means shorter
predicted survival. Train/validation/test membership is patient-disjoint;
preprocessing uses training patients, checkpoint selection uses validation
C-index, and test risk groups use the selected model's training median.

## Use another dataset

Follow [data format](docs/data_format.md), copy the generated JSON configuration,
and explicitly specify your predictor columns and morphology group dimensions.
The demonstration fits a whole training subset in memory to preserve Cox risk
sets; large real WSI bags need a separately validated memory-aware training
implementation. Do not assume this small example scales to complete clinical bags.

## Documentation

- [Model and code walkthrough](docs/model_walkthrough.md)
- [Reproduction scope and historical scripts](docs/reproduction_guide.md)
- [Automated WSI preprocessing and exact defaults](docs/wsi_preprocessing.md)
- [Validation evidence](docs/validation_report.txt)

The historical research scripts are retained for traceability. Some legacy
feature extraction entries remain scaffolds and are not commands for the working
example. The private cohort, trained weights and all upstream feature extractors
are not bundled; this release does not promise exact reproduction of 0.7767.
The existing small CSV examples are format illustrations; `make_dummy_data`
creates the internally consistent runnable example.
