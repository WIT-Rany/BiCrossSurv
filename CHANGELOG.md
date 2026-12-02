# Reproducibility update — 2026-12-02

This revision replaces the public training/data/model scaffolds with an
executable feature-level example that calls the existing BiCrossSurv research
architecture. The architecture's executable statements are unchanged.

## What changed

- Documented public data/model/loss/training/evaluation entry points, tensor
  dimensions, masking, preprocessing and checkpoint selection.
- Added a module-by-module walkthrough. Explanations target meaningful operations
  rather than adding redundant comments to every line of legacy scripts.
- Rewrote installation, input-format, training and evaluation instructions.
- Updated requirements and recorded tested versions; added package metadata.
- Added a fictional-data generator and actual-model CPU training example, with
  checkpoint, split, preprocessing and prediction outputs.
- Published the automated WSI patch extraction implementation and its tissue/QC
  thresholds, plus the authors' clarification that no additional manual region
  selection or removal was performed during patch preprocessing.

## Verification and scope

Three numerical tests, a 60-patient synthetic training run, prediction/checkpoint
reload checks, package build and isolated installation passed. See
[validation report](docs/validation_report.txt) for the tested environment and
limits. The demonstration is not a clinical experiment and does not establish
reproduction of the manuscript C-index. Historical research scripts remain
available with their original interfaces; private cohort data are not included.
