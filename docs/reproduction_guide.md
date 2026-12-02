# Reproduction scope

Use the README commands for an executable feature-level example. The Python
package installs the model, loader, generator, training and evaluation modules.
The synthetic test demonstrates software execution, not clinical validity.

The historical `train/train_mmap_dualpath_v2_fullbag_surv_5fold_ddp.py` and related
scripts remain research snapshots with environment-specific paths/configuration.
They are not the public quick-start entry point. Review their fold assignment,
preprocessing, loss and checkpoint selection before interpreting any output.
Patient-disjoint folds alone do not make a held-out score independent of model
selection if that fold is also used to select the checkpoint.

The portable demonstration uses a separate validation subset and does not
retroactively change the evaluation of historical checkpoints. Its full-risk-set
Breslow loss and small synthetic architecture dimensions are explicitly different
training settings. It must not be described as reproducing the original reported
performance. Exact study reproduction additionally needs authorized cohort data,
feature preprocessing/group definitions, patch encoder and trained checkpoints,
and the original software and split/configuration records.

Optional WSI extraction is documented separately. Cell segmentation and patch
embedding extraction require their own models/environments and are not implemented
by the fictional feature generator. Existing `configs/train_config.yaml` belongs
to the old scaffold; the executable example reads its generated config.json.
