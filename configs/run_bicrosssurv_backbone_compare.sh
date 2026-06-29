#!/bin/bash
set -e

cd .

# 1) CONCH
python train_bicrosssurv_pt_encoder_5fold.py \
  --encoder_name conch \
  --feature_root /path/to/features/conch \
  --save_dir outcome/runs_bicrosssurv_conch_5fold \
  --batch_size 4 \
  --num_workers 8 \
  --epochs 40 \
  --patience 8 \
  --use_amp \
  --lr_main 5e-5 \
  --lr_head 1e-4

# 2) UNI
python train_bicrosssurv_pt_encoder_5fold.py \
  --encoder_name uni \
  --feature_root /path/to/features/uni_features \
  --save_dir outcome/runs_bicrosssurv_uni_5fold \
  --batch_size 4 \
  --num_workers 8 \
  --epochs 40 \
  --patience 8 \
  --use_amp \
  --lr_main 5e-5 \
  --lr_head 1e-4

# 3) Virchow
python train_bicrosssurv_pt_encoder_5fold.py \
  --encoder_name virchow \
  --feature_root /path/to/features/virchow \
  --save_dir outcome/runs_bicrosssurv_virchow_5fold \
  --batch_size 4 \
  --num_workers 8 \
  --epochs 40 \
  --patience 8 \
  --use_amp \
  --lr_main 5e-5 \
  --lr_head 1e-4

echo "All three encoder experiments finished."
