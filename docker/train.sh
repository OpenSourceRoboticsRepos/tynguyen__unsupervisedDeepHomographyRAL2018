#!/usr/bin/env bash
# Train the homography network with the upstream script on one GPU.
# usage: train.sh LOSS STEPS OUT_DIR [extra args for homography_CNN_synthetic.py]
#   LOSS l1_loss (unsupervised, lr 1e-4) or h_loss (supervised, lr 5e-4)
# Data: $UDH_DATA/<RHO>/ (default /data/synthetic/45/) made by gen_data.sh.
set -euo pipefail
LOSS=$1; STEPS=$2; OUT=$3; shift 3
LR=1e-4; [ "$LOSS" = h_loss ] && LR=5e-4
mkdir -p "$OUT"
cd "${UDH_CODE:-/opt/udh/code}"
UDH_NUM_STEPS=$STEPS python3 homography_CNN_synthetic.py --mode train --loss_type "$LOSS" --lr "$LR" \
  --num_gpus 1 --batch_size "${BATCH:-128}" --model_dir "$OUT/models" --model_name /model.ckpt \
  --log_dir "$OUT/logs/" --results_dir "$OUT/results/" "$@"
