#!/usr/bin/env bash
# GPU job (T4): U-Net error model, leave-one-GT-volume-out and final model, both datasets.
cd ~/hackathon/final_sweep
PY=/opt/sw/sci/2026.10/bin/python
for ds in cryoet placenta; do
  $PY -u fs_unet.py lovo  --dataset $ds --root ~/hackathon/data/$ds > log_unet_lovo_$ds.txt 2>&1
  $PY -u fs_unet.py final --dataset $ds --root ~/hackathon/data/$ds > log_unet_final_$ds.txt 2>&1
done
echo ALL_DONE > log_unet_done.txt
