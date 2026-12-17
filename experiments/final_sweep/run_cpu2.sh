#!/usr/bin/env bash
# CPU chain v2 (U-Net removed; placenta ranked with aman-ml-results features).
# Waits for the running CryoET feature job, then: placenta GT volumes only (true Dice + risk-map
# validation), FIB-SEM features (24 workers, ~0.9 GB each), FIB-SEM classification, 3D evaluation.
cd ~/hackathon/final_sweep
PY=/opt/sw/sci/2026.10/bin/python
while ! grep -q PEAK_RSS log_feat_cryoet.txt; do sleep 10; done
$PY -u peakmem.py fs_features3d.py features --dataset placenta --root ~/hackathon/data/placenta --workers 2 --volumes WL011 WL019 > log_feat_placenta.txt 2>&1 &
$PY -u peakmem.py fs_fibsem.py features --root ~/hackathon/data/fibsem --workers 22 > log_fibsem_features.txt 2>&1
wait
$PY -u fs_eval3d.py --dataset cryoet   > log_eval_cryoet.txt 2>&1
$PY -u fs_eval3d.py --dataset placenta > log_eval_placenta.txt 2>&1
$PY -u fs_fibsem.py classify --root ~/hackathon/data/fibsem --jobs 38 > log_fibsem_classify.txt 2>&1
echo ALL_DONE > log_cpu_done.txt
