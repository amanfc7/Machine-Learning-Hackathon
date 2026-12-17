#!/usr/bin/env bash
# CPU chain (runs alongside the GPU U-Net job). Worker counts are set by the 32 GB memory limit:
# CryoET ~2.3 GB/worker, placenta (2x downsampled) ~1.5 GB/worker, FIB-SEM ~0.9 GB/worker.
cd ~/hackathon/final_sweep
PY=/opt/sw/sci/2026.10/bin/python
$PY -u peakmem.py fs_features3d.py features --dataset cryoet   --root ~/hackathon/data/cryoet   --workers 10 > log_feat_cryoet.txt 2>&1
$PY -u peakmem.py fs_features3d.py features --dataset placenta --root ~/hackathon/data/placenta --workers 10 > log_feat_placenta.txt 2>&1
$PY -u peakmem.py fs_fibsem.py features --root ~/hackathon/data/fibsem --workers 24 > log_fibsem_features.txt 2>&1
$PY -u fs_fibsem.py classify --root ~/hackathon/data/fibsem --jobs 36 > log_fibsem_classify.txt 2>&1
echo ALL_DONE > log_cpu_done.txt
