#!/usr/bin/env bash
# CPU chain v3: as v2, but the 3D evaluations run concurrently with FIB-SEM classification.
cd ~/hackathon/final_sweep
PY=/opt/sw/sci/2026.10/bin/python
while ! grep -q PEAK_RSS log_feat_cryoet.txt; do sleep 10; done
$PY -u peakmem.py fs_features3d.py features --dataset placenta --root ~/hackathon/data/placenta --workers 2 --volumes WL011 WL019 > log_feat_placenta.txt 2>&1 &
$PY -u peakmem.py fs_fibsem.py features --root ~/hackathon/data/fibsem --workers 22 > log_fibsem_features.txt 2>&1
wait
$PY -u fs_fibsem.py classify --root ~/hackathon/data/fibsem --jobs 36 > log_fibsem_classify.txt 2>&1 &
( $PY -u fs_eval3d.py --dataset cryoet > log_eval_cryoet.txt 2>&1; $PY -u fs_eval3d.py --dataset placenta > log_eval_placenta.txt 2>&1 ) &
wait
echo ALL_DONE > log_cpu_done.txt
