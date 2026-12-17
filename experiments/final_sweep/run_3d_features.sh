#!/usr/bin/env bash
# CPU job: 3D features + GT-free risk-map validation. CryoET volumes are small (36 workers);
# placenta 512^3 volumes need ~6-9 GB per worker under the 32 GB limit (4 workers).
cd ~/hackathon/final_sweep
PY=/opt/sw/sci/2026.10/bin/python
$PY -u fs_features3d.py features --dataset cryoet   --root ~/hackathon/data/cryoet   --workers 36 > log_feat_cryoet.txt 2>&1
$PY -u fs_features3d.py features --dataset placenta --root ~/hackathon/data/placenta --workers 4  > log_feat_placenta.txt 2>&1
echo ALL_DONE >> log_feat_placenta.txt
