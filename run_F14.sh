#!/bin/bash
# Reproduces submission_F14_f12_rescue.csv (public 0.4171) from the raw competition data, start to finish.
# 1. Unzip the competition data and set D in common.py AND in final_f11.py to that folder (trailing slash).
# 2. Run this script from the folder that holds these files.  CPU only; several hours end to end (the two CNN runs dominate).
set -e
pip install polars pyarrow lightgbm scikit-learn scipy pandas numpy matplotlib torch
mkdir -p out

# ---- A2: features, meeting pairs, LightGBM with one pseudo-label round (public 0.382)
python3 features.py train 0
python3 features.py train 1
python3 features.py unlabelled 0
python3 features.py test 0
python3 pairs.py tr_s0 pings_train_s0.parquet
python3 pairs.py tr_s1 pings_train_s1.parquet
python3 pairs.py bb_s0 pings_unlabelled_s0.parquet pings_test_s0.parquet
python3 train2.py A2 --seeds 2
python3 -c "import numpy as np, model as M; X=M.build('feat_train_s0.parquet','pairfeat_tr_s0.parquet'); np.save('y_A.npy', M.lab.reindex(X.index).map(M.CI).values)"
python3 postproc.py A2 A
python3 finalize.py sub_A2.csv out/submission_A2_pseudolabel.csv

# ---- F1: 1D-CNN on ping sequences, blend 0.7 LightGBM + 0.3 CNN (public 0.39)
for s in "train 0" "train 1" "test 0" "unlabelled 0"; do python3 seqdata.py $s; done
python3 cnn.py CP1 0,1,2,3,4 --epochs 14 --pseudo r0 --seed 0
python3 cnn.py CP2 0,1,2,3,4 --epochs 14 --pseudo r0 --seed 100
python3 final.py out/submission_F1_lgbm_cnn_blend.csv CP1 CP2

# ---- F3: group-wise class split (public 0.40)
python3 final_f3.py out/submission_F3_group_allocation.csv

# ---- F5: stage-2 partner stack on model A, per-group decision rule (public 0.4067)
python3 model.py A
python3 stack_a.py
python3 final_f5.py out/submission_F5_group_rule.csv

# ---- F7: student LightGBM (only used to decide which going_dark ships to keep)
python3 student.py
python3 final_alt.py student out/submission_F7_student.csv

# ---- F10: going_dark kept for the confident ships only, 300 -> 165 (public 0.4081)
python3 final_f9.py out/submission_F5_group_rule.csv out/submission_F7_student.csv out/submission_F10_f5_going_dark_trim.csv
# ---- F11: vessel-type rule for cargo vs tanker transit (public 0.4087)
python3 final_f11.py out/submission_F10_f5_going_dark_trim.csv out/submission_F11_f10_vessel_type_rule.csv
# ---- F12: 30% of drift-group at_anchor -> drifting_breakdown (public 0.4140)
python3 final_f12.py out/submission_F11_f10_vessel_type_rule.csv 0.30 out/submission_F12_drift30.csv
# ---- F14: rescue share 19% -> 36% among flagged ships with no close partner (public 0.4171)
python3 final_f14.py out/submission_F12_drift30.csv out/submission_F14_f12_rescue.csv
