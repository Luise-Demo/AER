# Emotion Video first-10-second baselines

This module is independent of `src.body` and the historical reaching experiments. Default config: `configs/emotion_video_baselines/first10s.json`. Outputs and reports use the dedicated `20261124_first10s` run directory.

```bash
cd '/home/liudemao/work project'
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 ./run.sh -m unittest discover -s tests/emotion_video_baselines -v
./run.sh -m src.emotion_video_baselines prepare
CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 ./run.sh -m src.emotion_video_baselines smoke
tmux new-session -d -s emotion_video_20261124 -c '/home/liudemao/work project' 'bash src/emotion_video_baselines/run_suite.sh'
```

Use a fresh tmux session name when an active controller already exists. The launcher uses GPUs 0 and 1 (two workers each), A/B first and then C; check availability before a new launch. It saves per-worker logs and exit codes. Each epoch atomically saves optimizer and RNG state; restart the same launcher to resume incomplete fits. Completed fits are skipped. Do not rerun prepare/smoke while formal workers are active. To change scientific config, use a new run ID/output directory; training rejects configuration or locked implementation changes.

Standalone commands:

```bash
./run.sh -m src.emotion_video_baselines train --protocols A B --workers 1 --worker-id 0 --device cuda:0
./run.sh -m src.emotion_video_baselines analyze
./run.sh -m src.emotion_video_baselines audit
```

`analyze` requires all 157 formal fits, generates metrics, uncertainty, drift diagnostics, development-only permutation control, figures and Chinese report, then audits. Initial final audit needs GPU access to independently replay all 132 saved neural checkpoints. Subsequent CPU audits verify the saved replay hashes. It never fits to test data. Report/statistics code can be improved after training without changing locked models/data/train code.

Input: each presentation is `data[:, :2000]`, 59 channels at 200 Hz, physical µV. Deep cache is float32 µV/100; Welch uses original µV float64. No additional filtering/CAR/target calibration. Main features contain no metadata. All data files are read-only.

`data.py`: metadata audit, transitive groups, temporal purge, leakage assertions, split-first preprocessing and integrity-checked cache. `models.py`: EEGNet-8,2, GRU-64, small 1D-CNN. `train.py`: fixed-seed train/validation selection and test export. `analysis.py`: trial-group bootstrap, paired effects, fixed-training-scale MMD and class-conditional diagnostics. `report.py`: plots and Chinese report. `audit.py`: independent sklearn recalculation, scaler provenance and saved-checkpoint replay.

The development smoke test uses only protocol A training examples and is not a formal result. The label-permutation diagnostic uses only A train and A validation. Formal test predictions have one row per presentation per trained model/seed/partition.

Scientific scope and all architecture differences from ARL EEGModels are documented in `reports/emotion_video_baselines/20261124_first10s/PREREGISTRATION.md` and the final report. Labels are stimulus video categories, not subjective emotion ratings; no cross-subject or biological dynamics claim.
