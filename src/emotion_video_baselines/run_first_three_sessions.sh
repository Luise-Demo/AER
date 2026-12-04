#!/usr/bin/env bash
set -uo pipefail
cd '/home/liudemao/work project'
experiment_out='outputs/emotion_video_baselines/20261124_gru_first3_sessions'
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export MPLCONFIGDIR="$experiment_out/matplotlib_cache"
mkdir -p "$MPLCONFIGDIR"
command="${1:-run}"
date --iso-8601=seconds > "$experiment_out/${command}_started_at.txt"
./run.sh -m src.emotion_video_baselines.first_three_sessions "$command" > "$experiment_out/${command}.log" 2>&1
status=$?
printf '%s\n' "$status" > "$experiment_out/${command}_exit_code.txt"
exit "$status"
