#!/usr/bin/env bash
set -uo pipefail
cd '/home/liudemao/work project'
experiment_out='outputs/emotion_video_baselines/20261124_first10s'
exec 9>"$experiment_out/suite.lock"
flock -n 9 || { printf '%s\n' 'Another controller owns this run directory.' >&2; exit 75; }
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
run_phase() {
    local phase="$1"
    shift
    local pids=()
    for worker in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES=$((worker % 2)) ./run.sh -m src.emotion_video_baselines train --protocols "$@" --worker-id "$worker" --workers 4 > "$experiment_out/${phase}_worker${worker}.log" 2>&1 &
        pids+=("$!")
    done
    local failed=0
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    if [ "$failed" -ne 0 ]; then return 1; fi
}
date --iso-8601=seconds > "$experiment_out/launched_at.txt"
run_phase AB A B
status=$?
if [ "$status" -eq 0 ]; then run_phase C C; status=$?; fi
printf '%s\n' "$status" > "$experiment_out/training_exit_code.txt"
if [ "$status" -eq 0 ]; then
    ./run.sh -m src.emotion_video_baselines analyze > "$experiment_out/analysis.log" 2>&1
    status=$?
fi
printf '%s\n' "$status" > "$experiment_out/suite_exit_code.txt"
