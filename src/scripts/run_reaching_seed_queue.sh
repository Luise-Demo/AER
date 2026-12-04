#!/usr/bin/env bash
set -euo pipefail

project_root="/home/liudemao/work project"
python_bin="${PYTHON_BIN:-/home/liudemao/miniconda3/envs/mtenv/bin/python}"
device="${REACHING_DEVICE:-cuda:0}"
baseline_config="${REACHING_BASELINE_CONFIG:-configs/reaching/baselines.yaml}"
dynamics_config="${REACHING_DYNAMICS_CONFIG:-configs/reaching/dynamics.yaml}"

cd "${project_root}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/reaching-mpl}"

if [[ "$#" -eq 0 ]]; then
  seeds=(0 1 2)
else
  seeds=("$@")
fi

arms=(
  direct_future_gru
  m3_no_dynamics
  m4_one_step
  m5_multi_step
  m6_multi_step_future
  m6_nonlinear_future
)

for seed in "${seeds[@]}"; do
  "${python_bin}" -m src.body.trainers.train_reaching_baselines \
    --config "${baseline_config}" --stage gru --seed "${seed}" --device "${device}"
  for arm in "${arms[@]}"; do
    "${python_bin}" -m src.body.trainers.train_reaching_dynamics \
      --config "${dynamics_config}" --arm "${arm}" --seed "${seed}" --device "${device}"
  done
done
