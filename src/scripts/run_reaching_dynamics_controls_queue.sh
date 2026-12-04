#!/usr/bin/env bash
set -euo pipefail

project_root="/home/liudemao/work project"
python_bin="${PYTHON_BIN:-/home/liudemao/miniconda3/envs/mtenv/bin/python}"
device="${REACHING_DEVICE:-cuda:1}"
config="${REACHING_CONTROL_CONFIG:-configs/reaching/dynamics_controls.yaml}"

cd "${project_root}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/reaching-mpl}"

regions=(M1 S1 all)
arms=(m3_no_dynamics m6_nonlinear_future direct_future_gru)
seeds=(0 1 2)

for region in "${regions[@]}"; do
  for seed in "${seeds[@]}"; do
    for arm in "${arms[@]}"; do
      "${python_bin}" -m src.body.trainers.run_reaching_dynamics_controls \
        --config "${config}" \
        --region "${region}" \
        --arm "${arm}" \
        --seed "${seed}" \
        --device "${device}"
    done
  done
done

"${python_bin}" -m src.body.evaluation.evaluate_reaching_dynamics_controls \
  --config "${config}"
