#!/usr/bin/env bash
set -euo pipefail
export PYTHONPYCACHEPREFIX=/tmp/phasec1-pycache
export MPLCONFIGDIR=/tmp/phasec1-mpl
PHASEC1_PYTHON=/home/liudemao/miniconda3/envs/mtenv/bin/python
"$PHASEC1_PYTHON" -u -m src.scripts.verify_reaching_phasec1_gpu
"$PHASEC1_PYTHON" -u -m src.body.trainers.run_reaching_phasec1_part_a --stage all_training
