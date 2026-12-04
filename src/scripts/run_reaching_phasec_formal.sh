#!/usr/bin/env bash
set -euo pipefail
cd "/home/liudemao/work project"
PHASEC_PYTHON=/home/liudemao/miniconda3/envs/mtenv/bin/python
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export MPLCONFIGDIR=/tmp/phasec-mpl
export PYTHONUNBUFFERED=1
"$PHASEC_PYTHON" -m src.body.trainers.run_reaching_phasec --stage gpu-smoke --device cuda:0
"$PHASEC_PYTHON" -m src.body.trainers.run_reaching_phasec --stage develop --protocol chronological --device cuda:0
"$PHASEC_PYTHON" -m src.body.trainers.run_reaching_phasec --stage final --protocol chronological --device cuda:0
"$PHASEC_PYTHON" -m src.body.trainers.run_reaching_phasec --stage develop --protocol time_stratified --device cuda:0
"$PHASEC_PYTHON" -m src.body.trainers.run_reaching_phasec --stage final --protocol time_stratified --device cuda:0
