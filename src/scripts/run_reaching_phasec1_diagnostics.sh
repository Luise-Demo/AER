#!/usr/bin/env bash
set -euo pipefail
cd "/home/liudemao/work project"
export PYTHONPYCACHEPREFIX=/tmp/phasec1-pycache
export MPLCONFIGDIR=/tmp/phasec1-mpl
phasec1_python=/home/liudemao/miniconda3/envs/mtenv/bin/python
"$phasec1_python" -m src.body.evaluation.run_reaching_phasec1_diagnostics
"$phasec1_python" -m src.body.evaluation.report_reaching_phasec1_part_a
