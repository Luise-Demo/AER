#!/usr/bin/env bash
set -euo pipefail
cd "/home/liudemao/work project"
/home/liudemao/miniconda3/envs/mtenv/bin/python -m src.body.evaluation.run_reaching_phasec1_encoder_diagnostics
/home/liudemao/miniconda3/envs/mtenv/bin/python -m src.body.evaluation.run_reaching_phasec1_decoder_diagnostics
/home/liudemao/miniconda3/envs/mtenv/bin/python -m src.body.evaluation.report_reaching_phasec1_part_b
