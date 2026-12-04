#!/usr/bin/env bash
set -euo pipefail
cd "/home/liudemao/work project"
encoder_proof=${1:-CPU_ENCODER_VERIFICATION.v1.json}
/home/liudemao/miniconda3/envs/mtenv/bin/python -m src.scripts.verify_reaching_phasec1_encoder --mode gpu --proof "$encoder_proof"
/home/liudemao/miniconda3/envs/mtenv/bin/python -m src.body.trainers.run_reaching_phasec1_part_b --stage all_training
