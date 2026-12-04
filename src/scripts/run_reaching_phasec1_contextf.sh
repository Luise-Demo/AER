#!/usr/bin/env bash
set -euo pipefail
cd "/home/liudemao/work project"
/home/liudemao/miniconda3/envs/mtenv/bin/python -m src.scripts.verify_reaching_phasec1_contextf --gpu
/home/liudemao/miniconda3/envs/mtenv/bin/python -m src.body.trainers.run_reaching_phasec1_contextf
