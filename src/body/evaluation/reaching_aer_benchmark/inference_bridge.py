"""Explicit subprocess injection for the sealed legacy prediction wrapper only."""
from pathlib import Path
import json
import subprocess
from src.body.benchmarks.aer_benchmark.experiment import PROJECT,nomad_subprocess as training_subprocess
from .frozen_cache import prepare_external_cache


def dispatch(root,arguments,log,timeout=21600):
    if arguments[0]!='predict':
        return training_subprocess(root,arguments,log,timeout=timeout)
    command=[str(PROJECT/'.venvs/nomad_native/bin/python'),str(PROJECT/'src/body/benchmarks/aer_benchmark/nomad_inference.py'),
        *map(str,arguments),'--vendor',str(PROJECT/'third_party/nomad_aer_20261012')]
    with Path(log).open('a',buffering=1) as stream:
        stream.write(json.dumps(dict(command=command,inference_bridge=True))+'\n')
        result=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,timeout=timeout)
    if result.returncode:
        raise RuntimeError('NoMAD frozen inference bridge failed: '+str(log))


def predict_external(root,job):
    from src.body.benchmarks.aer_benchmark import predict as registered
    prepare_external_cache(root,job)
    original=registered.nomad_subprocess
    # Worker processes run one job at a time. No author symbol or source file is
    # patched; this injects our prediction-only subprocess at our own boundary.
    registered.nomad_subprocess=dispatch
    try:
        return registered.predict_job(root,job)
    finally:
        registered.nomad_subprocess=original
