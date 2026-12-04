"""Contracts for unmodified author NoMAD, which runs in a separate interpreter."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import subprocess
import numpy as np


@dataclass(frozen=True)
class NoMADTimeSupport:
    bin_ms: int
    sequence_bins: int
    readout_history_bins: int = 0
    smoothing_bins: int = 0

    @property
    def total_ms(self) -> int:
        return self.bin_ms*(self.sequence_bins+self.readout_history_bins+self.smoothing_bins)

    def require_unified(self) -> None:
        if self.total_ms != 400 or self.bin_ms != 20:
            raise ValueError('Full LFADS + readout + smoothing chain must satisfy the 400ms budget')


def native_environment_check(python: Path, vendor: Path) -> subprocess.CompletedProcess:
    # Import actual code, not a same-name approximation or a paper-table score.
    program = '''import sys,json
sys.path[:0]=[sys.argv[1]+"/lfads_tf2",sys.argv[1]+"/nomad"]
import tensorflow as tf
from lfads_tf2.models import LFADS
from nomad.models import AlignLFADS
print(json.dumps({"tensorflow":tf.__version__,"lfads":LFADS.__module__,"nomad":AlignLFADS.__module__}))
'''
    return subprocess.run([str(python), '-c', program, str(vendor)], capture_output=True, text=True, timeout=120)


def permitted_causal_endpoints(output: np.ndarray, times: np.ndarray, support: NoMADTimeSupport) -> tuple:
    """Discard author helper's initial noncausal warm-up outputs."""
    if len(output) != len(times):
        raise ValueError('NoMAD output/time length mismatch')
    warmup = support.sequence_bins + support.readout_history_bins + support.smoothing_bins - 1
    if len(times) <= warmup:
        raise ValueError('No fully supported causal NoMAD prediction')
    return output[warmup:], times[warmup:]
