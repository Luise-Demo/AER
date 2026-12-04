"""Prespecified numerical-equivalence and timing gate; never reads prediction metrics."""
from __future__ import annotations
import math
from pathlib import Path
from src.body.data.reaching_phasec import read_json,write_json,digest
from src.body.data.reaching_phasec3 import configuration
from src.body.trainers.reaching_phasec3 import now


def decide(benchmark: dict) -> dict:
    if benchmark.get('status')!='completed' or benchmark.get('formal_data_accessed') is not False:
        raise ValueError('Require completed synthetic-only GPU verification')
    cases=benchmark['equivalence']
    if len(cases)!=2 or {row['batch'] for row in cases}!={4,192} or any(
        row['dtype']!='torch.float32' or row['device']!='cuda:0' for row in cases):
        raise ValueError('Require both actual GPU equivalence cases')
    values={}
    for row in benchmark['measurements']:
        key=(row['encoder'],row['backend'],row['batch'],row['backward'])
        value=row['median_seconds']
        if key in values or not math.isfinite(value) or value<=0:
            raise ValueError('Invalid timing observation')
        values[key]=value
    current_ref=values['TCN','reference',192,True];current_shift=values['TCN','shift_products',192,True]
    teacher_ref=values['TCN','reference',768,False];teacher_shift=values['TCN','shift_products',768,False]
    current_gain=current_ref/current_shift;future_gain=(current_ref+teacher_ref)/(current_shift+teacher_shift)
    selected='shift_products' if current_gain>=1.5 and future_gain>=1.2 else 'reference_conv1d'
    return dict(selected_backend=selected,current_proxy_speedup=current_gain,F_encoder_proxy_speedup=future_gain,
        current_reference_seconds=current_ref,current_shift_seconds=current_shift,
        teacher_reference_seconds=teacher_ref,teacher_shift_seconds=teacher_shift,
        thresholds=dict(current_minimum_speedup=1.5,F_encoder_minimum_speedup=1.2),
        full_training_speedup_claimed=False,predictive_performance_used=False,
        all_formal_sources_use_one_backend=True,retrain_current_panel=selected=='shift_products')


def main() -> None:
    _,root=configuration();benchmark=root/'DEPTHWISE_GPU_BENCHMARK.json'
    result=decide(read_json(benchmark))
    inputs=[benchmark,root/'COMPUTE_BACKEND_PROTOCOL.md',Path(__file__),
        root/'queues'/'depthwise_benchmark_v2'/'CPU_VERIFICATION.json']
    write_json(root/'COMPUTE_BACKEND_DECISION.json',dict(status='locked',at=now(),**result,
        artifact_hashes={str(path.resolve()):digest(path) for path in inputs}))
    print(result,flush=True)


if __name__=='__main__':
    main()
