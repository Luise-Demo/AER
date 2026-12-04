"""Synthetic equivalence and GPU timing; no experiment data or performance selection."""
from __future__ import annotations
import argparse
import copy
import os
from pathlib import Path
import sys
import time
import types
import torch
from torch.nn import functional as F
from src.body.data.reaching_phasec import digest,write_json
from src.body.data.reaching_phasec3 import configuration
from src.body.models.reaching_phasec3 import initial_source
from src.body.models.reaching_phasec3_depthwise import causal_depthwise
from src.body.trainers.reaching_phasec3 import now
from src.body.trainers.reaching import set_seed


def shifted_block(self,x):
    update=causal_depthwise(x,self.depthwise.weight,self.depthwise.bias,self.dilation)
    return x+self.pointwise(F.silu(update))


def convert(model):
    for block in model.encoder.blocks:
        block.forward=types.MethodType(shifted_block,block)
    return model


def equivalence(device: str,dtype: torch.dtype,batch: int,history: int) -> dict:
    set_seed(20260914,True)
    reference=initial_source('TCN','C',0,history_bins=history).to(device=device,dtype=dtype)
    shifted=convert(copy.deepcopy(reference))
    x=torch.randn(batch,history,96,device=device,dtype=dtype)
    left=x.clone().requires_grad_(True);right=x.clone().requires_grad_(True)
    za=reference.state(left);zb=shifted.state(right)
    a=reference.velocity_decoder(za);b=shifted.velocity_decoder(zb)
    (a.square().mean()+za.square().mean()).backward()
    (b.square().mean()+zb.square().mean()).backward()
    atol=2e-10 if dtype==torch.float64 else 2e-6
    rtol=2e-10 if dtype==torch.float64 else 2e-5
    torch.testing.assert_close(a,b,atol=atol,rtol=rtol)
    torch.testing.assert_close(za,zb,atol=atol,rtol=rtol)
    torch.testing.assert_close(left.grad,right.grad,atol=atol,rtol=rtol)
    maximum=0.
    for (name,p),(other,q) in zip(reference.named_parameters(),shifted.named_parameters()):
        assert name==other
        torch.testing.assert_close(p.grad,q.grad,atol=atol,rtol=rtol)
        maximum=max(maximum,float((p.grad-q.grad).abs().max()))
    return dict(device=device,dtype=str(dtype),batch=batch,history_bins=history,
        latent_max_abs=float((za-zb).detach().abs().max()),
        output_max_abs=float((a-b).detach().abs().max()),input_gradient_max_abs=float((left.grad-right.grad).abs().max()),
        parameter_gradient_max_abs=maximum,atol=atol,rtol=rtol,parameters_unchanged=True)


def timing(encoder: str,shifted: bool,batch: int,backward: bool) -> dict:
    set_seed(20260914,True);model=initial_source(encoder,'C',0).cuda()
    if shifted:
        model=convert(model)
    x=torch.randn(batch,100,96,device='cuda:0');times=[]
    def step():
        model.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(backward):
            output=model(x)['current_velocity']
            if backward:
                output.square().mean().backward()
    for _ in range(2):
        step()
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    for _ in range(7):
        start=time.monotonic();step();torch.cuda.synchronize();times.append(time.monotonic()-start)
    result=dict(encoder=encoder,backend='shift_products' if shifted else 'reference',batch=batch,
        backward=backward,median_seconds=float(torch.tensor(times).median()),times_seconds=times,
        peak_allocated_bytes=torch.cuda.max_memory_allocated())
    del model,x;torch.cuda.empty_cache();return result


def main() -> None:
    parser=argparse.ArgumentParser();actions=parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--prepare',action='store_true');actions.add_argument('--run',action='store_true')
    parser.add_argument('--queue',default='depthwise_benchmark_v1');args=parser.parse_args()
    _,root=configuration();queue=root/'queues'/args.queue
    if args.prepare:
        rows=[equivalence('cpu',torch.float64,3,history) for history in (16,32,64,100)]
        paths=[Path(__file__),Path('src/body/models/reaching_phasec3_depthwise.py'),
            Path('src/body/models/reaching_phasec3.py'),Path('src/scripts/wait_reaching_phasec3_gpus.py')]
        hashes={str(path.resolve()):digest(path) for path in paths}
        write_json(queue/'CPU_VERIFICATION.json',dict(status='passed',at=now(),cases=rows,
            artifact_hashes=hashes,synthetic_only=True,formal_data_accessed=False))
        hashes[str((queue/'CPU_VERIFICATION.json').resolve())]=digest(queue/'CPU_VERIFICATION.json')
        write_json(queue/'FORMAL_RUN_READY.json',dict(tests_passed=True,artifact_hashes=hashes,cwd=str(Path.cwd()),
            command=[sys.executable,'-u','-m','src.scripts.benchmark_reaching_phasec3_depthwise','--run','--queue',args.queue]))
        print('CPU output/input-gradient/all-parameter-gradient equivalence passed',flush=True);return
    if not torch.cuda.is_available():
        raise RuntimeError('GPU timing requires an idle GPU reservation')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    rows=[equivalence('cuda:0',torch.float32,batch,100) for batch in (4,192)]
    measurements=[timing(encoder,shifted,batch,backward) for encoder,shifted,batch,backward in
        [('GRU',False,192,True),('TCN',False,192,True),('TCN',True,192,True),
         ('TCN',False,768,False),('TCN',True,768,False)]]
    write_json(root/'DEPTHWISE_GPU_BENCHMARK.json',dict(status='completed',at=now(),equivalence=rows,
        measurements=measurements,device=torch.cuda.get_device_name(),
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),synthetic_only=True,
        formal_data_accessed=False,source_training_backend_changed=False))
    print('Synthetic GPU equivalence and timing completed',flush=True)


if __name__=='__main__':
    main()
