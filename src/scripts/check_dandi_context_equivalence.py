"""Check the DANDI batching optimization on the actual CUDA device."""
import argparse
import copy
from pathlib import Path
import time

import torch
from src.body.models.dandi_aer import BatchedTemporalContextEncoder
from src.body.models.reaching_context_adaptation import TemporalContextEncoder
from src.body.data.reaching_aer_benchmark.contracts import write_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.set_num_threads(2);torch.manual_seed(0)
    results=[]
    for dim in (96,16):
        a=TemporalContextEncoder(dim,32).cuda()
        b=copy.deepcopy(a);b.__class__=BatchedTemporalContextEncoder
        x=[torch.randn(n,dim,device='cuda',requires_grad=True) for n in [993]*14+[493]]
        xx=[c.detach().clone().requires_grad_() for c in x]
        torch.cuda.synchronize();start=time.perf_counter()
        y=a(x);y.square().sum().backward()
        torch.cuda.synchronize();old=time.perf_counter()-start;start=time.perf_counter()
        yy=b(xx);yy.square().sum().backward()
        torch.cuda.synchronize();new=time.perf_counter()-start
        torch.testing.assert_close(y,yy,rtol=2e-5,atol=1e-6)
        grads=[]
        for u,v in [*zip(a.parameters(),b.parameters()),*zip(x,xx)]:
            torch.testing.assert_close(u.grad,v.grad,rtol=1e-4,atol=2e-6)
            grads.append(float((u.grad-v.grad).abs().max()))
        results.append(dict(input_dim=dim,max_output_difference=float((y-yy).abs().max()),
                            max_gradient_difference=max(grads),original_seconds=old,batched_seconds=new))
    write_json(args.output,dict(status='passed',cuda_name=torch.cuda.get_device_name(),results=results))


if __name__=='__main__':main()
