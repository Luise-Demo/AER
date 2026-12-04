"""Exact three-tap causal depthwise convolution via shifts and channelwise products."""
from __future__ import annotations
import torch
from torch.nn import functional as F


def causal_depthwise(x: torch.Tensor,weight: torch.Tensor,bias: torch.Tensor|None,
                     dilation: int) -> torch.Tensor:
    if x.ndim!=3 or weight.shape!=(x.shape[1],1,3):
        raise ValueError('Expected[B,C,T] and depthwise[C,1,3]')
    output=x*weight[:,0,2][None,:,None]
    for tap in (0,1):
        lag=(2-tap)*dilation
        if lag<x.shape[-1]:
            shifted=F.pad(x[:,:,:-lag],(lag,0))
            output=output+shifted*weight[:,0,tap][None,:,None]
    if bias is not None:
        output=output+bias[None,:,None]
    return output
