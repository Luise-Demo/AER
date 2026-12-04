"""Common/native C.3 AER with matched codes and independent-window context states."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from torch.func import functional_call
from src.body.data.reaching_phasec import NeuralContext
from src.body.models.reaching_context_adaptation import (freeze,ObservationCalibration,
    TemporalContextEncoder,relative,moments)
from src.body.models.reaching_phasec2_aer import IndependentLowRankBasis,vector_basis,AERParameters
from src.body.models.reaching_phasec3 import EncoderFactorialSource


class MatchedEncoderAER(nn.Module):
    def __init__(self,base: EncoderFactorialSource,stats: dict,kind: str,*,budget: int=12,
                 rank: int=8,width: int=32,hidden: int=32) -> None:
        super().__init__()
        if kind not in ('common','native') or budget!=12 or rank!=8 or base.history_bins!=100:
            raise ValueError('C.3 cross-session uses the fixed common/native d12/r8 protocol')
        self.base=freeze(base);self.kind=kind;self.count=budget-1;self.budget=budget;self.rank=rank
        self.calibration=ObservationCalibration(stats['neural_mean'],stats['neural_std'])
        self.qx,self.qz=TemporalContextEncoder(96,width),TemporalContextEncoder(16,width)
        self.head=nn.Sequential(nn.Linear(4*width+194,hidden),nn.SiLU(),nn.Linear(hidden,budget))
        self.gain_basis=vector_basis(96,self.count);self.bias_basis=vector_basis(96,self.count)
        self.mix_left=nn.Parameter(torch.linalg.qr(torch.randn(96,rank),mode='reduced').Q)
        self.mix_right=nn.Parameter(torch.linalg.qr(torch.randn(96,rank),mode='reduced').Q)
        self.mix_map=vector_basis(rank,self.count)
        self.projection_basis=IndependentLowRankBasis(96,64,rank,self.count)
        if kind=='native':
            if base.encoder_name=='GRU':
                self.native_basis=IndependentLowRankBasis(64,192,rank,self.count)
            else:
                # Actual first temporal convolution is depthwise [64,1,3].
                self.native_basis=nn.Parameter(torch.randn(self.count,64,1,3)*.01)
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
        with torch.no_grad():
            self.head[-1].bias[0]=2.

    def normalize_source(self,x: torch.Tensor) -> torch.Tensor:
        return (x-self.calibration.source_mean)/self.calibration.source_std

    @torch.no_grad()
    def initial_latents(self,context: NeuralContext) -> list[torch.Tensor]:
        result=[]
        for raw in context.chunks:
            if len(raw)<100:
                raise ValueError('Context chunk lacks one complete 100-bin encoder window')
            # make_context already removes the first seven bins whose count
            # lookback crosses the interval boundary.  The first complete
            # encoder window therefore ends at local index 99.
            origins=torch.arange(99,len(raw),device=raw.device)
            x=self.normalize_source(raw);values=[]
            for start in range(0,len(origins),512):
                positions=origins[start:start+512,None]+torch.arange(-99,1,device=raw.device)[None,:]
                values.append(self.base.state(x[positions]))
            result.append(torch.cat(values))
        return result

    def operators(self,code: torch.Tensor) -> dict[str,torch.Tensor]:
        if code.shape!=(self.count,):
            raise ValueError('Changed target code budget')
        diagonal=self.gain_basis@code;bias=self.bias_basis@code;mix_weights=self.mix_map@code
        mixing=(self.mix_left*mix_weights[None,:])@self.mix_right.T
        result=dict(diagonal=diagonal,bias=bias,mixing_weights=mix_weights,mixing=mixing,
            projection=self.projection_basis.matrix(code))
        if self.kind=='native':
            result['native']=(self.native_basis.matrix(code) if self.base.encoder_name=='GRU' else
                              torch.einsum('k,kcit->cit',code,self.native_basis))
        return result

    def infer(self,reference: NeuralContext,target: NeuralContext,*,
              reference_latents: list[torch.Tensor]|None=None,
              target_latents: list[torch.Tensor]|None=None) -> AERParameters:
        rm,rs=moments(reference);tm,ts=moments(target)
        cx=relative(self.qx([self.normalize_source(x) for x in target.chunks]),
                    self.qx([self.normalize_source(x) for x in reference.chunks]))
        rz=self.initial_latents(reference) if reference_latents is None else reference_latents
        tz=self.initial_latents(target) if target_latents is None else target_latents
        cz=relative(self.qz(tz),self.qz(rz))
        output=self.head(torch.cat((cx,cz,self.calibration.explicit_stats(tm,ts,rm,rs))))
        return AERParameters(tm,ts,output[0].sigmoid(),output.new_ones(()),output[1:],cx,cz,self.operators(output[1:]))

    def state(self,raw: torch.Tensor,p: AERParameters) -> torch.Tensor:
        if raw.ndim!=3 or raw.shape[1:]!=(100,96) or p.operators is None:
            raise ValueError('Adapted query must be a complete independent100bin window')
        enc=self.base.encoder;op=p.operators
        x=self.calibration(raw,p.mean,p.std,p.alpha_o)
        x=x*(1+op['diagonal'])+((x@self.mix_right)*op['mixing_weights'])@self.mix_left.T+op['bias']
        projected=enc.projection[1](F.linear(x,enc.projection[0].weight+op['projection'],enc.projection[0].bias))
        if self.base.encoder_name=='GRU':
            if self.kind=='native':
                try:
                    hidden,_=functional_call(enc.gru,{'weight_ih_l0':enc.gru.weight_ih_l0+op['native']},(projected,))
                finally:
                    enc.gru._update_flat_weights()
            else:
                hidden,_=enc.gru(projected)
            return enc.output_projection(hidden[:,-1])
        values=projected.transpose(1,2)
        for index,block in enumerate(enc.blocks):
            if index==0 and self.kind=='native':
                update=F.conv1d(F.pad(values,(2*block.dilation,0)),
                    block.depthwise.weight+op['native'],block.depthwise.bias,
                    dilation=block.dilation,groups=64)
                values=values+block.pointwise(F.silu(update))
            else:
                values=block(values)
        return enc.output_projection(F.silu(values[:,:,-1]))

    def penalty(self,p: AERParameters) -> tuple[torch.Tensor,torch.Tensor,torch.Tensor]:
        op=p.operators;c=self.calibration
        mean=(1-p.alpha_o)*c.source_mean+p.alpha_o*p.mean
        std=((1-p.alpha_o)*c.source_std.log()+p.alpha_o*p.std.log()).exp().clamp_min(1e-8)
        matrix=torch.eye(96,device=mean.device)+torch.diag(op['diagonal'])+op['mixing']
        effective=matrix*(c.source_std/std)[None,:]
        bias=op['bias']+matrix@((c.source_mean-mean)/std)
        result=((effective-torch.eye(96,device=mean.device))**2).sum()/96+bias.square().sum()/96
        result=result+op['projection'].square().sum()/self.base.encoder.projection[0].weight.square().sum().clamp_min(1e-8)
        if self.kind=='native':
            original=(self.base.encoder.gru.weight_ih_l0 if self.base.encoder_name=='GRU' else
                      self.base.encoder.blocks[0].depthwise.weight)
            result=result+op['native'].square().sum()/original.square().sum().clamp_min(1e-8)
        return result,op['diagonal'].square().sum(),op['mixing'].square().sum()

    @torch.no_grad()
    def modulation_audit(self) -> dict:
        reference=next(self.head.parameters());directions=[]
        for code in torch.eye(self.count,device=reference.device,dtype=reference.dtype):
            op=self.operators(code)
            directions.append(torch.cat([op[key].flatten() for key in ('diagonal','bias','mixing','projection')]+
                ([op['native'].flatten()] if self.kind=='native' else [])))
        singular=torch.linalg.svdvals(torch.stack(directions).double())
        return dict(kind=self.kind,encoder=self.base.encoder_name,target_outputs=self.budget,O_gate=1,
            operator_coefficients=self.count,shared_code_across_operators=True,
            independent_operator_directions=int((singular>singular.max()*1e-7).sum()),
            source_frozen_parameters=sum(p.numel() for p in self.base.parameters()),
            shared_adapter_parameters=sum(p.numel() for p in self.parameters() if p.requires_grad),
            common_projection_per_direction_rank=8,channel_mixing_rank_bound=8,
            native_operator=('none' if self.kind=='common' else 'W_ih' if self.base.encoder_name=='GRU' else 'first_depthwise_temporal_conv'),
            native_operator_flattened_rank_bound=(0 if self.kind=='common' else 64 if self.base.encoder_name=='GRU' else 3),
            context_qz_independent_reset_windows=True,empirical_moment_values=192)
