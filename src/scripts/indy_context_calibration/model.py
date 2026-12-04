"""Checkpoint-local context encoding and matched initializations for part B."""
import copy
from dataclasses import dataclass
import torch
from torch import nn
from src.body.models.reaching_context_adaptation import moments, relative
from src.body.models.reaching_phasec2_aer import AERParameters
from src.body.models.reaching_aer_benchmark import BenchmarkAER
from src.body.models.dandi_aer import batch_context_encoders
from src.body.trainers.reaching_aer_benchmark.runtime import seed_all
from .common import GROUPS, identity, tensor_hash


@dataclass(frozen=True)
class FrozenContext:
    mean: torch.Tensor
    std: torch.Tensor
    x: tuple
    z: tuple
    key: str


class CalibrationAER(BenchmarkAER):
    def __init__(self,base,stats,group):
        super().__init__(base,stats,mode='static_moments' if group==1 else 'aer')
        self.group=group
        if group==1:
            del self.static_gate
        elif group in (3,4,5):
            self.head[-1]=nn.Linear(self.head[-1].in_features,11)
        batch_context_encoders(self)

    @torch.no_grad()
    def features(self,ctx,sid,base_hash):
        tm,ts=moments(ctx)
        scale='self' if self.group in (5,6) else 'source'
        key=identity(dict(base=base_hash,session=sid,intervals=ctx.intervals_s.tolist(),contract=ctx.contract_sha256,
                          scale=scale,mean=tensor_hash({'mean':self.calibration.source_mean,'std':self.calibration.source_std}) if scale=='source' else 'prefix_population'))
        if self.group==1: return FrozenContext(tm,ts,(),(),key)
        m,s=(tm,ts) if scale=='self' else (self.calibration.source_mean,self.calibration.source_std)
        xs=tuple((x-m)/s for x in ctx.chunks)
        # Registered 32 and 60 s prefixes consist entirely of equal 4 s chunks.
        zs=self.base.encoder(torch.stack(xs))[:,self.history_bins-1:]
        return FrozenContext(tm,ts,xs,tuple(zs.unbind()),key)

    def embedding(self,ctx):
        return self.qx(ctx.x),self.qz(ctx.z)

    def head_input(self,reference,target,ref_embedding,current_embedding):
        cx=relative(current_embedding[0],ref_embedding[0]);cz=relative(current_embedding[1],ref_embedding[1])
        raw=self.calibration.explicit_stats(target.mean,target.std,reference.mean,reference.std)
        if self.group in (4,5,6): raw=torch.zeros_like(raw)
        return torch.cat((cx,cz,raw)),cx,cz

    def state(self,reference,target,ref_embedding=None):
        if self.group==1:
            code=self.static_code; gate=code.new_ones(());cx=cz=code.new_empty(0)
        else:
            if ref_embedding is None: ref_embedding=self.embedding(reference)
            emb=ref_embedding if reference is target else self.embedding(target)
            features,cx,cz=self.head_input(reference,target,ref_embedding,emb)
            output=self.head(features)
            if self.group in (2,6): gate,code=output[0].sigmoid(),output[1:]
            else: gate,code=output.new_ones(()),output
        return AERParameters(target.mean,target.std,gate,code.new_ones(()),code,cx,cz,self.operators(code))


def template(base,stats,seed):
    seed_all(seed)
    return CalibrationAER(copy.deepcopy(base),stats,2)


def paired_model(base,stats,group,initial):
    model=CalibrationAER(copy.deepcopy(base),stats,group)
    old=initial.state_dict(); state=model.state_dict(); checked={}
    with torch.no_grad():
        for key,v in state.items():
            if key=='static_code': target=old['head.2.bias'][1:]
            elif key in ('head.2.weight','head.2.bias') and group in (3,4,5): target=old[key][1:]
            else: target=old[key]
            target=target.to(v.device)
            assert v.shape==target.shape
            v.copy_(target); assert torch.equal(v,target); checked[key]=tensor_hash({key:v})
    return model,checked
