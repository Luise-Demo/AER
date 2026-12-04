"""Separate callable future corrections in each frozen C.3 adapted coordinate system."""
from __future__ import annotations
import copy
import torch
from torch import nn
from src.body.models.reaching_context_adaptation import FunctionBasis,freeze
from src.body.models.reaching_decoders import rollout_dynamics
from src.body.models.reaching_phasec3 import EncoderFactorialSource


class DirectHeadOracle(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight=nn.Parameter(torch.zeros(4,2,16));self.bias=nn.Parameter(torch.zeros(4,2))

    def forward(self,z: torch.Tensor) -> torch.Tensor:
        return torch.einsum('ni,hoi->nho',z,self.weight)+self.bias


def source_future(base: EncoderFactorialSource,z: torch.Tensor) -> torch.Tensor:
    if base.family=='F':
        dense=rollout_dynamics(base.dynamics,z,96)
        return base.velocity_decoder(dense[:,[15,31,63,95]])
    if base.family=='D':
        return torch.stack([head(z) for head in base.future_heads],1)
    raise ValueError('Cross future correction requires D/F sources')


def new_oracle(base: EncoderFactorialSource) -> nn.Module:
    if base.family=='F':
        return copy.deepcopy(base.dynamics).requires_grad_(True)
    if base.family=='D':
        return DirectHeadOracle().to(base.velocity_decoder.weight.device)
    raise ValueError(base.family)


def oracle_prediction(base: EncoderFactorialSource,oracle: nn.Module,z: torch.Tensor) -> torch.Tensor:
    if base.family=='F':
        return base.velocity_decoder(rollout_dynamics(oracle,z,96)[:,[15,31,63,95]])
    return source_future(base,z)+oracle(z)


def oracle_function(base: EncoderFactorialSource,oracle: nn.Module,z: torch.Tensor) -> torch.Tensor:
    return oracle(z)-base.dynamics(z) if base.family=='F' else oracle(z).flatten(1)


def corrected_future(base: EncoderFactorialSource,basis: FunctionBasis,z: torch.Tensor,
                     coefficients: torch.Tensor) -> torch.Tensor:
    if base.family=='D':
        return source_future(base,z)+basis(z,coefficients).reshape(len(z),4,2)
    # The affine function is fixed during the96recursive steps of a query.
    weight=basis.mean+torch.einsum('k,kio->io',coefficients,basis.basis)
    def corrected(state: torch.Tensor) -> torch.Tensor:
        return base.dynamics(state)+state@weight[:-1]+weight[-1]
    return base.velocity_decoder(rollout_dynamics(corrected,z,96)[:,[15,31,63,95]])


class SharedFutureCode(nn.Module):
    def __init__(self,rank: int=4) -> None:
        super().__init__();self.coefficients=nn.Parameter(torch.zeros(rank))

    def forward(self,features: torch.Tensor|None=None) -> torch.Tensor:
        return self.coefficients


class ContextFutureCode(nn.Module):
    """Runs only after the fixed validation residual gate; same head for F and D."""
    def __init__(self,rank: int=4,width: int=32,hidden: int=32,diagnostics: int=12) -> None:
        super().__init__()
        self.head=nn.Sequential(nn.Linear(4*width+2*diagnostics,hidden),nn.SiLU(),nn.Linear(hidden,rank))
        self.context_features=4*width
        self.register_buffer('diagnostic_scale',torch.ones(diagnostics))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)

    def forward(self,features: torch.Tensor) -> torch.Tensor:
        if features.ndim!=1 or len(features)!=self.head[0].in_features:
            raise ValueError('Context future input must have the registered neural-only shape')
        context=features[:self.context_features]
        delta=features[self.context_features:self.context_features+len(self.diagnostic_scale)]/self.diagnostic_scale.clamp_min(1e-6)
        return self.head(torch.cat((context,delta,delta.abs())))


def fit_callable_basis(bank: torch.Tensor,functions: torch.Tensor,rank: int=4) -> tuple[FunctionBasis,dict]:
    if bank.ndim!=2 or bank.shape[1]!=16 or functions.shape[1]!=len(bank) or functions.shape[2] not in (8,16):
        raise ValueError('Each F or four-head direct bank must use its own16D adapted states')
    count,points,outputs=functions.shape
    if rank>=count:
        raise ValueError('Function basis rank must be less than the meta-train session count')
    # The legacy builder assumes equal input/output widths; direct outputs have8features.
    values=functions.double().flatten(1);mean=values.mean(0)
    _,singular,vt=torch.linalg.svd(values-mean,full_matrices=False)
    for index in range(rank):
        pivot=vt[index].abs().argmax();vt[index]*=vt[index,pivot].sign()
    direction=vt[:rank]*(singular[:rank]/max(count-1,1)**.5)[:,None]
    targets=torch.cat((mean[None],direction)).reshape(rank+1,points,outputs)
    design=torch.cat((bank.double(),torch.ones(points,1,device=bank.device,dtype=torch.double)),1)
    gram=design.T@design+1e-6*torch.eye(design.shape[1],device=bank.device,dtype=torch.double)
    weights=torch.linalg.solve(gram,torch.einsum('ni,kno->kio',design,targets))
    fitted=torch.einsum('ni,kio->kno',design,weights)
    rmse=(fitted-targets).square().mean().sqrt()
    basis=FunctionBasis(weights[0].float(),weights[1:].float())
    info=dict(function_variance_retained=float(singular[:rank].square().sum()/singular.square().sum().clamp_min(1e-30)),
        callable_distillation_rmse=float(rmse),
        callable_distillation_relative_rmse=float(rmse/targets.square().mean().sqrt().clamp_min(1e-12)),
        effective_function_rank=int((singular>singular.max().clamp_min(1e-30)*1e-7).sum()),
        output_features=outputs,state_features=16,basis_rank=rank,function_svd_only=True,
        fit_scope='meta_train_functions_only',basis_shared_across_encoder=False)
    return freeze(basis),info


@torch.no_grad()
def project_oracle(basis: FunctionBasis,bank: torch.Tensor,target_function: torch.Tensor) -> torch.Tensor:
    zero=bank.new_zeros(basis.rank);mean=basis(bank,zero)
    columns=torch.stack([(basis(bank,unit)-mean).flatten() for unit in torch.eye(basis.rank,device=bank.device)],1)
    target=(target_function-mean).flatten()
    gram=columns.double().T@columns.double()+1e-6*torch.eye(basis.rank,device=bank.device,dtype=torch.double)
    return torch.linalg.solve(gram,columns.double().T@target.double()).float()
