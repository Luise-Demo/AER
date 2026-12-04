"""Window-reset GRU/causal TCN sources for the C.3 factorial audit."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from src.body.models.reaching_decoders import ReachingGRUEncoder,ResidualMLPLatentDynamics,rollout_dynamics


class CausalResidualBlock(nn.Module):
    def __init__(self,width: int,dilation: int) -> None:
        super().__init__()
        self.dilation = int(dilation)
        self.depthwise = nn.Conv1d(width,width,3,dilation=dilation,groups=width)
        self.pointwise = nn.Conv1d(width,width,1)

    def forward(self,values: torch.Tensor) -> torch.Tensor:
        update = self.depthwise(F.pad(values,(2*self.dilation,0)))
        return values+self.pointwise(F.silu(update))


class StatelessCausalTCN(nn.Module):
    def __init__(self,width: int = 64) -> None:
        super().__init__()
        self.input_dim,self.output_dim = 96,16
        self.width = int(width)
        self.projection = nn.Sequential(nn.Linear(96,width),nn.SiLU())
        self.blocks = nn.ModuleList([CausalResidualBlock(width,d) for d in (1,2,4,8,16,32)])
        self.output_projection = nn.Linear(width,16)
        self.receptive_field_bins = 127

    def forward(self,spikes: torch.Tensor) -> torch.Tensor:
        if spikes.ndim!=3 or spikes.shape[-1]!=96:
            raise ValueError('TCN requires independent[B,time,96] windows')
        values = self.projection(spikes).transpose(1,2)
        for block in self.blocks:
            values = block(values)
        return self.output_projection(F.silu(values.transpose(1,2)))


class EncoderFactorialSource(nn.Module):
    def __init__(self,encoder: str,family: str,*,width: int = 64,history_bins: int = 100,
                 horizons: tuple[int,...] = (16,32,64,96)) -> None:
        super().__init__()
        if encoder not in ('GRU','TCN') or family not in ('C','D','F'):
            raise ValueError('Unknown encoder/source family')
        self.encoder_name,self.family = encoder,family
        self.history_bins = int(history_bins)
        self.horizons = tuple(horizons)
        self.latent_dim = 16
        self.encoder = (ReachingGRUEncoder(96,64,64,16) if encoder=='GRU' else StatelessCausalTCN(width))
        self.velocity_decoder = nn.Linear(16,2)
        self.future_heads = nn.ModuleList([nn.Linear(16,2) for _ in horizons]) if family=='D' else nn.ModuleList()
        self.dynamics = ResidualMLPLatentDynamics(16,32,dt=.004) if family=='F' else None

    def state(self,window: torch.Tensor) -> torch.Tensor:
        if window.ndim!=3 or window.shape[1:]!=(self.history_bins,96):
            raise ValueError(f'Expected exactly{self.history_bins} causal bins, got{tuple(window.shape)}')
        return self.encoder(window)[:,-1]

    def forward(self,window: torch.Tensor) -> dict[str,torch.Tensor]:
        state = self.state(window)
        result = dict(current_latent=state,current_velocity=self.velocity_decoder(state))
        if self.family=='D':
            result['future_velocity'] = torch.stack([head(state) for head in self.future_heads],dim=1)
        elif self.family=='F':
            dense = rollout_dynamics(self.dynamics,state,max(self.horizons))
            indices = torch.as_tensor(self.horizons,device=state.device)-1
            result['future_latent'] = dense.index_select(1,indices)
            result['future_velocity'] = self.velocity_decoder(result['future_latent'])
        return result

    @torch.no_grad()
    def teacher(self,sequence: torch.Tensor) -> torch.Tensor:
        if sequence.ndim!=3 or sequence.shape[1]<self.history_bins+max(self.horizons):
            raise ValueError('Insufficient explicit neural support for fixed-window teachers')
        windows = torch.stack([sequence[:,h:h+self.history_bins] for h in self.horizons],dim=1)
        states = self.state(windows.flatten(0,1))
        return states.reshape(len(sequence),len(self.horizons),16)


def initial_source(encoder: str,family: str,seed: int,*,width: int = 64,
                   history_bins: int = 100) -> EncoderFactorialSource:
    # All objectives consume identical random initialization for encoder and D0.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = EncoderFactorialSource(encoder,family,width=width,history_bins=history_bins)
        torch.manual_seed(20260914+seed)
        model.velocity_decoder.reset_parameters()
    return model
