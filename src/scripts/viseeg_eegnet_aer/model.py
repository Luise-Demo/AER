import copy
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from .common import *
from .published_eegnet import EEGNet
from src.body.models.dandi_aer import BatchedTemporalContextEncoder

def make_base():
 e=EEGNet(chans=31,time_point=150);return nn.Sequential(e,nn.Linear(e.embed_dim,5))
def historical(device):
 ck=load_checkpoint(OUT/'historical_base.pt',device);m=make_base().to(device);m.load_state_dict(ck['state_dict']);m.eval();m.requires_grad_(False);return m,ck['mean'].to(device),ck['std'].to(device)
@dataclass(frozen=True)
class Context:
 mean:torch.Tensor
 std:torch.Tensor
 x:tuple
 z:tuple
class Pointwise(nn.Module):
 def __init__(self):
  super().__init__();self.U=nn.Parameter(torch.linalg.qr(torch.randn(16,2),mode='reduced').Q);self.V=nn.Parameter(torch.linalg.qr(torch.randn(16,2),mode='reduced').Q);self.P=nn.Parameter(torch.zeros(2,11))
 def forward(self,c):return (self.U*(self.P@c)[None])@self.V.T
class Adapter(nn.Module):
 def __init__(self,base,mean,std,seed=0,static=False,pointwise=False):
  super().__init__();self.base=copy.deepcopy(base).eval();self.base.requires_grad_(False);self.register_buffer('source_mean',mean.clone());self.register_buffer('source_std',std.clone());self.static=static
  seed_all(10000+seed)
  def vector(n):
   v=torch.randn(n,11);return nn.Parameter(.1*v/v.norm(dim=0,keepdim=True))
  self.G=vector(31);self.B=vector(31);self.U=nn.Parameter(torch.linalg.qr(torch.randn(31,2),mode='reduced').Q);self.V=nn.Parameter(torch.linalg.qr(torch.randn(31,2),mode='reduced').Q);self.P=vector(2)
  seed_all(11000+seed)
  if static:self.static_code=nn.Parameter(torch.zeros(11))
  else:
   self.qx=BatchedTemporalContextEncoder(31,8);self.qz=BatchedTemporalContextEncoder(16,8);self.head=nn.Sequential(nn.Linear(96,8),nn.SiLU(),nn.Linear(8,11));nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
  if pointwise:self.add_pointwise(seed)
 def add_pointwise(self,seed):
  seed_all(30000+seed);self.pw=Pointwise().to(self.G.device)
 def train(self,mode=True):
  super().train(mode);self.base.eval();return self
 @torch.no_grad()
 def features(self,raw):
  mean=raw.double().mean((0,2),keepdim=True);std=raw.double().std((0,2),correction=0,keepdim=True).clamp_min(1e-12);x=norm(raw,mean,std);z=self.base[0].block2(self.base[0].block1(x[:,None])).squeeze(2).transpose(1,2)
  assert z.shape[1:]==(37,16)
  return Context(mean,std,tuple(x.transpose(1,2).unbind()),tuple(z.unbind()))
 def code(self,ref,ctx):
  if self.static:return self.static_code
  rx,rz=self.qx(ref.x),self.qz(ref.z);tx,tz=(rx,rz) if ref is ctx else (self.qx(ctx.x),self.qz(ctx.z));dx,dz=tx-rx,tz-rz
  return self.head(torch.cat([dx,dx.abs(),dz,dz.abs(),dx.new_zeros(64)]))
 def ops(self,c):
  diagonal=self.G@c;mix=(self.U*(self.P@c)[None])@self.V.T;return torch.eye(31,device=c.device)+torch.diag(diagonal)+mix,self.B@c,diagonal,mix
 def forward(self,raw,ctx,c):
  M,b,_,_=self.ops(c);x=(norm(raw,ctx.mean,ctx.std).transpose(1,2)@M.T+b).transpose(1,2);e=self.base[0]
  x=e.block2(e.block1(x[:,None]));x=e.block3[0](x)
  weight=e.block3[1].weight+(self.pw(c)[:,:,None,None] if hasattr(self,'pw') else 0)
  x=F.conv2d(x,weight)
  for layer in list(e.block3.children())[2:]:x=layer(x)
  return self.base[1](x.flatten(1))
 def penalty(self,ctx,c):
  M,b,d,mix=self.ops(c);scale=(self.source_std/ctx.std).float().flatten();shift=((self.source_mean-ctx.mean)/ctx.std).float().flatten()
  p=((M*scale[None]-torch.eye(31,device=c.device)).square().sum()+(b+M@shift).square().sum())/31
  if hasattr(self,'pw'):p=p+self.pw(c).square().sum()/(self.base[0].block3[1].weight.square().sum()+1e-8)
  return p,d.square().sum()+mix.square().sum()
 def regularizer(self,ref,ctx,c,rc):
  p,extra=self.penalty(ctx,c);r,_=self.penalty(ref,rc);return p+r+extra
 def params(self):return [p for p in self.parameters() if p.requires_grad]
