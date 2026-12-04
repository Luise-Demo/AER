from __future__ import annotations
import torch
from torch import nn


class EEGNet(nn.Module):
    """EEGNet-8,2, PyTorch port of ARL's 2018 model with 200 Hz input."""
    def __init__(self,cfg:dict):
        super().__init__(); m=cfg['models']['eegnet']; c=cfg['input']['channels']; t=cfg['input']['samples']
        f1,d,f2=m['F1'],m['D'],m['F2']; k=m['temporal_kernel']; ks=m['separable_kernel']
        def bn(n): return nn.BatchNorm2d(n,eps=m['batchnorm_eps'],momentum=m['batchnorm_momentum'])
        self.temporal=nn.Conv2d(1,f1,(1,k),bias=False)
        self.temporal_pad=nn.ZeroPad2d(((k-1)//2,k//2,0,0))
        self.bn1=bn(f1)
        self.spatial=nn.Conv2d(f1,f1*d,(c,1),groups=f1,bias=False)
        self.bn2=bn(f1*d)
        self.pool1=nn.AvgPool2d((1,m['pool_sizes'][0])); self.drop1=nn.Dropout(m['dropout'])
        self.sep_pad=nn.ZeroPad2d(((ks-1)//2,ks//2,0,0))
        self.depthwise=nn.Conv2d(f1*d,f1*d,(1,ks),groups=f1*d,bias=False)
        self.pointwise=nn.Conv2d(f1*d,f2,(1,1),bias=False)
        self.bn3=bn(f2);self.pool2=nn.AvgPool2d((1,m['pool_sizes'][1]));self.drop2=nn.Dropout(m['dropout'])
        self.classifier=nn.Linear(f2*(t//m['pool_sizes'][0]//m['pool_sizes'][1]),3)
        self.act=nn.ELU();self.spatial_max=m['spatial_max_norm'];self.head_max=m['classifier_max_norm']
        for layer in self.modules():
            if isinstance(layer,(nn.Conv2d,nn.Linear)):
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None: nn.init.zeros_(layer.bias)

    def forward(self,x:torch.Tensor)->torch.Tensor:
        x=x.unsqueeze(1)
        x=self.bn1(self.temporal(self.temporal_pad(x)))
        x=self.drop1(self.pool1(self.act(self.bn2(self.spatial(x)))))
        x=self.drop2(self.pool2(self.act(self.bn3(self.pointwise(self.depthwise(self.sep_pad(x)))))))
        return self.classifier(x.flatten(1))

    @torch.no_grad()
    def constrain(self):
        for weight,limit in [(self.spatial.weight,self.spatial_max),(self.classifier.weight,self.head_max)]:
            norms=weight.flatten(1).norm(dim=1,keepdim=True)
            weight.mul_((limit/norms.clamp_min(1e-12)).clamp(max=1).view((-1,)+(1,)*(weight.ndim-1)))


class GRU(nn.Module):
    def __init__(self,cfg:dict):
        super().__init__();m=cfg['models']['gru']
        self.gru=nn.GRU(cfg['input']['channels'],m['hidden_size'],num_layers=1,batch_first=True,bidirectional=False)
        self.classifier=nn.Linear(m['hidden_size'],3)
    def forward(self,x:torch.Tensor)->torch.Tensor:
        # Canonical cache is B,C,T; GRU receives B,2000,59. No hidden state carry.
        hidden,_=self.gru(x.transpose(1,2).contiguous())
        return self.classifier(hidden.mean(dim=1))


class SmallCNN(nn.Module):
    def __init__(self,cfg:dict):
        super().__init__();m=cfg['models']['cnn']; c=cfg['input']['channels'];layers=[]
        for width,kernel,stride in zip(m['widths'],m['kernels'],m['strides']):
            layers += [nn.Conv1d(c,width,kernel,stride=stride,padding=kernel//2,bias=False),nn.BatchNorm1d(width),nn.ELU()]
            c=width
        self.features=nn.Sequential(*layers,nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Dropout(m['dropout']))
        self.classifier=nn.Linear(c,3)
    def forward(self,x:torch.Tensor)->torch.Tensor:
        return self.classifier(self.features(x))


def build_model(name:str,cfg:dict)->nn.Module:
    return {'eegnet':EEGNet,'gru':GRU,'cnn':SmallCNN}[name](cfg)
