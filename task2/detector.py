"""Anchor-free tip detector with self and dual iterative corrections."""
import torch
from torch import nn
from torch.nn import functional as F

def layer(a,b,stride=1):
    return nn.Sequential(nn.Conv2d(a,b,3,stride,1,bias=False),nn.GroupNorm(4,b),nn.SiLU())
def tower(ch,out):
    return nn.Sequential(layer(ch,32),layer(32,32),layer(32,24),nn.Conv2d(24,out,1))

class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(layer(1,16,2),layer(16,24,2),layer(24,32))
        self.context=nn.Sequential(layer(32,48,2),layer(48,64,2),layer(64,64),layer(64,40))
        self.head=tower(72,10)
        with torch.no_grad():self.head[-1].bias.view(2,5)[:,0].fill_(-4.0)
    def forward(self,x):
        detail=self.features(x)
        context=F.interpolate(self.context(detail),size=detail.shape[2:],mode='bilinear',align_corners=False)
        return self.head(torch.cat((detail,context),1))

def decoded(z):
    raw=z.reshape(z.shape[0],2,5,*z.shape[-2:])
    return torch.cat((raw[:,:,:3].sigmoid(),(raw[:,:,3:]-3).clamp(-9,0).exp()),2)

def objective(z,y):
    p=decoded(z)
    heat=p[:,:,0].clamp(1e-6,1-1e-6)
    target=y[:,:,0];pos=(target==1).float()
    n=pos.sum().clamp_min(1)
    cls=-(pos*(1-heat).square()*heat.log()+(1-target).pow(4)*heat.square()*torch.log1p(-heat)).sum()/n
    xy=(p[:,:,1:3]-y[:,:,1:3]).abs()
    wh=(p[:,:,3:].log()-y[:,:,3:].clamp_min(1e-5).log()).abs()
    reg=((xy+wh)*pos.unsqueeze(2)).sum()/n
    return cls+reg

class Corrector(nn.Module):
    def __init__(self,dual):
        super().__init__()
        self.r=tower(16+20+10,10)
        self.b=tower(16+20,10) if dual else None
    def step(self,x,z0,z):
        # Spatial detail is retained when mapping the radiograph to stride 4.
        base=torch.cat((F.pixel_unshuffle(x,4),z0.clamp(-10,10),z.clamp(-10,10)),1)
        suggestion=self.b(base) if self.b is not None else torch.zeros_like(z)
        change=self.r(torch.cat((base,suggestion.detach()),1))
        if self.b is None:
            return z+2*change.tanh(),None
        delta=2*suggestion.tanh()
        return z+change.sigmoid()*delta,z+delta
    def forward(self,x,z0,y=None):
        z=z0.detach();out=[];loss=0.
        for _ in range(3):
            z,proposal=self.step(x,z0.detach(),z.detach())
            out.append(z)
            if y is not None:
                loss=loss+objective(z,y)
                if proposal is not None:loss=loss+objective(proposal,y)
        return out,loss/3

