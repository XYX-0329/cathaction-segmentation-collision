"""Binary SegFormer-B0. Local PyTorch implementation, no downloads."""
import torch
from torch import nn
from torch.nn import functional as F

def flat(x):
    return x.flatten(2).transpose(1,2)

def spatial(z,h,w):
    return z.transpose(1,2).reshape(z.shape[0],z.shape[-1],h,w).contiguous()

class Block(nn.Module):
    def __init__(self,c,heads,r):
        super().__init__()
        self.heads=heads
        self.pre=nn.LayerNorm(c,eps=1e-6)
        self.q=nn.Linear(c,c)
        self.kv=nn.Linear(c,2*c)
        self.proj=nn.Linear(c,c)
        self.reduce=nn.Conv2d(c,c,r,r) if r>1 else None
        if r>1:self.srnorm=nn.LayerNorm(c,eps=1e-6)
        self.norm=nn.LayerNorm(c,eps=1e-6)
        self.mlp_in=nn.Linear(c,4*c)
        self.mix=nn.Conv2d(4*c,4*c,3,padding=1,groups=4*c)
        self.mlp_out=nn.Linear(4*c,c)
    def forward(self,x,h,w):
        b,n,c=x.shape
        d=c//self.heads
        z=self.pre(x)
        q=self.q(z).reshape(b,n,self.heads,d).transpose(1,2)
        if self.reduce is not None:
            z=self.srnorm(flat(self.reduce(spatial(z,h,w))))
        k,v=self.kv(z).reshape(b,z.size(1),2,self.heads,d).permute(2,0,3,1,4).unbind(0)
        # Split queries at full resolution to cap the peak activation memory.
        kt=k.transpose(-1,-2)
        joined=torch.cat([((a@kt)*(d**-0.5)).softmax(-1)@v for a in q.split(2048,dim=2)],dim=2)
        x=x+self.proj(joined.transpose(1,2).reshape(b,n,c))
        u=self.mlp_in(self.norm(x))
        return x+self.mlp_out(F.gelu(flat(self.mix(spatial(u,h,w)))))

class Stage(nn.Module):
    def __init__(self,ci,c,k,s,heads,r):
        super().__init__()
        self.embed=nn.Conv2d(ci,c,k,stride=s,padding=k//2)
        self.input_norm=nn.LayerNorm(c,eps=1e-6)
        self.blocks=nn.ModuleList([Block(c,heads,r) for _ in range(2)])
        self.out_norm=nn.LayerNorm(c,eps=1e-6)
    def forward(self,x):
        x=self.embed(x)
        h,w=x.shape[-2:]
        z=self.input_norm(flat(x))
        for layer in self.blocks:z=layer(z,h,w)
        return spatial(self.out_norm(z),h,w)

class SegFormerB0(nn.Module):
    def __init__(self):
        super().__init__()
        widths=(32,64,160,256)
        params=zip((3,)+widths[:-1],widths,(7,3,3,3),(4,2,2,2),(1,2,5,8),(8,4,2,1))
        self.stages=nn.ModuleList([Stage(*args) for args in params])
        self.project=nn.ModuleList([nn.Conv2d(c,256,1) for c in widths])
        self.decode=nn.Sequential(nn.Conv2d(1024,256,1,bias=False),nn.BatchNorm2d(256),
                                  nn.ReLU(),nn.Conv2d(256,1,1))
        for mod in self.modules():
            if isinstance(mod,nn.Linear):
                nn.init.trunc_normal_(mod.weight,std=.02)
                nn.init.zeros_(mod.bias)
    def forward(self,x):
        size=x.shape[-2:]
        outs=[]
        for stage,proj in zip(self.stages,self.project):
            x=stage(x)
            z=proj(x)
            if outs:z=F.interpolate(z,size=outs[0].shape[-2:],mode='bilinear',align_corners=False)
            outs.append(z)
        fused=self.decode(torch.cat(outs[::-1],1))
        return F.interpolate(fused,size=size,mode='bilinear',align_corners=False)

def make(kind,seed,device):
    if kind=='init':
        torch.manual_seed(seed)
        return nn.ModuleDict({'A':SegFormerB0()}).to(device)
    from hybrid import make as same_refiners
    assert kind in ('self','dual')
    return same_refiners(kind,seed,device)

