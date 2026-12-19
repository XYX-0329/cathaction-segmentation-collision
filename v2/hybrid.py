"""V2: hybrid U-Net + feedback head, optional independent error reviewer."""
import torch
from torch import nn
from torch.nn import functional as F
from protocol import C
from model import UNet,errors

class Context(nn.Module):
    """One pre-LN transformer block. Token stride 16, depthwise positional encoding."""
    def __init__(self):
        super().__init__()
        self.position=nn.Conv2d(64,64,3,padding=1,groups=64)
        self.norm=nn.LayerNorm(64)
        self.qkv=nn.Linear(64,192)
        self.out=nn.Linear(64,64)
        self.ff=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,128),nn.GELU(),nn.Linear(128,64))
        self.mix=nn.Conv2d(64,64,1)
    def forward(self,x):
        t=F.avg_pool2d(x,4)
        b,c,h,w=t.shape
        z=(t+self.position(t)).flatten(2).transpose(1,2)
        q,k,v=self.qkv(self.norm(z)).reshape(b,h*w,3,4,16).permute(2,0,3,1,4).unbind(0)
        att=(q@k.transpose(-1,-2)*0.25).softmax(-1)@v
        z=z+self.out(att.transpose(1,2).reshape(b,h*w,c))
        z=z+self.ff(z)
        t=self.mix(z.transpose(1,2).reshape(b,c,h,w))
        return x+F.interpolate(t,size=x.shape[-2:],mode='bilinear',align_corners=False)

def features(x):
    gray=x[:,:1]
    def avg(k):
        return F.avg_pool2d(gray,k,1,k//2,count_include_pad=False)
    return torch.cat([(gray-.5)*4,((avg(5)-gray)*16).clamp(-3,3),
                      ((avg(13)-gray)*12).clamp(-3,3)],1)

def trunk(i,w,o):
    net=UNet(i,w,o)
    # Keep negative features at the output and permit activation of either class.
    for m in (net.e,net.d,net.b,net.u,net.v):
        m[2]=nn.SiLU();m[5]=nn.SiLU()
    net.out=nn.Sequential(nn.Conv2d(w,w,3,padding=1),nn.SiLU(),nn.Conv2d(w,o,1))
    return net

def make(kind,seed,device):
    torch.manual_seed(seed)
    if kind in ('cnn','init'):
        a=trunk(3,16,1)
        if kind=='init':a.b=nn.Sequential(a.b,Context())
        d={'A':a}
    else:
        assert kind in ('dual','self')
        # identical recurrent head initialization and explicit error supervision
        d={'R':trunk(7,8,4)}
        if kind=='dual':d['B']=trunk(5,8,3)
    return nn.ModuleDict(d).to(device)

def loss(z,y):
    p=z.sigmoid()
    ce=F.binary_cross_entropy_with_logits(z,y,pos_weight=z.new_tensor([3.]))
    dice=(2*(p*y).sum()+1)/((p+y).sum()+1)
    return .5*(ce+1-dice)

def error_loss(z,target):
    w=target*z.new_tensor([1.,6.,6.]).view(1,3,1,1)
    return -(z.log_softmax(1)*w).sum()/w.sum().clamp_min(1)

def step(net,kind,x,p0,p,y=None):
    # Per-round supervision is derived solely from training masks, never an input.
    base=torch.cat([x,p0,p],1)
    aux=0.
    if y is not None:target=errors(p,y)
    if kind=='self':
        add=remove=torch.zeros_like(p)
    else:
        b=net['B'](base)
        if y is not None:aux=error_loss(b,target)
        _,add,remove=b.detach().softmax(1).chunk(3,1)
        if kind=='shift':
            add,remove=(F.pad(v[:,:,:,:-32],(32,0)) for v in (add,remove))
        if kind=='add':remove=torch.zeros_like(remove)
    out=net['R'](torch.cat([base,add,remove],1))
    if y is not None:aux=aux+error_loss(out[:,1:],target)
    # Retain original evidence; gated by learned convolutional feedback from B.
    z=0.5*torch.logit(p.clamp(1e-4,1-1e-4))+out[:,:1]+2*(add-remove)
    new=z.sigmoid()
    if kind=='add':new=torch.maximum(p,new)
    return new,aux,z

def refine(net,kind,x,f,p0,p,y=None):
    new,aux,z=step(net,kind,x,p0,p,y)
    return new*f,aux,z

def objective(net,kind,v,diagnose=False):
    x,y=features(v[:,:3]),v[:,4:5]
    if kind in ('init','cnn'):
        z=net['A'](x)
        value=loss(z,y)
        if not diagnose:return value
        p=z.detach().sigmoid()
    else:
        p=p0=v[:,5:6]
        value=0.
        for _ in range(C['rounds']):
            p,aux,z=step(net,kind,x,p0,p,y)
            value=value+(loss(z,y)+.25*aux)/C['rounds']
            p=p.detach()
    if not diagnose:return value
    mask=(p>=.5).float()
    return value,torch.stack([y.sum(),mask.sum(),(mask*y).sum(),p.max(),(mask.sum((1,2,3))==0).float().sum()]).detach()

