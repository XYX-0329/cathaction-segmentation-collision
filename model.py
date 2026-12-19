"""Independent A0, reviewer B and repeated refinement networks."""
import torch
from torch import nn
import torch.nn.functional as F
from protocol import C,update

def block(i,o):
    return nn.Sequential(nn.Conv2d(i,o,3,padding=1),nn.GroupNorm(4,o),nn.ReLU(),
                         nn.Conv2d(o,o,3,padding=1),nn.GroupNorm(4,o),nn.ReLU())

class UNet(nn.Module):
    def __init__(self,i,w,k):
        super().__init__()
        self.e=block(i,w)
        self.d=block(w,2*w)
        self.b=block(2*w,4*w)
        self.u=block(6*w,2*w)
        self.v=block(3*w,w)
        self.out=nn.Conv2d(w,k,1)

    def forward(self,x):
        def join(a,b):
            return torch.cat((a,F.interpolate(b,scale_factor=2,mode='bilinear',align_corners=False)),1)
        a=self.e(x)
        b=self.d(F.max_pool2d(a,2))
        c=self.b(F.max_pool2d(b,2))
        return self.out(self.v(join(a,self.u(join(b,c)))))

def make(kind,seed,device):
    torch.manual_seed(seed)
    a,b,r=C['widths']
    if kind=='init':
        net={'A':UNet(3,a,1)}
    else:
        net={'R':UNet(7,r,2)}
        if kind=='dual': net['B']=UNet(5,b,3)
    return nn.ModuleDict(net).to(device)

def loss(p,y,f):
    ax=(1,2,3)
    z=p.clamp(1e-6,1-1e-6)
    ce=-((y*z.log()+(1-y)*(1-z).log())*f).sum(ax)/f.sum(ax)
    dice=(2*(p*y*f).sum(ax)+1e-6)/(((p+y)*f).sum(ax)+1e-6)
    return (ce+1-dice).mean()/2

def errors(p,y):
    m=(p>=C['threshold']).float()
    return torch.cat((1-(y-m).abs(),(y-m).relu(),(m-y).relu()),1)

def refine(net,kind,x,f,p0,p,y=None):
    base=torch.cat((x,p0,p),1)
    aux=0.
    if kind=='self':
        qa=qd=torch.zeros_like(p)
    else:
        logits=net['B'](base)
        if y is not None:
            weight=logits.new_tensor(C['review_weights']).view(1,3,1,1)
            w=errors(p,y)*f*weight
            aux=-(F.log_softmax(logits,1)*w).sum()/w.sum()
        _,qa,qd=logits.detach().softmax(1).chunk(3,1)
        if kind=='shift':
            qa,qd=[F.pad(v[:,:,:,:-32],(32,0)) for v in (qa,qd)]
    ga,gd=net['R'](torch.cat((base,qa,qd),1)).sigmoid().chunk(2,1)
    add,delete=(ga,gd) if kind=='self' else (ga*qa,gd*qd)
    if kind=='add': delete=delete*0
    return update(p,add,delete)*f,aux,(qa,qd,ga,gd)

def objective(net,kind,v):
    x,f,y=v[:,:3],v[:,3:4],v[:,4:5]
    if kind=='init':
        return loss(net['A'](x).sigmoid(),y,f)
    p=p0=v[:,5:6]
    total=0
    for _ in range(C['rounds']):
        p,aux,_=refine(net,kind,x,f,p0,p,y)
        total=total+loss(p,y,f)+aux
        p=p.detach()
    return total/C['rounds']
