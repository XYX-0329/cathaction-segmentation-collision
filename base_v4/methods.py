"""Three independent changes to the existing tuned SegFormer-B0."""
import numpy as np
import torch
from torch.nn import functional as F
from base_v3.models import Binary, criterion, features

class SequenceModel(Binary):
    """2.5D offline model. The three channels encode past, current, and future."""
    def forward(self,x):
        local=features(x[:,1:2])
        coarse=self.core((x-self.mean)/self.std)
        return coarse+self.detail(torch.cat([local,coarse],1))

def skeleton(x, steps=5):
    # Soft skeletonization, Shit et al., CVPR 2021. Cross-shaped erosion.
    skel=torch.zeros_like(x)
    for _ in range(steps+1):
        eroded=-torch.maximum(F.max_pool2d(-x,(3,1),1,(1,0)),
                             F.max_pool2d(-x,(1,3),1,(0,1)))
        residue=F.relu(x-F.max_pool2d(eroded,3,1,1))
        skel=skel+F.relu(residue-skel*residue)
        x=eroded
    return skel

def center_loss(p,y):
    s,t=skeleton(p),skeleton(y)
    precision=((s*y).sum()+1)/(s.sum()+1)
    recall=((p*t).sum()+1)/(t.sum()+1)
    return 1-2*precision*recall/(precision+recall).clamp_min(1e-7)

def miss_loss(z,y):
    # Weight the foreground pixels that the current model finds difficult.
    weight=y*(1-z.detach().sigmoid()).square()
    return (weight*F.softplus(-z)).sum()/y.sum().clamp_min(1)

def objective(z,y,arm):
    base=criterion(z,y,'tuned')
    if arm=='temporal':
        return base
    if arm=='center':
        return .8*base+.2*center_loss(z.sigmoid(),y)
    if arm=='miss':
        return base+.05*miss_loss(z,y)
    raise ValueError(arm)

def sample(a,size,rng,neighbors,temporal):
    # Keep the same order of RNG calls as V3. Mask always comes from the center.
    batch=np.empty((4,4 if temporal else 2,size,size),np.float32)
    for j,dest in enumerate(batch):
        i=int(rng.integers(len(a)))
        u,v=rng.integers(513-size,size=2)
        if j<2:
            fg=np.flatnonzero(a[i,1])
            if fg.size:
                u,v=np.clip(np.array(divmod(int(rng.choice(fg)),512))-rng.integers(16,size-16,2),0,512-size)
        indices=neighbors[i] if temporal else [i]
        crop=np.stack([a[q,0,u:u+size,v:v+size] for q in indices]+[a[i,1,u:u+size,v:v+size]])
        if rng.integers(2):
            crop=crop[:,:,::-1]
        dest[:]=np.rot90(crop,int(rng.integers(4)),axes=(1,2))/np.float32(255.)
        dest[:-1]=np.clip((dest[:-1]-.5)*rng.uniform(.85,1.15)+rng.uniform(.44,.56),0,1)
    return torch.from_numpy(batch).to('mps')

def smoke(path,seed):
    # Synthetic examples only. Never read a held-out frame for the smoke test.
    device='mps'
    target=torch.zeros((2,1,64,64),device=device)
    target[:,:,8:56,31:34]=1
    broken=target.clone()
    broken[:,:,24:40]=0
    assert float(center_loss(target,target))<1e-6
    assert float(center_loss(broken,target))>0
    assert float(miss_loss(target*-4,target))>float(miss_loss(target*4,target))
    assert float(miss_loss(target,torch.zeros_like(target)))==0.
    torch.manual_seed(seed)
    net=SequenceModel('segformer',path).to(device)
    x=torch.rand(2,1,64,64,device=device)
    net.eval()
    with torch.no_grad():
        ref=Binary.forward(net,x)
        same=net(x.repeat(1,3,1,1))
        assert torch.allclose(ref,same,atol=1e-4,rtol=1e-4)
    net.train()
    results={}
    for arm in ('temporal','center','miss'):
        net.zero_grad(set_to_none=True)
        if arm=='temporal':
            inp=torch.cat([x*.85,x,x*1.1],dim=1).requires_grad_(True)
            z=net(inp)
        else:
            z=Binary.forward(net,x)
        val=objective(z,target,arm)
        val.backward()
        assert torch.isfinite(val).item() and torch.isfinite(net.detail[-1].weight.grad).all().item()
        if arm=='temporal':
            assert (inp.grad.abs().sum((0,2,3))>0).all().item()
        results[arm]=float(val.detach())
    return results
