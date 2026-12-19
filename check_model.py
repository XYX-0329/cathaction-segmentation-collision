"""Offline synthetic diagnostic. Does not read scans or create model checkpoints."""
import json, sys
from protocol import C, ROOT
import torch
from model import make,objective,refine

def check():
    assert Path(sys.prefix).resolve() == ROOT/'.venv'
    device='mps' if torch.backends.mps.is_available() else 'cpu'
    print('PyTorch',torch.__version__,device,flush=True)
    torch.manual_seed(C['seed'])
    v=torch.rand(2,6,128,128)
    v[:,3]=1
    v[:,4]=0
    v[:,4,24:120,64:66]=1
    v=v.to(device)
    for kind in ['init','self','dual']:
        net=make(kind,C['seed'],device)
        value=objective(net,kind,v)
        value.backward()
        assert torch.isfinite(value).item()
        assert all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in net.parameters())
        if kind=='dual':
            with torch.no_grad():
                x,f,p0=v[:,:3],v[:,3:4],v[:,5:6]
                for variant in ['dual','add','shift']:
                    p=p0
                    for i in range(C['rounds']):
                        old=p
                        p,_,_=refine(net,variant,x,f,p0,p)
                        assert ((p>=0)&(p<=1)).all().item()
                        if variant=='add':assert (p>=old).all().item()
        print(kind,'PASS', flush=True)
    (ROOT/'checks').mkdir(exist_ok=True)
    result={'torch':str(torch.__version__),'device':device,'synthetic':True,'rounds':C['rounds'],'backward':True}
    (ROOT/'checks/model.json').write_text(json.dumps(result,indent=2))
    print('PASS | 仅合成数据，无训练断点。')

if __name__=='__main__':
    from pathlib import Path
    check()
