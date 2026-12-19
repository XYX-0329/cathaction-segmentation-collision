"""Read-only CPU diagnostics on fold 1 development groups. No holdout or test data."""
from pathlib import Path
import sys, json, hashlib
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from protocol import C
from run import batch
from prepare import sha
import torch
from model import make, refine
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
work=ROOT/'runs/fold_1'
assert (work/'done.json').is_file()
sig=json.loads((ROOT/'runs/signature.json').read_text())
for name,h in sig['files'].items():assert sha(ROOT/name)==h
dev=(2,3)
D={k:np.load(ROOT/f'data/cache/g{k}.npy',mmap_mode='r') for k in dev}
def load(name):
    ck=torch.load(work/(name+'.pt'),map_location='cpu',weights_only=True)
    m=ck['meta']
    assert m['held']==1 and set(m['train'])==set(dev) and ck['step']==m['n']
    net=make(m['kind'],m['seed'],'cpu')
    net.load_state_dict(ck['net'])
    return net.eval(),m['seed']
def emit(name,rec):
    print(name,json.dumps(rec,ensure_ascii=False),flush=True)
    (HERE/(name+'.json')).write_text(json.dumps(rec,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
A,seed=load('initial')
S,sseed=load('self')
assert seed==C['seed']+110 and sseed==C['seed']+120
from audit_dev import stat,update,finish
with torch.inference_mode():
    results={k:stat() for k in ['base','self2','tiled','self_from_oof']}
    for k in dev:
        oof=np.load(work/f'oof_{k}.npy',mmap_mode='r')
        for i in np.linspace(0,len(D[k])-1,12,dtype=int):
            x=torch.from_numpy(D[k][i,0].copy()).float()[None,None].repeat(1,3,1,1)/255
            p0=p=A['A'](x).sigmoid()
            y=D[k][i,1]>0
            update(results['base'],p[0,0].numpy(),y)
            for _ in range(2):p=refine(S,'self',x,torch.ones_like(p),p0,p)[0]
            update(results['self2'],p[0,0].numpy(),y)
            tiles=x.unfold(2,128,128).unfold(3,128,128).permute(0,2,3,1,4,5).reshape(16,3,128,128)
            tiled=torch.cat([A['A'](z).sigmoid() for z in tiles.split(4)]).reshape(4,4,128,128).permute(0,2,1,3).reshape(512,512)
            update(results['tiled'],tiled.numpy(),y)
            po=p=torch.from_numpy(oof[i].copy())[None,None]
            for _ in range(2):p=refine(S,'self',x,torch.ones_like(p),po,p)[0]
            update(results['self_from_oof'],p[0,0].numpy(),y)
    emit('development_in_sample',{k:finish(r) for k,r in results.items()})
