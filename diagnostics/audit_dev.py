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
work=ROOT/'runs/fold_1'
assert (work/'done.json').is_file()
sig=json.loads((ROOT/'runs/signature.json').read_text())
for name,h in sig['files'].items():assert sha(ROOT/name)==h
dev=(2,3)
D={k:np.load(ROOT/f'data/cache/g{k}.npy',mmap_mode='r') for k in dev}
def emit(name,rec):
    print(name,json.dumps(rec,ensure_ascii=False),flush=True)
    (HERE/(name+'.json')).write_text(json.dumps(rec,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
seed=C['seed']+110
sseed=C['seed']+120
def replay(seed,n):
    counts=[]
    for i in range(1,n+1):
        v=batch(D,{},seed*10000+i)
        y=v[:,4]
        assert ((y==0)|(y==1)).all()
        counts.extend(y.sum((1,2)).astype(int).tolist())
    t=np.array(counts).reshape(-1,C['batch'])
    return dict(total=t.size,empty=int((t==0).sum()),fg=float(t.mean()/C['patch']**2),all_empty_batches=int((t.sum(1)==0).sum()),batches=n)
if __name__=='__main__':
    emit('replay',dict(initial=replay(seed,800),self_and_dual=replay(sseed,600)))
def stat():
    return dict(n=0,total=0,fg=0,empty=0,max=0.0,fg_sum=0.,bg_sum=0.,by_threshold={str(t):[0,0,0,0.] for t in (.005,.01,.02,.05,.10,.2,.3,.4,.5)})
def update(r,p,y):
    n=int(y.sum())
    r['n']+=1;r['total']+=int(y.size);r['fg']+=n;r['empty']+=int(p.max()<.5);r['max']=max(r['max'],float(p.max()))
    fg=p[y];s=fg.sum(dtype=np.float64)
    r['fg_sum']+=float(s);r['bg_sum']+=float(p.sum(dtype=np.float64)-s)
    for k,a in r['by_threshold'].items():
        t=float(k)
        if r['max']>=t and p.max()>=t:pos=int(np.count_nonzero(p>=t));tp=int(np.count_nonzero(fg>=t))
        else:pos=tp=0
        a[0]+=pos;a[1]+=tp;a[2]+=int(pos>0);a[3]+=2*tp/(n+pos) if n+pos else 1
def finish(r):
    r['p_fg']=r.pop('fg_sum')/r['fg'];r['p_bg']=r.pop('bg_sum')/(r['total']-r['fg'])
    for k,a in r['by_threshold'].items():
        r['by_threshold'][k]=dict(predicted_frames=a[2],mean_dice=a[3]/r['n'],precision=a[1]/a[0] if a[0] else None,recall=a[1]/r['fg'])
    return r

if __name__=='__main__':
    for k in dev:
        src=work/f'oof_{k}.npy'
        meta=json.loads(src.with_suffix('.json').read_text())
        assert meta['train']==[5-k] and meta['target']==k and meta['digest']==sha(src)
        arr=np.load(src,mmap_mode='r')
        r=stat()
        for i,p in enumerate(arr):update(r,p,D[k][i,1]>0)
        emit('inner_oof_'+str(k),finish(r))
    
