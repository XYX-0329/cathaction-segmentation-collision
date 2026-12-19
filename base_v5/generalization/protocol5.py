"""Local CATHACTION human training data only. Predeclare and verify held-out sequences."""
import csv,sys,json,os,time,fcntl
from datetime import datetime
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
P=H.parents[1]
sys.path.insert(0,str(P))
from base_v3.transfer import FILES,sha
R=H/'runs'
R.mkdir(exist_ok=True)
CACHE=P/'data/cache'
W=P/'base_v3/weights'/FILES['segformer'][0]
SEED=20261218
STEPS=3200
CHECKS=(800,1600,2400,3200)
ARMS=('v52_g3','v52_g2','v53_g3','v53_g2')
GROUPS=(2,3)
def read(p):
    return json.loads(p.read_text())
def write(p,s):
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(s)
    tmp.replace(p)
def save(p,obj):
    write(p,json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def table(p,data):
    tmp=p.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader();w.writerows(data)
    tmp.replace(p)
def stamp():
    return datetime.now().isoformat(timespec='seconds')
def record(name,**kw):
    with (R/name).open('a') as f:print(json.dumps(dict(time=stamp(),pid=os.getpid(),**kw),ensure_ascii=False,allow_nan=False),file=f)
def log(event,**kw):
    record('events.jsonl',event=event,**kw)
    print(stamp(),event,kw,flush=True)
    write(H/'STATUS.md',f'# V5.2 与 V5.3 · {event}\n\n{stamp()} · PID {os.getpid()}\n\n'+
        '\n'.join(f'- {k}　{v}' for k,v in kw.items())+
        '\n\n[已完成评估](RESULTS.md) · [方案](README.md) · [事件](runs/events.jsonl)\n')
def pause():
    if any((d/'PAUSE').exists() for d in (P,P/'runs',P/'task2',P/'base_v3/runs',P/'base_v4/runs',H.parent,H.parent/'runs',R,H)):
        log('已暂停，保留最近断点')
        raise SystemExit
def inputs():
    meta=read(CACHE/'manifest.json')
    idx=P/'checks/pairs.csv'
    assert meta['archive']==read(P/'protocol.json')['archive_sha256'] and sha(idx)==meta['index']
    assert sha(W)==FILES['segformer'][1]
    raw=rows(idx)
    by={g:[a for a in raw if int(a['group'])==g] for g in GROUPS}
    for k in ['series','pixel_sha256','key']:
        assert {a[k] for a in by[2]}.isdisjoint(a[k] for a in by[3])
    hold={}
    for g,n in ((2,1327),(3,862)):
        f=f'g{g}.npy'
        assert len(by[g])==n and sha(CACHE/f)==meta['files'][f]
        series=sorted({int(a['series']) for a in by[g]})
        hold[g]=sorted(map(int,np.random.default_rng(20261219+g).choice(series,round(len(series)*.2),replace=False)))
        assert hold[g]=={2:[44,51,57,60],3:[63,70,73,78]}[g]
    return by,hold,meta
def split(by,hold,arm):
    assert arm in ARMS
    g=int(arm[-1]);paired=arm.startswith('v53')
    def choose(k,train):
        return [i for i,a in enumerate(by[k]) if not paired or (int(a['series']) in hold[k])!=train]
    tr=choose(g,True)
    tests={str(k):choose(k,False) for k in (GROUPS if paired else (5-g,))}
    for col in ['series','key','pixel_sha256']:
        trainkeys={by[g][i][col] for i in tr}
        assert all(trainkeys.isdisjoint(by[int(k)][i][col] for i in ix) for k,ix in tests.items())
    if paired:assert sorted(tr+tests[str(g)])==list(range(len(by[g])))
    return dict(arm=arm,source=g,training=tr,eval_sets=tests,steps=STEPS,checkpoints=list(CHECKS),batch=2,
                device='mps',size=512,seed=SEED+g,threshold=.5,weights=FILES['segformer'][1],held=1,
                variant='tuned',architecture='SegFormer-B0+detail',augment='flip_rot90_brightness_contrast')
def access(arm,g,stage,step,ix):
    assert g in GROUPS and stage in ('train','predict','score')
    record('reads.jsonl',arm=arm,group=g,stage=stage,step=step,indices=ix,labels=stage!='predict',external_test=False)
    a=np.load(CACHE/f'g{g}.npy',mmap_mode='r',allow_pickle=False)
    assert a.shape==({2:1327,3:862}[g],2,512,512) and a.dtype==np.uint8
    if stage=='train':return a[ix]
    return a[ix,0 if stage=='predict' else 1]
def order(n,g,s):
    # Carry the final odd frame into the following epoch.
    epoch,j=divmod(2*(s-1),n)
    def perm(e):return np.random.default_rng([SEED,g,e]).permutation(n)
    ids=perm(epoch)[j:j+2]
    if len(ids)==1:ids=np.r_[ids,perm(epoch+1)[0]]
    return ids
def sample(a,g,s):
    dest=np.empty((2,2,512,512),np.float32)
    rng=np.random.default_rng([SEED,g,s,1])
    for frame,b in zip(a[order(len(a),g,s)],dest,strict=True):
        if rng.integers(2):frame=frame[:,:,::-1]
        b[:]=np.rot90(frame,int(rng.integers(4)),axes=(1,2))/np.float32(255)
        b[0]=np.clip((b[0]-.5)*rng.uniform(.85,1.15)+rng.uniform(.44,.56),0,1)
    return dest
if __name__=='__main__':
    by,hold,meta=inputs()
    for arm in ARMS:
        cfg=split(by,hold,arm)
        n=len(cfg['training']);g=cfg['source']
        ix=np.concatenate([order(n,g,s) for s in range(1,3201)])
        assert np.ptp(np.bincount(ix,minlength=n))<=1
        print(arm,n,{k:len(v) for k,v in cfg['eval_sets'].items()},np.bincount(ix).min(),np.bincount(ix).max())
