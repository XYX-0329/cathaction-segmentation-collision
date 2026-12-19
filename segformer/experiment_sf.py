"""SegFormer arm. Only the model A factory and holdout export differ from the paired V2 protocol."""
from pathlib import Path
from hashlib import sha256
import json, sys, os, traceback, platform, fcntl, csv
import numpy as np
V=Path(__file__).resolve().parent
P=V.parent
sys.path[:0]=[str(P),str(P/'v2')]
from v2 import experiment as e
from scoring import score_fold,summarize,METHODS
from prepare import sha
R=V/'runs'
R.mkdir(exist_ok=True)
def log(event,**kwargs):
    from datetime import datetime
    record=dict(time=datetime.now().isoformat(timespec='seconds'),pid=os.getpid(),event=event,**kwargs)
    print(*record.values(),flush=True)
    with (e.RUN/'events.jsonl').open('a') as stream:print(json.dumps(record,ensure_ascii=False),file=stream)
    info='\n'.join(f'- {k}  {v}' for k,v in kwargs.items())
    e.write(e.ROOT/'STATUS.md',f"# SegFormer · {event}\n\n{record['time']}\n\n{info}\n\n[队列](QUEUE.md) · [方案](README.md) · [记录](runs/events.jsonl)\n")

def configure(test=False):
    e.log=log
    import torch,hybrid,network
    assert torch.backends.mps.is_available()
    e.ROOT=V;e.RUN=R;e.PAUSE=R/'PAUSE';e.TEST=test
    e.torch=torch;e.make=network.make;e.features=hybrid.features
    e.objective=hybrid.objective;e.refine=hybrid.refine;e.device='mps'
    e.C.update(backbone='SegFormer-B0, binary, random init',dropout=0,drop_path=0)
    assert (e.C['threshold'],e.C['rounds'],e.C['initial_steps'],e.C['refine_steps'])==(.5,3,800,600)
    assert e.C['outer_groups']==[1,2,3]

def infer(a,s,d):
    torch=e.torch
    imgs=e.read_group(e.held,'validation',False)
    dest=e.work/'pred';dest.mkdir(exist_ok=True)
    b=e.C['inference_batch']
    with torch.inference_mode():
        for j in range(0,len(imgs),b):
            e.pause()
            path=dest/f'{j:05d}.npy'
            peaks=dest/f'{j:05d}.json'
            if path.exists() and peaks.exists():continue
            if j%100==0:e.log('SegFormer 留出组推理',fold=e.held,frames=j,total=len(imgs))
            x=e.tensor(imgs[j:j+b])
            p0=a['A'](x).sigmoid()
            f=torch.ones_like(p0)
            all_p={'base':p0}
            for kind in ('self','dual','add','shift'):
                p=p0
                for r in range(1,4):
                    p=e.refine(s if kind=='self' else d,kind,x,f,p0,p)[0]
                    all_p[kind+str(r)]=p
            arr=torch.cat([all_p[k] for k in METHODS],1).cpu().numpy()
            assert np.isfinite(arr).all() and arr.min()>=0 and arr.max()<=1
            with path.with_suffix('.tmp').open('wb') as out:
                np.save(out,np.packbits(arr>=e.C['threshold'],axis=-1))
            path.with_suffix('.tmp').replace(path)
            e.save(peaks,arr.max(axis=(2,3)).tolist())

def fold(k):
    e.held=k;e.work=e.RUN/f'fold_{k}';e.work.mkdir(exist_ok=True)
    dev=[i for i in (1,2,3) if i!=k]
    meta=dict(sign=e.signature,held=k,dev=dev,config=e.C,device=e.device,
              inner=[dict(train=[i for i in dev if i!=g],predict=g) for g in dev])
    manifest=e.work/'manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())==meta
    else:e.save(manifest,meta)
    if (e.work/'done.json').is_file():return
    seed=e.C['seed']+100*k
    for i in dev:e.inner(i,[g for g in dev if g!=i],seed+i)
    a=e.train('initial','init',dev,seed+10)
    s=e.train('self','self',dev,seed+20)
    d=e.train('dual','dual',dev,seed+20)
    infer(a,s,d)
    e.pause()
    e.log('复算 SegFormer 配对指标',fold=k)
    result=score_fold(e.work,e.read_group(k,'score')[:,1],[e.rows[i] for i in e.groups[k]],e.pause)
    result['dual_minus_base']=result['dual2']-result['base']
    result['dual_minus_shift']=result['dual2']-result['shift2']
    e.save(e.work/'done.json',result)
    e.log('SegFormer 已验收',fold=k,delta=result['delta'])

def main():
    assert (P/'v2/runs/done.json').is_file()
    configure();e.pause()
    e.log('核对分组与 V2 配对条件')
    e.rows=e.records();e.groups=e.plan(e.rows)
    m=json.loads((e.CACHE/'manifest.json').read_text())
    ref=json.loads((P/'v2/runs/signature.json').read_text())
    assert m==ref['data'] and m['index']==sha(P/'checks/pairs.csv') and m['archive']==e.C['archive_sha256']
    assert set(m['files'])=={f'g{k}.npy' for k in e.groups}
    for p,h in m['files'].items():assert sha(e.CACHE/p)==h
    for p,h in ref['files'].items():assert sha(P/p)==h
    for k in e.groups:
        other=json.loads((P/f'v2/runs/fold_{k}/manifest.json').read_text())
        assert other['held']==k and other['dev']==[g for g in e.groups if g!=k]
        assert all(e.C[key]==val for key,val in other['config'].items() if key!='backbone')
    meta=dict(ref=ref,files={p:sha(V/p) for p in ('network.py','experiment_sf.py')},config=e.C,
              torch=str(e.torch.__version__),python=platform.python_version(),numpy=np.__version__)
    assert all(meta[k]==ref[k] for k in ('torch','numpy','python'))
    e.signature=sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()
    p=R/'signature.json'
    if p.exists():assert json.loads(p.read_text())==meta,'SegFormer incompatible checkpoint'
    else:e.save(p,meta)
    for k in [1,2,3]:
        e.pause()
        if not (R/f'fold_{k}/done.json').is_file():
            fold(k)
            if k!=3:sys.exit(76)
    result=summarize(R)
    for key in ['dual_minus_base','dual_minus_shift']:result[key]=sum(x[key] for x in result['groups'])/3
    e.save(R/'done.json',result)
    e.log('SegFormer 三折完成',n=result['n'],delta=result['delta'])

if __name__=='__main__':
    with (R/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:main()
        except Exception:
            with (R/'errors.log').open('a') as f:traceback.print_exc(file=f)
            raise

