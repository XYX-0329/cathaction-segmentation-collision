"""Three leave-one-prefix-out folds. Run from VS Code, one process at a time."""
import fcntl, json, time, os, sys, traceback, platform
from datetime import datetime
from pathlib import Path
from collections import Counter
from hashlib import sha256
import numpy as np
ROOT=Path(__file__).resolve().parent
P=ROOT.parent
sys.path.insert(0,str(P))
from protocol import C
C=dict(C,patch_sampling='3 foreground-directed (random fallback), 5 uniform',image='grayscale, intensity + local contrast 5,13',review_weights=[1,6,6],backbone='U-Net+Transformer, CNN control',loss='pos3 BCE + batch Dice',lr_schedule='constant')
from prepare import CACHE, plan, sha, records

TEST=False
RUN=ROOT/'runs'
PAUSE=RUN/'PAUSE'
RUN.mkdir(exist_ok=True)
def write(p,s):
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(s);tmp.replace(p)
def save(p,obj):
    write(p,json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def log(event,**kw):
    d=dict(time=datetime.now().isoformat(timespec='seconds'),pid=os.getpid(),event=event,**kw)
    print(*d.values(),flush=True)
    with (RUN/'events.jsonl').open('a') as f:print(json.dumps(d,ensure_ascii=False),file=f)
    info='\n'.join(f'- {k}　{v}' for k,v in kw.items())
    write(ROOT/'STATUS.md',f"# CATHACTION V2 · {event}\n\n{d['time']}  ·  PID {os.getpid()}\n\n{info}\n\n完成 {sum((RUN/f'fold_{k}/done.json').is_file() for k in [1,2,3])} / 3 折。第 2 轮为主比较。\n\n[方案](README.md) · [数据核验](../checks/dataset.json) · [日志](runs/events.jsonl)\n")
def pause():
    if PAUSE.exists() or (ROOT/'PAUSE').exists() or (P/'runs/PAUSE').exists() or (P/'task2/PAUSE').exists():
        log('已暂停');sys.exit(0)
    if not TEST and not (P/'task2/runs/done.json').exists():
        path=P/'task2/data/collision_detection.zip.part'
        if (P/'task2/data/collision_detection.zip').exists() or (path.exists() and path.stat().st_size>=4_200_000_000):
            log('优先运行 Task 2，保留已完成断点');sys.exit(75)
def read_group(k,stage,labels=True):
    assert k in groups
    if k==held and stage not in ['validation','score']:raise RuntimeError('held-out group in training')
    if k==held and labels and stage!='score':raise RuntimeError('early label read')
    with (work/'reads.jsonl').open('a') as f:print(json.dumps(dict(stage=stage,group=k,labels=labels,held=held)),file=f)
    a=np.load(CACHE/f'g{k}.npy',mmap_mode='r',allow_pickle=False)
    assert a.shape==(len(groups[k]),2,512,512) and a.dtype==np.uint8
    return a if labels else a[:,0]
def batch(data,probs,seed):
    rng=np.random.default_rng(seed)
    keys=list(data)
    limits=np.cumsum([len(data[k]) for k in keys])
    size=C['patch']
    v=np.ones((C['batch'],6 if probs else 5,size,size),np.float32)
    for offset,dest in enumerate(v):
        i=int(rng.integers(limits[-1]));j=int(limits.searchsorted(i,side='right'))
        k=keys[j];i-=int(limits[j-1]) if j else 0
        a,b=rng.integers(513-size,size=2)
        if offset<3:
            coords=np.flatnonzero(data[k][i,1])
            if coords.size:
                row,col=divmod(int(rng.choice(coords)),512)
                a,b=np.clip(np.array([row,col])-rng.integers(16,size-16,2),0,512-size)
        sl=np.s_[a:a+size,b:b+size]
        dest[:3]=data[k][i,0][sl]/np.float32(255)
        dest[4]=data[k][i,1][sl]/np.float32(255)
        if probs:dest[5]=probs[k][i][sl]
        arr=dest
        if rng.integers(2):arr=arr[:,::-1,:]
        if rng.integers(2):arr=arr[:,:,::-1]
        dest[:]=np.rot90(arr,int(rng.integers(4)),axes=(1,2)).copy()
    return v
def train(name,kind,ks,seed):
    pause()
    assert held not in ks
    path=work/(name+'.pt')
    n=C['initial_steps' if kind in ('init','cnn') else 'refine_steps']
    meta=dict(signature=signature,train=ks,held=held,name=name,kind=kind,seed=seed,n=n)
    net=make(kind,seed,device)
    opt=torch.optim.AdamW(net.parameters(),lr=C['learning_rate'],weight_decay=C['weight_decay'],foreach=False)
    start=0
    if path.exists():
        ck=torch.load(path,map_location='cpu',weights_only=True)
        assert ck['meta']==meta
        net.load_state_dict(ck['net']);start=ck['step']
        if start==n:return net.eval()
        opt.load_state_dict(ck['opt'])
    data={k:read_group(k,name) for k in ks}
    probs={}
    if kind!='init':
        for k in ks:
            assert oof_valid(k,[x for x in ks if x!=k])
            probs[k]=np.load(work/f'oof_{k}.npy',mmap_mode='r',allow_pickle=False)
            assert probs[k].shape==(len(data[k]),512,512)
    log('开始训练',fold=held,model=name,groups=ks,device=device,step=start,total=n)
    t=time.monotonic();losses=[]
    for s in range(start+1,n+1):
        pause()
        v=torch.from_numpy(batch(data,probs,seed*10000+s)).to(device)
        opt.zero_grad(set_to_none=True)
        check=s%100==0 or s in (1,n)
        result=objective(net,kind,v,diagnose=check)
        if check:loss,summary=result
        else:loss=result
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
        opt.step();losses.append(loss.detach())
        if check:
            avg=torch.stack(losses).mean().item()
            assert np.isfinite(avg) and all(torch.isfinite(p).all().item() for p in net.parameters())
            tmp=path.with_suffix('.pt.tmp')
            torch.save(dict(meta=meta,net=net.state_dict(),opt=opt.state_dict(),step=s),tmp)
            tmp.replace(path)
            truth,positive,tp,peak,empty=summary.cpu().tolist()
            log('训练中',batch_fg=int(truth),batch_pred=int(positive),batch_tp=int(tp),batch_peak=round(peak,6),batch_empty=int(empty),fold=held,model=name,device=device,step=s,total=n,loss=round(avg,6),seconds_per_step=round((time.monotonic()-t)/len(losses),4))
            losses=[];t=time.monotonic();pause()
    return net.eval()
def tensor(x):
    return features(torch.from_numpy(x.copy()).to(device,dtype=torch.float32)[:,None]/255.)
def oof_valid(k,tr):
    p=work/f'oof_{k}.npy';meta=p.with_suffix('.json')
    if not (meta.exists() and p.exists()):return False
    r=json.loads(meta.read_text())
    assert (r['signature'],r['train'],r['target'],r['source'])==(signature,tr,k,sha(work/f'inner_for_{k}.pt'))
    return r['digest']==sha(p)
def inner(k,tr,seed):
    assert set([k,held]+tr)=={1,2,3} and len(tr)==1
    model=train(f'inner_for_{k}','init',tr,seed)
    if oof_valid(k,tr):return
    imgs=read_group(k,'oof',False)
    p=work/f'oof_{k}.npy';tmp=p.with_suffix('.tmp')
    arr=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float32,shape=imgs.shape)
    b=C['inference_batch']
    with torch.inference_mode():
        for j in range(0,len(imgs),b):
            pause()
            if j%400==0:log('生成折外预测',fold=held,group=k,frames=j,total=len(imgs))
            a=model['A'](tensor(imgs[j:j+b])).sigmoid()[:,0].cpu().numpy()
            assert np.isfinite(a).all() and 0<=a.min()<=a.max()<=1
            arr[j:j+b]=a
    arr.flush();del arr
    tmp.replace(p)
    save(p.with_suffix('.json'),dict(signature=signature,train=tr,target=k,source=sha(work/f'inner_for_{k}.pt'),digest=sha(p)))
def infer(init,solo,dual,cnn):
    from scoring import METHODS
    images=read_group(held,'validation',False)
    b=C['inference_batch']
    dest=work/'pred';dest.mkdir(exist_ok=True)
    control=work/'control';control.mkdir(exist_ok=True)
    with torch.inference_mode():
        for j in range(0,len(images),b):
            pause()
            path=dest/f'{j:05d}.npy'
            auxfile=control/path.name
            if path.exists() and auxfile.exists():continue
            if j%100==0:log('留出组推理',fold=held,frames=j,total=len(images))
            x=tensor(images[j:j+b]);p0=init['A'](x).sigmoid();f=torch.ones_like(p0)
            pc=cnn['A'](x).sigmoid()
            assert torch.isfinite(pc).all()
            all_p={'base':p0}
            for kind in ['self','dual','add','shift']:
                p=p0
                for r in range(1,4):
                    p,_,_=refine(solo if kind=='self' else dual,kind,x,f,p0,p)
                    all_p[f'{kind}{r}']=p
            arr=torch.cat([all_p[k] for k in METHODS],1).cpu().numpy()
            assert np.isfinite(arr).all() and arr.min()>=0 and arr.max()<=1
            with auxfile.with_suffix('.tmp').open('wb') as out:
                np.savez(out,mask=np.packbits(pc[:,0].cpu().numpy()>=.5,axis=-1),
                         peak=np.stack([v[:,0].flatten(1).amax(1).cpu().numpy() for v in (pc,p0,all_p['self2'],all_p['dual2'])],axis=1))
            auxfile.with_suffix('.tmp').replace(auxfile)
            with path.with_suffix('.tmp').open('wb') as out:np.save(out,np.packbits(arr>=C['threshold'],axis=-1))
            path.with_suffix('.tmp').replace(path)
def score_control(labels,result):
    import csv
    control=[]
    for j in range(0,len(labels),C['inference_batch']):
        pause()
        with np.load(work/'control'/f'{j:05d}.npy') as z:
            mask=np.unpackbits(z['mask'],axis=-1).astype(bool)
            peaks=z['peak']
        assert mask.shape==labels[j:j+len(mask)].shape and peaks.shape==(len(mask),4)
        for i,(pred,peak) in enumerate(zip(mask,peaks),j):
            truth=labels[i]>0
            tp=int((pred&truth).sum());pos=int(pred.sum());fg=int(truth.sum())
            assert (pos>0)==(peak[0]>=.5)
            control.append(dict(index=i,cnn=2*tp/(fg+pos) if fg+pos else 1.,tp=tp,fp=pos-tp,fn=fg-tp,
                                **dict(zip(['cnn_max','base_max','self2_max','dual2_max'],map(float,peak)))))
    assert len(control)==len(labels)
    with (work/'control.tmp').open('w') as out:
        w=csv.DictWriter(out,fieldnames=list(control[0]));w.writeheader();w.writerows(control)
    (work/'control.tmp').replace(work/'control.csv')
    result['cnn']=float(np.mean([r['cnn'] for r in control]))
    result['hybrid_minus_cnn']=result['base']-result['cnn']
def fold(k):
    global held,work
    from scoring import score_fold
    held=k;work=RUN/f'fold_{k}';work.mkdir(exist_ok=True)
    dev=[g for g in groups if g!=k]
    m=dict(sign=signature,held=k,dev=dev,inner=[dict(train=[g for g in dev if g!=i],predict=i) for i in dev],config=C,device=device)
    manifest=work/'manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())==m
    else:save(manifest,m)
    if (work/'done.json').exists():return
    seed=C['seed']+k*100
    for i in dev:inner(i,[g for g in dev if g!=i],seed+i)
    a=train('initial','init',dev,seed+10)
    s=train('self','self',dev,seed+20)
    d=train('dual','dual',dev,seed+20)
    c=train('cnn','cnn',dev,seed+10)
    pause();infer(a,s,d,c)
    log('复算配对指标',fold=k)
    labels=read_group(k,'score')[:,1]
    result=score_fold(work,labels,[rows[i] for i in groups[k]],pause)
    score_control(labels,result)
    save(work/'done.json',result);log('已验收',fold=k,delta=result['delta'])
def main():
    global torch,make,objective,refine,features,device,signature,rows,groups
    pause()
    import torch
    from hybrid import make,objective,refine,features
    from scoring import summarize
    device='mps' if torch.backends.mps.is_available() else 'cpu'
    if device!='mps':raise RuntimeError('MPS unavailable, check VS Code interpreter')
    log('核验数据与分组',device=device)
    rows=records();groups=plan(rows)
    m=json.loads((CACHE/'manifest.json').read_text())
    assert m['index']==sha(P/'checks/pairs.csv') and m['archive']==C['archive_sha256']
    assert set(m['files'])=={f'g{i}.npy' for i in groups}
    for p,h in m['files'].items():assert sha(CACHE/p)==h
    src={f:sha(P/f) for f in ['model.py','protocol.py','protocol.json','run.py','scoring.py','data_io.py','prepare.py']}
    src.update({'v2/'+f:sha(ROOT/f) for f in ['hybrid.py','experiment.py']})
    meta=dict(torch=str(torch.__version__),python=platform.python_version(),numpy=np.__version__,files=src,data=m)
    signature=sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()
    p=RUN/'signature.json'
    if p.exists():assert json.loads(p.read_text())==meta,'训练代码或数据已改变，不能复用断点'
    else:save(p,meta)
    for k in C['outer_groups']:
        pause()
        if not (RUN/f'fold_{k}/done.json').exists():
            fold(k)
            if k!=3:sys.exit(76)
    result=summarize(RUN)
    result['cnn']=sum(r['cnn'] for r in result['groups'])/3
    result['hybrid_minus_cnn']=result['base']-result['cnn']
    save(RUN/'done.json',result)
    log('三折内部验证完成',frames=result['n'],delta=result['delta'])
if __name__=='__main__':
    if not (P/'runs/done.json').exists():sys.exit('请通过 V2 排队任务启动')
    with (RUN/'lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:sys.exit('已有任务，本次退出')
        try:main()
        except Exception:
            with (RUN/'errors.log').open('a') as f:traceback.print_exc(file=f)
            log('运行异常，已停止');raise

