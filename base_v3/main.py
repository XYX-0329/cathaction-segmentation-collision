"""Task 1 only. Two internal cross-prediction directions, no held-out/test reads."""
from pathlib import Path
from datetime import datetime
import os, sys, csv, json, fcntl, time, math, traceback, hashlib, gc
from transfer import checkpoint, sha, FILES, HERE
P=HERE.parent
sys.path.insert(0,str(P))
R=HERE/'runs'
R.mkdir(exist_ok=True)
cache=P/'data/cache'
seed=20261218
steps=800
batch_size=4
directions=(2,3)
names=('segvit','segformer','unet')
def check(cond,msg):
    if not cond:
        raise ValueError(str(msg))
def write(path,txt):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(txt)
    tmp.replace(path)
def save(path,d):
    write(path,json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def log(event,**kw):
    stamp=datetime.now().isoformat(timespec='seconds')
    d=dict(time=stamp,pid=os.getpid(),event=event,**kw)
    print(stamp,event,kw,flush=True)
    with (R/'events.jsonl').open('a') as f:
        print(json.dumps(d,ensure_ascii=False),file=f)
    write(HERE/'STATUS.md',f'# 基础模型 V3 · {event}\n\n{stamp} · PID {os.getpid()}\n\n'+
          '\n'.join(f'- {k}　{v}' for k,v in kw.items())+
          '\n\n[内部结果](RESULTS.md) · [设计](README.md) · [日志](runs/events.jsonl)\n')
def pause():
    if any(p.exists() for p in [R/'PAUSE',HERE/'PAUSE',P/'PAUSE',P/'runs/PAUSE',P/'task2/PAUSE']):
        log('已暂停，保留断点')
        raise SystemExit
def verify():
    global manifest,rows
    manifest=json.loads((cache/'manifest.json').read_text())
    idx=P/'checks/pairs.csv'
    check(manifest['archive']==json.loads((P/'protocol.json').read_text())['archive_sha256'] and
          sha(idx)==manifest['index'],'数据索引发生变化')
    with idx.open() as f:
        source=list(csv.DictReader(f))
    rows={k:[r for r in source if int(r['group'])==k] for k in directions}
    for col in ['series','pixel_sha256','key']:
        check({r[col] for r in rows[2]}.isdisjoint(r[col] for r in rows[3]),col)
    for k,n in [(2,1327),(3,862)]:
        pause()
        fn=f'g{k}.npy'
        check(len(rows[k])==n and sha(cache/fn)==manifest['files'][fn],fn)
def read(k,train,stage):
    check(k in directions and train in directions and ((k==train)==(stage=='train')),stage)
    with (R/'reads.jsonl').open('a') as f:
        print(json.dumps(dict(time=time.time(),train=train,group=k,stage=stage,held=1,
                              labels=stage!='predict',run=work.name)),file=f)
    a=np.load(cache/f'g{k}.npy',mmap_mode='r',allow_pickle=False)
    check(a.shape==(len(rows[k]),2,512,512) and a.dtype==np.uint8,'cache')
    return a if stage=='train' else a[:,int(stage=='score')]
def sample(a,size,rng):
    batch=np.empty((batch_size,2,size,size),np.float32)
    for j,dest in enumerate(batch):
        frame=a[rng.integers(len(a))]
        u,v=rng.integers(513-size,size=2)
        if j<2:
            fg=np.flatnonzero(frame[1])
            if fg.size:
                u,v=np.clip(np.array(divmod(int(rng.choice(fg)),512))-rng.integers(16,size-16,2),0,512-size)
        crop=frame[:,u:u+size,v:v+size]
        if rng.integers(2):
            crop=crop[:,:,::-1]
        dest[:]=np.rot90(crop,int(rng.integers(4)),axes=(1,2))/np.float32(255.)
        dest[0]=np.clip((dest[0]-.5)*rng.uniform(.85,1.15)+rng.uniform(.44,.56),0,1)
    return torch.from_numpy(batch).to('mps')
def train(net,train_group,variant,config):
    opt=torch.optim.AdamW(models.groups(net,variant),weight_decay=1e-4,foreach=False)
    path=work/'latest.pt'
    start=0
    if path.exists():
        ck=torch.load(path,map_location='cpu',weights_only=True)
        check(ck['config']==config,'断点不兼容')
        net.load_state_dict(ck['model'],strict=True)
        start=ck['step']
        if start==steps:
            return net.eval()
        opt.load_state_dict(ck['opt'])
        del ck
    a=read(train_group,train_group,'train')
    net.train()
    log('开始微调' if net.name!='unet' else '开始训练',run=work.name,step=start,total=steps,device='mps')
    t=time.monotonic()
    losses=[]
    for s in range(start+1,steps+1):
        pause()
        v=sample(a,config['patch'],np.random.default_rng(seed*10000+train_group*1000+s))
        factor=min(1.,s/40)*(.1+.9*(1+math.cos(math.pi*max(0,s-40)/(steps-40)))/2)
        for g in opt.param_groups:
            g['lr']=g['start_lr']*factor
        opt.zero_grad(set_to_none=True)
        z=net(v[:,:1])
        loss=models.criterion(z,v[:,1:2],variant)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
        opt.step()
        losses.append(loss.detach())
        if s in (1,10) or s%50==0:
            avg=torch.stack(losses).mean().item()
            check(math.isfinite(avg),'损失异常')
            dt=(time.monotonic()-t)/len(losses)
            if s%100==0 or s==1:
                tmp=path.with_suffix('.tmp')
                torch.save(dict(step=s,model=net.state_dict(),opt=opt.state_dict(),config=config),tmp)
                tmp.replace(path)
            log('训练中',run=work.name,step=s,total=steps,mean_loss=round(avg,5),
                seconds_per_step=round(dt,4),pos=int((z.detach()>=0).sum().item()),fg=int(v[:,1].sum().item()))
            losses.clear()
            t=time.monotonic()
    return net.eval()
def predict(net,k):
    imgs=read(k,5-k,'predict')
    dest=work/'masks'
    dest.mkdir(exist_ok=True)
    b=2 if net.name=='segvit' else 4
    with torch.inference_mode():
        for i in range(0,len(imgs),b):
            pause()
            out=dest/f'{i:05d}.npy'
            if out.exists():
                continue
            if i%100==0:
                log('整帧预测',run=work.name,frames=i,total=len(imgs))
            x=torch.from_numpy(imgs[i:i+b].copy()).to('mps',dtype=torch.float32)[:,None]/255
            z=net(x)[:,0].cpu().numpy()
            check(z.shape==imgs[i:i+b].shape and np.isfinite(z).all(),'预测异常')
            tmp=out.with_suffix('.tmp')
            with tmp.open('wb') as f:
                np.save(f,np.packbits(z>=0,axis=-1))
            tmp.replace(out)
    return b
def score(k,b):
    labels=read(k,5-k,'score')
    metrics=[]
    for i in range(0,len(labels),b):
        pause()
        mask=np.load(work/'masks'/f'{i:05d}.npy',allow_pickle=False)
        check(mask.dtype==np.uint8 and mask.shape==(min(b,len(labels)-i),512,64),'mask')
        for j,p in enumerate(np.unpackbits(mask,axis=-1).astype(bool),i):
            y=labels[j]>0
            tp,fg,pos=map(int,map(np.count_nonzero,(p&y,y,p)))
            check(fg==int(rows[k][j]['foreground']),'帧未对齐')
            metrics.append(dict(key=rows[k][j]['key'],series=rows[k][j]['series'],tp=tp,fp=pos-tp,fn=fg-tp,
                                fg=fg,pos=pos,dice=2*tp/(fg+pos) if fg+pos else 1.))
    check(len(metrics)==len(rows[k]),'帧数异常')
    with (work/'per_frame.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    tp,fg,pos=[sum(m[x] for m in metrics) for x in ('tp','fg','pos')]
    return dict(n=len(metrics),dice=float(np.mean([m['dice'] for m in metrics])),
                positive_dice=float(np.mean([m['dice'] for m in metrics if m['fg']])),
                precision=tp/pos if pos else None,recall=tp/fg,empty=sum(m['pos']==0 for m in metrics),
                tp=tp,fp=pos-tp,fn=fg-tp)
def experiment(name,k,variant,path):
    global work
    pause()
    work=R/f'{variant}_{name}_{5-k}_to_{k}'
    work.mkdir(exist_ok=True)
    files=[HERE/'models.py', HERE/'main.py',P/'model.py',P/'v2/hybrid.py',P/'segformer/network.py']
    if name=='segvit':
        files.append(HERE/'segvit.py')
    config=dict(model=name,train=5-k,validation=k,held=1,seed=seed,steps=steps,threshold=.5,
                patch=192 if variant=='base' else 256,batch=batch_size,variant=variant,
                weight=FILES[name][1] if path else None,archive=manifest['archive'],
                code={str(p.relative_to(P)):sha(p) for p in files},torch=str(torch.__version__))
    cfg=work/'config.json'
    if cfg.exists():
        # The original checkpoint differs only in the JSON conversion of pixel counts.
        previous=json.loads(cfg.read_text())
        from transfer import SCORE_FIX_SHA
        if config['code']['base_v3/main.py']==SCORE_FIX_SHA and previous['code']['base_v3/main.py']=='9d6bcea0c05697c8c7e7eade408f0a8ccfc762a63c8ae4270c248aec23ef095b':
            config['code']['base_v3/main.py']='9d6bcea0c05697c8c7e7eade408f0a8ccfc762a63c8ae4270c248aec23ef095b'
        check(json.loads(cfg.read_text())==config, f'{work.name} 配置发生变化，原断点保留')
    else:
        save(cfg,config)
    done=work/'done.json'
    if done.exists():
        result=json.loads(done.read_text())
        check(result['csv_sha']==sha(work/'per_frame.csv') and result['n']==len(rows[k]),'结果校验失败')
        return result
    torch.manual_seed(seed+5-k)
    net=models.Binary(name,path).to('mps')
    log('模型装载完成',run=work.name,parameters=sum(p.numel() for p in net.parameters()),
        trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),weight_sha=config['weight'])
    net=train(net,5-k,variant,config)
    b=predict(net,k)
    result=score(k,b)
    result['csv_sha']=sha(work/'per_frame.csv')
    save(done,result)
    log('完成内部验证',run=work.name,**result)
    return result

def report(verdict='等待其余模型完成，双模型仍暂停。'):
    lines=['# Task 1 基础模型内部验证','',
           '仅使用第 2、3 前缀组，数字为训练组 → 验证组。每帧阈值 0.50，空空计 1。精确率和召回率汇总组内像素。','',
           '| 模型 | 方案 | 方向 | 帧数 | Dice | 非空标注 Dice | 精确率 | 召回率 | 空预测帧 |',
           '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for key,rs in results.items():
        for k,r in rs.items():
            prec=f"{r['precision']:.2%}" if r['precision'] is not None else '无预测'
            lines.append(f"| {key[0]} | {key[1]} | {5-k} → {k} | {r['n']} | {r['dice']:.4f} | {r['positive_dice']:.4f} | {prec} | {r['recall']:.2%} | {r['empty']} |")
    lines.append('')
    for key,rs in results.items():
        if len(rs)==2:
            lines.append(f'- {key[0]} {key[1]} 两组等权 Dice 为 {mean(rs):.4f}，较低组为 {min(r["dice"] for r in rs.values()):.4f}。')
    lines+=['',verdict,'','开发组参与模型选择，成绩仅用于开发。第 1 组未用于本轮调参，前缀组不能视为已确认的患者。']
    write(HERE/'RESULTS.md','\n'.join(lines)+'\n')
def mean(rs):
    return sum(r['dice'] for r in rs.values())/len(rs)
def run_arm(name,variant):
    path=checkpoint(name,log,pause)
    arm=results[(name,variant)]={}
    for k in directions:
        arm[k]=experiment(name,k,variant,path)
        gc.collect()
        torch.mps.empty_cache()
        report()
def main():
    global torch,np,models,results
    pause()
    log('启动基础模型内部验证')
    import torch, numpy as np, models
    check(torch.backends.mps.is_available(),'未发现 MPS')
    torch.set_num_threads(2)
    verify()
    results={}
    report()
    pending=list(names)
    while pending:
        ready=[m for m in pending if m=='unet' or (HERE/'weights'/FILES[m][0]).exists()]
        part=HERE/'weights/ade_51.3.pth.part'
        if 'segvit' in pending and part.exists() and part.stat().st_size>1_300_000_000 and sha(part)==FILES['segvit'][1]:
            ready.insert(0,'segvit')
        m=(ready or pending)[0]
        run_arm(m,'base')
        pending.remove(m)
    winner=max(results,key=lambda key:mean(results[key]))[0]
    log('开始第二阶段对照',model=winner)
    run_arm(winner,'tuned')
    best=max(results,key=lambda key:mean(results[key]))
    best_mean=mean(results[best])
    lower=min(r['dice'] for r in results[best].values())
    verdict='达到开发目标，待复核分组稳定性后再进行第 2 轮纠错对照。' if best_mean>=.50 else '未达到开发目标，不进入纠错训练。'
    report(verdict)
    summary=dict(model=best[0],variant=best[1],macro_dice=best_mean,lower_group=lower,
                 target=.50,eligible=best_mean>=.50,correction_started=False)
    save(R/'done.json',summary)
    log('基础模型开发完成',**summary)
if __name__=='__main__':
    with (R/'lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit('已有 V3 任务运行')
        try:
            main()
        except Exception as exc:
            with (R/'errors.log').open('a') as f:
                traceback.print_exc(file=f)
            log('异常停止',error=str(exc)[:500])
            raise
