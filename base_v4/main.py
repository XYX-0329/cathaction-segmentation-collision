"""Task 1 only. Two internal cross-prediction directions, no held-out/test reads."""
from pathlib import Path
from datetime import datetime
import os, sys, csv, json, fcntl, time, math, traceback, hashlib, gc
HERE=Path(__file__).resolve().parent
P=HERE.parent
sys.path.insert(0,str(P))
from base_v3.transfer import sha, FILES
from neighbors import build
R=HERE/'runs'
R.mkdir(exist_ok=True)
cache=P/'data/cache'
seed=20261218
steps=800
batch_size=4
directions=(2,3)
arms=('temporal','miss','center')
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
    write(HERE/'STATUS.md',f'# 基础模型 V4 · {event}\n\n{stamp} · PID {os.getpid()}\n\n'+
          '\n'.join(f'- {k}　{v}' for k,v in kw.items())+
          '\n\n[内部结果](RESULTS.md) · [设计](README.md) · [日志](runs/events.jsonl)\n')
def pause():
    if any(p.exists() for p in [R/'PAUSE',HERE/'PAUSE',P/'PAUSE',P/'runs/PAUSE',P/'task2/PAUSE',P/'base_v3/PAUSE',P/'base_v3/runs/PAUSE']):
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
        v=methods.sample(a,config['patch'],np.random.default_rng(seed*10000+train_group*1000+s),neighbors[train_group],variant=='temporal')
        factor=min(1.,s/40)*(.1+.9*(1+math.cos(math.pi*max(0,s-40)/(steps-40)))/2)
        for g in opt.param_groups:
            g['lr']=g['start_lr']*factor
        opt.zero_grad(set_to_none=True)
        z=net(v[:,:-1])
        loss=methods.objective(z,v[:,-1:],variant)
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
                seconds_per_step=round(dt,4),pos=int((z.detach()>=0).sum().item()),fg=int(v[:,-1].sum().item()))
            losses.clear()
            t=time.monotonic()
    return net.eval()
def predict(net,k):
    imgs=read(k,5-k,'predict')
    dest=work/'masks'
    dest.mkdir(exist_ok=True)
    b=4
    with torch.inference_mode():
        for i in range(0,len(imgs),b):
            pause()
            out=dest/f'{i:05d}.npy'
            if out.exists():
                continue
            if i%100==0:
                log('整帧预测',run=work.name,frames=i,total=len(imgs))
            if isinstance(net,methods.SequenceModel):
                index=np.array(neighbors[k][i:i+b],dtype=int)
                inputs=imgs[index]
            else:
                inputs=imgs[i:i+b,None].copy()
            x=torch.from_numpy(inputs).to('mps',dtype=torch.float32)/255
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
def load(p):
    return json.loads(p.read_text())

def baseline(k):
    folder=P/f'base_v3/runs/tuned_segformer_{5-k}_to_{k}'
    config=load(folder/'config.json')
    check((config['model'],config['train'],config['validation'],config['steps'],config['patch'],config['threshold'],config['weight'])==
          ('segformer',5-k,k,steps,256,.5,FILES['segformer'][1]),'V3 配置')
    for filename,digest in config['code'].items():
        check(sha(P/filename)==digest,filename)
    ref=load(folder/'done.json')
    check(sha(folder/'per_frame.csv')==ref['csv_sha'],'V3 逐帧表')
    return folder,ref

def paired(k):
    source,base=baseline(k)
    with (source/'per_frame.csv').open() as f:
        old=list(csv.DictReader(f))
    with (work/'per_frame.csv').open() as f:
        new=list(csv.DictReader(f))
    groups={}
    unique={}
    changes=[]
    for a,b in zip(old,new,strict=True):
        check(a['key']==b['key'] and a['series']==b['series'] and a['fg']==b['fg'],'配对')
        delta=float(b['dice'])-float(a['dice'])
        groups.setdefault(a['series'],[]).append(delta)
        frame=a['key'].split('_img-')[1].split('_')[0]
        unique.setdefault((a['series'],frame),[]).append(delta)
        changes.append([a['key'],a['series'],a['dice'],b['dice'],delta,
                        int(b['fp'])-int(a['fp']),int(b['fn'])-int(a['fn'])])
    with (work/'paired.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['key','series','V3','V4','delta_dice','delta_fp','delta_fn'])
        w.writerows(changes)
    per_series=[float(np.mean(v)) for v in groups.values()]
    return dict(delta=float(np.mean([r[4] for r in changes])),series=len(groups),
                improved=sum(x>0 for x in per_series),series_delta=float(np.mean(per_series)),
                timestamp_delta=float(np.mean([np.mean(v) for v in unique.values()])),
                delta_fp=sum(x[5] for x in changes),delta_fn=sum(x[6] for x in changes))

def run(arm,k,path):
    global work
    pause()
    work=R/f'{arm}_{5-k}_to_{k}'
    work.mkdir(exist_ok=True)
    files=[HERE/'main.py',HERE/'methods.py',HERE/'neighbors.py',P/'base_v3/models.py',
           P/'v2/hybrid.py',P/'model.py',P/'segformer/network.py']
    cfg=dict(model='segformer',variant=arm,seed=seed,train=5-k,validation=k,held=1,
             threshold=.5,patch=256,batch=4,steps=steps,weight=FILES['segformer'][1],
             index=manifest['index'],archive=manifest['archive'],torch=str(torch.__version__),
             code={str(p.relative_to(P)):sha(p) for p in files})
    if (work/'config.json').exists():
        check(load(work/'config.json')==cfg,'已有结果签名不符，停止以保留断点')
    else:
        save(work/'config.json',cfg)
    done=work/'done.json'
    if done.exists():
        summary=load(done)
        check(summary['csv_sha']==sha(work/'per_frame.csv') and summary['pairs_sha']==sha(work/'paired.csv'),'结果校验')
        return summary
    torch.manual_seed(seed+5-k)
    cls=methods.SequenceModel if arm=='temporal' else models.Binary
    net=cls('segformer',path).to('mps')
    net=train(net,5-k,arm,cfg)
    batch=predict(net,k)
    result=score(k,batch)
    result.update(paired(k))
    check(abs(result['dice']-baseline(k)[1]['dice']-result['delta'])<1e-10,'配对差值不符')
    result.update(csv_sha=sha(work/'per_frame.csv'),pairs_sha=sha(work/'paired.csv'))
    save(done,result)
    log('完成内部验证',run=work.name,**result)
    return result

labels_zh={'tuned':'V3 基准','temporal':'相邻三帧','miss':'漏检加权','center':'软 clDice'}
def report(results):
    body=['# SegFormer 单项改动对照','',
          '同一批开发帧按组内逐帧平均，再给两组相同权重。所有差值均相对于 V3 优化版。未完成的方向暂不计入总分。','',
          '| 方法 | 验证组 | 帧数 | Dice | 差值 | 精确率 | 召回率 | 空预测 | 改善序列 |',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    macro={}
    for name,d in results.items():
        for k,r in d.items():
            prec='—' if r['precision'] is None else f"{r['precision']:.2%}"
            win=f"{r['improved']}/{r['series']}" if 'improved' in r else '—'
            body.append(f"| {labels_zh[name]} | {k} | {r['n']} | {r['dice']:.4f} | {r.get('delta',0):+.4f} | {prec} | {r['recall']:.2%} | {r['empty']} | {win} |")
        if len(d)==2:
            macro[name]=sum(v['dice'] for v in d.values())/2
    body+=['','## 已完成的两组等权结果','']
    for name,avg in macro.items():
        body.append(f"- {labels_zh[name]} 的 Dice 为 {avg:.4f}，与基准相差 {avg-macro['tuned']:+.4f}。")
    body+=['','相邻三帧属于离线实验。各组参与了开发，结果不能代替三折验证。目标为 0.50，不自动启动纠错。',
           '','[进度](STATUS.md) · [设计](README.md) · [读取记录](runs/reads.jsonl)']
    write(HERE/'RESULTS.md','\n'.join(body)+'\n')
    return macro

def main():
    global torch,np,models,methods,neighbors
    pause()
    log('核验数据和权重')
    import numpy as np,torch,methods
    from base_v3 import models
    check(torch.backends.mps.is_available(),'MPS 不可用')
    torch.set_num_threads(2)
    verify()
    path=P/'base_v3/weights'/FILES['segformer'][0]
    check(sha(path)==FILES['segformer'][1],'权重未通过校验')
    neighbors={}
    info={}
    for k in directions:
        neighbors[k],info[k]=build(rows[k])
    check((info[2]['timestamps'],info[3]['timestamps'])==(1327,793),'时间点数')
    save(R/'temporal_index.json',dict(summary=info,indices=neighbors))
    results={'tuned':{k:baseline(k)[1] for k in directions}}
    report(results)
    log('三项自检开始')
    smoke=methods.smoke(path,seed)
    save(R/'smoke.json',smoke)
    log('三项自检通过',**smoke)
    for arm in arms:
        results[arm]={}
        for k in directions:
            results[arm][k]=run(arm,k,path)
            macro=report(results)
            gc.collect()
            torch.mps.empty_cache()
    best=max(macro,key=macro.get)
    final=dict(macro=macro,best=best,target=.50,eligible=macro[best]>=.50,correction_started=False)
    save(R/'done.json',final)
    log('三项对照完成',**final)
if __name__=='__main__':
    with (R/'lock').open('a') as lock, (P/'base_v3/runs/lock').open('r') as prior:
        try:
            for fd in (lock,prior):
                fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit('V3 或 V4 正在运行，不启动副本')
        try:
            main()
        except Exception as exc:
            with (R/'errors.log').open('a') as f:
                traceback.print_exc(file=f)
            log('异常停止',error=str(exc)[:500])
            raise
