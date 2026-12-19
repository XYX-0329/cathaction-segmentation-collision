"""V5 diagnostic. One fresh SegFormer-B0, same 16 frames for fitting and evaluation."""
import json,csv,time,math,os,fcntl,sys,traceback
from datetime import datetime
import numpy as np
from sample16 import ROOT,HERE,R,SEED,load16,sha,FILES
R.mkdir(exist_ok=True,parents=True)
STEPS=800
BATCH=2
INTERVAL=40
TARGET=.90
def write(p,data):
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(data)
    tmp.replace(p)
def save(p,x):
    write(p,json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def table(p,rows):
    tmp=p.with_suffix('.csv.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(p)
def log(event,**kw):
    stamp=datetime.now().isoformat(timespec='seconds')
    entry=dict(time=stamp,pid=os.getpid(),event=event,**kw)
    print(stamp,event,kw,flush=True)
    with (R/'events.jsonl').open('a') as f:print(json.dumps(entry,ensure_ascii=False),file=f)
    write(HERE/'STATUS.md',f'# V5 · 16 张训练图 · {event}\n\n{stamp}  ·  PID {os.getpid()}\n\n'+
          '\n'.join(f'- {k}　{v}' for k,v in kw.items())+
          '\n\n这是同图拟合检查。模型未在新视频上评估。\n\n[学习曲线数据](runs/overfit16/curve.csv) · [实验设计](README.md)\n')
def pause():
    if any((d/'PAUSE').exists() for d in [ROOT,ROOT/'runs',HERE,HERE/'runs',R,ROOT/'base_v4/runs',ROOT/'task2']):
        log('已暂停，保留已有断点')
        raise SystemExit
def predict(net,X,truth,items,step):
    net.eval()
    with torch.inference_mode():
        logits=torch.cat([net(x)[:,0] for x in X.split(BATCH)]).cpu().numpy()
    assert logits.shape==truth.shape and np.isfinite(logits).all()
    pred=logits>=0
    frame_scores=[]
    for row,y,p in zip(items,truth,pred,strict=True):
        fg,pos,tp=map(int,map(np.count_nonzero,(y,p,y&p)))
        frame_scores.append(dict(key=row['key'],group=row['group'],series=row['series'],fg=fg,pos=pos,tp=tp,
                            fp=pos-tp,fn=fg-tp,dice=2*tp/(fg+pos),precision=tp/pos if pos else None,recall=tp/fg))
    v=np.asarray([a['dice'] for a in frame_scores])
    tp,fp,fn=[sum(x[k] for x in frame_scores) for k in ['tp','fp','fn']]
    summary=dict(step=step,epochs=step//8,dice=float(v.mean()),median=float(np.median(v)),
                 lowest=float(v.min()),g2=float(v[:8].mean()),g3=float(v[8:].mean()),
                 precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn),
                 empty=sum(x['pos']==0 for x in frame_scores),reached=int((v>=TARGET).sum()),fp=fp,fn=fn)
    with (R/'masks.tmp').open('wb') as out: np.save(out,np.packbits(pred,axis=-1))
    (R/'masks.tmp').replace(R/f'masks_{step:04d}.npy')
    table(R/f'frames_{step:04d}.csv',frame_scores)
    if step==STEPS:
        with (R/'logits.tmp').open('wb') as out: np.save(out,logits)
        (R/'logits.tmp').replace(R/'logits.npy')
    return summary
def fit():
    global torch
    pause()
    if (R/'done.json').exists():
        print('诊断已完成，跳过重复训练')
        return
    log('核验训练图与预训练权重')
    items,images,truth=load16()
    weights=ROOT/'base_v3/weights'/FILES['segformer'][0]
    assert sha(weights)==FILES['segformer'][1]
    import torch
    from base_v3 import models
    torch.set_num_threads(2)
    assert torch.backends.mps.is_available()
    torch.manual_seed(SEED)
    files=[HERE/'overfit16.py',HERE/'sample16.py',ROOT/'base_v3/models.py',ROOT/'segformer/network.py',ROOT/'v2/hybrid.py',ROOT/'model.py']
    cfg=dict(model='V3 tuned SegFormer-B0',seed=SEED,steps=STEPS,threshold=.50,target=TARGET,
             batch=BATCH,input_size=512,augmentation=False,weights=FILES['segformer'][1],
             data='human training only',items=items,torch=str(torch.__version__),
             code={str(f.relative_to(ROOT)):sha(f) for f in files})
    manifest=R/'config.json'
    if manifest.exists():
        assert json.loads(manifest.read_text())==cfg,'配置不一致，保留已有文件'
    else:
        save(manifest,cfg)
        table(R/'sample.csv',items)
    with (R/'reads.jsonl').open('a') as f:
        print(json.dumps(dict(stage='same_frame_fit',archive='segmentation_human_train.zip',groups=[2,3],
              images=[r['key'] for r in items],labels=True,external_test=False)),file=f)
    X=torch.from_numpy(images).to('mps',dtype=torch.float32)[:,None]/255
    Y=torch.from_numpy(truth).to('mps',dtype=torch.float32)[:,None]
    net=models.Binary('segformer',weights).to('mps')
    opt=torch.optim.AdamW(models.groups(net,'tuned'),weight_decay=1e-4,foreach=False)
    checkpoint=R/'latest.pt'
    history=[]
    start=0
    if checkpoint.exists():
        c=torch.load(checkpoint,weights_only=True,map_location='cpu')
        assert c['cfg']==cfg
        history=c['history']
        start=history[-1]['step']
        net.load_state_dict(c['net'])
        opt.load_state_dict(c['opt'])
        del c
    def evaluate(s,loss):
        result=predict(net,X,truth,items,s)
        result['train_loss']=loss
        history.append(result)
        tmp=R/'latest.tmp'
        torch.save(dict(cfg=cfg,net=net.state_dict(),opt=opt.state_dict(),history=history),tmp)
        tmp.replace(checkpoint)
        table(R/'curve.csv',history)
        log('同图评估',**result)
    if not history:evaluate(0,None)
    log('开始固定样本训练',step=start,total=STEPS,device='mps')
    losses=[];begin=time.monotonic()
    for s in range(start+1,STEPS+1):
        pause()
        net.train()
        epoch,j=divmod(s-1,8)
        idx=np.random.default_rng(SEED+epoch).permutation(16)[2*j:2*j+2].tolist()
        x,y=X[idx],Y[idx]
        scale=min(1.,s/40)*(.1+.9*(1+math.cos(math.pi*max(0,s-40)/(STEPS-40)))/2)
        for g in opt.param_groups:g['lr']=g['start_lr']*scale
        opt.zero_grad(set_to_none=True)
        z=net(x)
        loss=models.criterion(z,y,'tuned')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
        opt.step()
        losses.append(loss.detach())
        if s in (1,8) or s%20==0:
            avg=float(torch.stack(losses).mean().item())
            assert math.isfinite(avg)
            if s%INTERVAL:
                log('训练中',step=s,total=STEPS,loss=round(avg,6),seconds_per_step=round((time.monotonic()-begin)/len(losses),3))
            else:
                evaluate(s,avg)
                losses=[];begin=time.monotonic()
    final=history[-1]
    assert final['step']==STEPS and len(history)==21
    best=max(history,key=lambda x:x['dice'])
    summary=dict(final=final,best=best,passes=final['dice']>=TARGET,goal=TARGET,
                 same_training_images=True,validation=False,checkpoint_sha=sha(checkpoint))
    save(R/'done.json',summary)
    log('16 张同图实验完成',step=STEPS,mean_dice=final['dice'],frames_above_target=final['reached'],best_step=best['step'],best_dice=best['dice'])
if __name__=='__main__':
    with (R/'lock').open('a') as lock,(ROOT/'base_v3/runs/lock').open('r') as shared:
        try:
            for f in (lock,shared):fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit('已有基础模型任务在运行')
        try:fit()
        except Exception as e:
            with (R/'errors.log').open('a') as f:traceback.print_exc(file=f)
            log('异常停止',reason=str(e)[:360])
            raise
