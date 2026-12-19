"""Sequential V5.2 and V5.3, local only. No validation-driven model changes."""
from protocol5 import *
from evaluate import evaluate,report
import traceback,math,gc

def train(arm,by,hold,meta):
    import torch
    from base_v3 import models
    cfg=split(by,hold,arm)
    files=[H/f for f in ('protocol5.py','train.py','evaluate.py')]+[P/f for f in
        ('base_v3/models.py','segformer/network.py','v2/hybrid.py','model.py','base_v3/transfer.py')]
    cfg.update(code={str(f.relative_to(P)):sha(f) for f in files},torch=str(torch.__version__),
               index=meta['index'],cache={str(g):meta['files'][f'g{g}.npy'] for g in GROUPS})
    dst=R/arm
    dst.mkdir(exist_ok=True)
    manifest=dst/'config.json'
    ck=dst/'latest.pt'
    if manifest.exists():assert read(manifest)==cfg,'配置已变，已保留原断点'
    else:save(manifest,cfg)
    if (dst/'done.json').exists():
        d=read(dst/'done.json')
        assert d['checkpoint']==sha(ck) and d['config']==sha(manifest)
        assert all(sha(dst/name)==v for name,v in d['files'].items())
        return
    pause()
    g=cfg['source']
    torch.manual_seed(cfg['seed'])
    net=models.Binary('segformer',W).to('mps')
    opt=torch.optim.AdamW(models.groups(net,'tuned'),weight_decay=1e-4,foreach=False)
    start=0
    if ck.exists():
        state=torch.load(ck,map_location='cpu',weights_only=True)
        assert state['config']==cfg
        net.load_state_dict(state['net'])
        opt.load_state_dict(state['opt'])
        start=state['step']
        del state
    log('整图训练准备完成',arm=arm,step=start,total=STEPS,train_frames=len(cfg['training']),device='mps')
    if start in CHECKS:evaluate(net,cfg,by,start)
    trainset=access(arm,g,'train',start,cfg['training'])
    assert np.array_equal(np.count_nonzero(trainset[:,1],axis=(1,2)),[int(by[g][i]['foreground']) for i in cfg['training']])
    assert np.all((trainset[:,1]==0)|(trainset[:,1]==255))
    net.train()
    begin=time.monotonic();losses=[]
    for s in range(start+1,STEPS+1):
        pause()
        batch=torch.from_numpy(sample(trainset,g,s)).to('mps')
        factor=min(1.,s/40)*(.1+.9*(1+math.cos(math.pi*max(0,s-40)/(STEPS-40)))/2)
        for entry in opt.param_groups:entry['lr']=entry['start_lr']*factor
        opt.zero_grad(set_to_none=True)
        z=net(batch[:,:1])
        loss=models.criterion(z,batch[:,1:2],'tuned')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
        opt.step()
        losses.append(loss.detach())
        if s in (1,10) or s%50==0:
            avg=float(torch.stack(losses).mean().item())
            assert math.isfinite(avg)
            dt=(time.monotonic()-begin)/len(losses)
            if s==1 or s%100==0:
                tmp=dst/'latest.tmp'
                torch.save(dict(config=cfg,step=s,net=net.state_dict(),opt=opt.state_dict()),tmp)
                tmp.replace(ck)
            log('训练中',arm=arm,step=s,total=STEPS,global_step=STEPS*ARMS.index(arm)+s,
                mean_loss=round(avg,6),seconds_per_step=round(dt,4),last_batch_pred=int((z.detach()>=0).sum().item()),
                last_batch_fg=int(batch[:,1].sum().item()))
            losses.clear()
            if s in CHECKS:evaluate(net,cfg,by,s)
            begin=time.monotonic()
    files={str(f.relative_to(dst)):sha(f) for f in dst.glob('step_*/*') if f.suffix in ('.csv','.npy','.json')}
    assert len(files)==len(CHECKS)*len(cfg['eval_sets'])*3
    save(dst/'done.json',dict(checkpoint=sha(ck),config=sha(manifest),files=files,step=STEPS))
    log('本次训练完成',arm=arm,step=STEPS,finished=ARMS.index(arm)+1)
def run():
    pause()
    if (R/'done.json').exists():
        print('已完成，不重复运行')
        return
    log('核对本地数据与预训练权重')
    by,hold,meta=inputs()
    for arm in ARMS:split(by,hold,arm)
    report()
    import torch
    assert torch.backends.mps.is_available()
    torch.set_num_threads(2)
    for arm in ARMS:
        pause()
        train(arm,by,hold,meta)
        gc.collect()
        torch.mps.empty_cache()
    metrics=report()
    assert len(metrics)==24
    def avg(tag):
        d=[x['dice'] for x in metrics if x['step']==STEPS and
           ('full' if x['arm'].startswith('v52') else 'same' if x['source']==x['target'] else 'cross')==tag]
        assert len(d)==2
        return sum(d)/2
    summary=dict(total_steps=4*STEPS,v52=avg('full'),v53_same=avg('same'),v53_cross=avg('cross'),
        evaluated=len(metrics),correction_started=False)
    save(R/'done.json',summary)
    log('两阶段完成',**summary)
if __name__=='__main__':
    with (R/'lock').open('a') as own,(P/'base_v3/runs/lock').open('r') as shared:
        try:
            for fd in (own,shared):fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:sys.exit('已有训练实例，未启动副本')
        try:run()
        except Exception as e:
            with (R/'errors.log').open('a') as f:traceback.print_exc(file=f)
            log('异常停止',error=str(e)[:400])
            raise
