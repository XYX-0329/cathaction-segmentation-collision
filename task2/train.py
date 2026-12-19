"""Run after Task 1. Uses deterministic draws; never tunes on validation scores."""
import json,sys,hashlib,time,os
import numpy as np
import torch
from source import ROOT,OUT,DATA,SHA,lock,digest,save,write
from dataset import C,prepare,sample,VALID
from detector import Detector,Corrector,objective,decoded
from detection_metrics import decode
from report import report, METHODS
def event(stage,**meta):
    now=time.strftime('%Y-%m-%d %H:%M:%S')
    line={'time':now,'stage':stage,'pid':os.getpid(),**meta}
    with (OUT/'events.jsonl').open('a') as f:print(json.dumps(line,ensure_ascii=False),file=f)
    print(line,flush=True)
    write(ROOT/'STATUS.md',f'# CATHACTION Task 2 · {stage}\n\n{now}\n\n'+'\n'.join(f'- {k}　{v}' for k,v in meta.items())+'\n')
def paused():
    return (ROOT/'PAUSE').exists() or (ROOT.parent/'runs/PAUSE').exists()
def check():
    if paused():event('已暂停');sys.exit(0)
def train(data,stage,model,device,sig,base=None):
    path=OUT/(stage+'.pt')
    total=C['detector_steps' if stage=='base' else 'refiner_steps']
    opt=torch.optim.AdamW(model.parameters(),lr=C['lr'],weight_decay=.0001,foreach=False)
    meta={'sig':sig,'stage':stage,'total':total,'parent':None if base is None else digest(OUT/'base.pt')}
    start=0
    if path.exists():
        ck=torch.load(path,weights_only=True,map_location='cpu')
        assert ck['meta']==meta,'断点不兼容'
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['opt']);start=ck['step']
        if start==total:return model.eval()
    model.train()
    event('训练',model=stage,step=start,total=total,device=device)
    log=[]
    for i in range(start+1,total+1):
        x,y=[torch.from_numpy(a).to(device) for a in sample(data,stage,i)]
        opt.zero_grad(set_to_none=True)
        if base is None:loss=objective(model(x),y)
        else:
            with torch.no_grad():z0=base(x)
            _,loss=model(x,z0,y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),10)
        opt.step();log.append(loss.detach())
        if i==1 or i%C['save_every']==0 or i==total or paused():
            avg=torch.stack(log).mean().item();log=[]
            if not np.isfinite(avg) or not all(torch.isfinite(p).all().item() for p in model.parameters()):
                raise ValueError('非有限损失或权重')
            tmp=path.with_suffix('.tmp')
            torch.save({'model':model.state_dict(),'meta':meta,'step':i,'opt':opt.state_dict()},tmp)
            tmp.replace(path)
            event('训练',model=stage,step=i,total=total,loss=avg);check()
    return model.eval()

def infer(data,domain,nets,device,sig):
    frames,index,groups,_=data
    keys=groups[domain];base,solo,dual=nets
    path=OUT/domain;path.mkdir(exist_ok=True)
    with torch.inference_mode():
        for lo in range(0,len(keys),100):
            check()
            dst=path/f'{lo:05d}.json'
            chunk=keys[lo:lo+100]
            if dst.exists():
                prev=json.loads(dst.read_text())
                assert prev['sig']==sig and list(prev['predictions'])==chunk
                continue
            values={}
            for j in range(0,len(chunk),C['batch']):
                check()
                batch=chunk[j:j+C['batch']]
                x=torch.from_numpy(np.stack([frames[index[k]] for k in batch])[:,None]).to(device,dtype=torch.float32)/255.
                z=base(x)
                outputs=[z]+solo(x,z)[0]+dual(x,z)[0]
                for key in batch:values[key]={}
                for label,raw in zip(METHODS,outputs,strict=True):
                    a=decoded(raw).cpu().numpy()
                    assert np.isfinite(a).all()
                    for key,mat in zip(batch,a,strict=True):values[key][label]=decode(mat,cap=5)
            save(dst,{'sig':sig,'predictions':values})
            event('验证推理',domain=domain,frames=lo+len(chunk),total=len(keys))
def run(data,device,sig):
    torch.manual_seed(C['seed'])
    base=train(data,'base',Detector().to(device),device,sig)
    nets=[base]
    for stage in ['self','dual']:
        check()
        torch.manual_seed(C['seed']+1)
        nets.append(train(data,stage,Corrector(stage=='dual').to(device),device,sig,base))
    result={}
    for domain in VALID:
        check()
        infer(data,domain,nets,device,sig)
        event('计算 AP',domain=domain)
        result[domain]=report(data,domain,sig,check)
    from report import finish
    finish(result)
    save(OUT/'done.json',{'sig':sig,'result':result})
    event('两组验证完成',report='runs/REPORT.md')
def main():
    check()
    if not (ROOT.parent/'runs/done.json').exists():raise RuntimeError('请从串行任务启动，先完成 Task 1')
    if not torch.backends.mps.is_available():raise RuntimeError('MPS 不可用')
    event('检查数据并准备输入')
    data=prepare()
    check()
    version={n:digest(ROOT/n) for n in ('dataset.py','detector.py','train.py','report.py','detection_metrics.py','config.json')}
    version.update(torch=str(torch.__version__),archive=SHA,cache=digest(DATA/'cache.json'))
    sig=hashlib.sha256(json.dumps(version,sort_keys=True).encode()).hexdigest()
    manifest=OUT/'manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())==version,'代码或数据有变化'
    else:save(manifest,version)
    run(data,'mps',sig)
    if (OUT/'done.json').exists():
        from combine import combine
        combine()
        event('两项任务汇总完成',report='runs/BOTH.md')
if __name__=='__main__':
    with lock(OUT/'train.lock'),lock(ROOT.parent/'runs/lock'):
        main()
