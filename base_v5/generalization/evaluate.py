from protocol5 import *

def metrics(d):
    tp,fp,fn=[sum(int(a[k]) for a in d) for k in ('tp','fp','fn')]
    seq=sorted({a['series'] for a in d})
    def avg(x):return float(np.mean(list(x)))
    return dict(n=len(d),sequences=len(seq),dice=avg(float(a['dice']) for a in d),
        series_dice=avg(avg(float(a['dice']) for a in d if a['series']==s) for s in seq),
        positive_dice=avg(float(a['dice']) for a in d if int(a['fg'])),
        precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn),empty=sum(int(a['pos'])==0 for a in d),
        tp=tp,fp=fp,fn=fn)

def evaluate(net,cfg,by,step):
    import torch
    arm=cfg['arm']
    net.eval()
    for k,ix in cfg['eval_sets'].items():
        g=int(k)
        dst=R/arm/f'step_{step:04d}_g{g}'
        dst.mkdir(exist_ok=True)
        if (dst/'metrics.json').exists():
            out=read(dst/'metrics.json')
            assert out['csv_sha']==sha(dst/'frames.csv') and out['mask_sha']==sha(dst/'masks.npy')
            continue
        pause()
        imgs=access(arm,g,'predict',step,ix)
        path=dst/'masks.npy'
        if not path.exists():
            masks=np.empty((len(ix),512,64),dtype=np.uint8)
            with torch.inference_mode():
                for j in range(0,len(ix),2):
                    pause()
                    if j%200==0:log('预测留出帧',arm=arm,step=step,group=g,frames=j,total=len(ix))
                    x=torch.from_numpy(imgs[j:j+2]).to('mps',dtype=torch.float32)[:,None]/255
                    z=net(x)[:,0].cpu().numpy()
                    assert z.shape==imgs[j:j+2].shape and np.isfinite(z).all()
                    masks[j:j+2]=np.packbits(z>=0,axis=-1)
            tmp=dst/'masks.tmp'
            with tmp.open('wb') as f:np.save(f,masks)
            tmp.replace(path)
        del imgs
        masks=np.load(path,mmap_mode='r',allow_pickle=False)
        assert masks.dtype==np.uint8 and masks.shape==(len(ix),512,64)
        labels=access(arm,g,'score',step,ix)
        d=[]
        for y,m,i in zip(labels,masks,ix,strict=True):
            a=by[g][i]
            truth=y>0
            p=np.unpackbits(m,axis=-1).astype(bool)
            tp,fg,pos=map(int,map(np.count_nonzero,(truth&p,truth,p)))
            assert fg==int(a['foreground'])
            d.append(dict(key=a['key'],series=a['series'],tp=tp,fp=pos-tp,fn=fg-tp,fg=fg,pos=pos,
                          dice=2*tp/(pos+fg) if pos+fg else 1.))
        del labels
        table(dst/'frames.csv',d)
        out=dict(arm=arm,step=step,source=cfg['source'],target=g,mask_sha=sha(path),csv_sha=sha(dst/'frames.csv'),**metrics(d))
        save(dst/'metrics.json',out)
        log('完成留出评估',**{k:v for k,v in out.items() if not k.endswith('sha')})
        report()
    net.train()

def report():
    data=[read(p) for p in sorted(R.glob('v5?_g?/step_*/metrics.json'))]
    lookup={(a['arm'],a['step'],a['target']):a for a in data}
    lines=['# Task 1 · 512 × 512 整图训练与未见序列评估','',
           f'已完成 {len(data)} / 24 项评估。主结果固定为第 3200 步，按目标组等权。只评价模型 A。','',
           '## V5.2  全组训练后跨组预测','',
           '| 步数 | 3 → 2 | 2 → 3 | 两组等权 Dice |','|---:|---:|---:|---:|']
    def pct(x):return '—' if x is None else f'{x:.2%}'
    def val(a,s,g):return lookup.get((a,s,g),{}).get('dice')
    for s in CHECKS:
        a,b=val('v52_g3',s,2),val('v52_g2',s,3)
        lines.append(f'| {s} | {pct(a)} | {pct(b)} | {pct((a+b)/2 if None not in (a,b) else None)} |')
    lines+=['','V3 调优版参考值为 33.23%。训练步数、采样方式、批量和输入尺寸有差异，不能单独归因。','',
        '## V5.3  相同留出帧上的同组与跨组比较','',
        '| 步数 | 目标组 | 同组 Dice | 跨组 Dice | 差值（百分点） |','|---:|---:|---:|---:|---:|']
    for s in CHECKS:
        for g in GROUPS:
            a,b=val(f'v53_g{g}',s,g),val(f'v53_g{5-g}',s,g)
            gap='—' if None in (a,b) else f'{100*(a-b):+.2f}'
            lines.append(f'| {s} | {g} | {pct(a)} | {pct(b)} | {gap} |')
    lines+=['','## 逐次评估','',
        '| 训练 | 步数 | 目标组 | 帧数 | Dice | 按序列等权 Dice | 非空 Dice | 精确率 | 召回率 | 空预测帧 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for x in data:
        loc="runs/{arm}/step_{step:04d}_g{target}/frames.csv".format(**x)
        vals=' | '.join(pct(x[k]) for k in ['dice','series_dice','positive_dice','precision','recall'])
        lines.append(('| [{arm}]('+loc+') | {step} | {target} | {n} | '+vals+' | {empty} |').format(**x))
    lines+=['','前缀组不等于已确认的患者。各组帧数和图像内容不同，结果仅供内部开发。','',
            '[训练状态](STATUS.md) · [方案](README.md)']
    write(H/'RESULTS.md','\n'.join(lines)+'\n')
    return data
