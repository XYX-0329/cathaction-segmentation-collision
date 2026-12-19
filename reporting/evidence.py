"""Read-only project adapter. No model imports, network calls or tuning."""
from pathlib import Path
import csv, json, sys
import numpy as np
from collections import Counter
from statistics import mean
HERE=Path(__file__).resolve().parent
P=HERE.parent
T=P/'task2'
D=P.parent/'DRIVE'/'results'
sys.path.insert(0,str(T))
def read(p):
    return json.loads(p.read_text())
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def table(p,records):
    if not records:return
    with p.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
def events(path):
    if not path.exists():return []
    b=path.read_bytes().splitlines(keepends=True)
    return [json.loads(s) for s in b if s.endswith(b'\n')]
def valid_folds():
    return [g for g in range(1,4) if (P/f'runs/fold_{g}/done.json').exists()]
def ready():
    return (T/'runs/done.json').exists()
def drive():
    if not (D/'paired.csv').exists():return None
    a=rows(D/'paired.csv')
    b=rows(D/'metrics.csv')
    assert sorted(int(r['image']) for r in a)==list(range(21,41))
    assert len(b)==260
    for r in a:
        assert abs(float(r['dual2'])-float(r['self2'])-float(r['delta']))<1e-9
    for k in ['base','self2','dual2']:
        z=[r for r in b if r['group']+(r['round'] if r['round']!='0' else '')==k]
        assert len(z)==20
        assert abs(mean(float(r['dice']) for r in z)-mean(float(r[k]) for r in a))<1e-9
    return a,b

def divide(a,b,fallback=np.nan):
    return a/b if b else fallback
def segmentation(dest,folds):
    from combine import validate_row
    methods=['base']+[s+str(i) for s in ['self','dual','add','shift'] for i in [1,2,3]]
    registry=rows(P/'checks/pairs.csv')
    pix=Counter(r['pixel_sha256'] for r in registry)
    allrows=[];summ=[];edits=[]
    for g in folds:
        folder=P/f'runs/fold_{g}'
        check=read(folder/'done.json')
        assert check['n']==[3094,1327,862][g-1]
        assert read(folder/'manifest.json')['held']==g
        logs=events(folder/'reads.jsonl')
        assert logs and all(l['stage'] in ['validation','score'] and (not l['labels'] or l['stage']=='score') for l in logs if l['group']==g)
        raw=rows(folder/'scores.csv');ref=[r for r in registry if int(r['group'])==g]
        assert len(raw)==len(ref)==check['n']
        for i,(r,y) in enumerate(zip(raw,ref)):
            validate_row(r)
            assert int(r['index'])==i and int(r['group'])==g and r['series']==y['series']
            assert int(r['duplicate'])==int(pix[y['pixel_sha256']]>1)
            assert int(r['empty'])==int(int(y['foreground'])==0)
            r['fg']=int(y['foreground'])
        for k in methods:
            counts=[];stats=[]
            for r in raw:
                fp=int(r[k+'_fp']);fn=int(r[k+'_fn'])
                tp=r['fg']-fn;tn=512*512-tp-fp-fn
                assert min(tp,tn,fp,fn)>=0
                dice=divide(2*tp,2*tp+fp+fn,1.)
                assert abs(dice-float(r[k]))<1e-9
                fg=divide(tp,tp+fp+fn,1.)
                stats.append([dice,fg,(fg+divide(tn,tn+fp+fn,1.))/2,(tp+tn)/(512**2)])
                counts.append([tp,fp,fn,tn])
            tp,fp,fn,tn=map(int,np.sum(counts,0))
            dice,fg,miou,acc=map(float,np.mean(stats,0))
            assert abs(dice-check[k])<1e-9
            summ.append(dict(group=g,method=k,n=len(raw),dice=dice,iou=fg,miou=miou,accuracy=acc,
                     precision=divide(tp,tp+fp),recall=divide(tp,tp+fn),specificity=divide(tn,tn+fp),tp=tp,fp=fp,fn=fn,tn=tn))
            if k!='base':
                edits.append(dict(group=g,method=k,n=len(raw),**{e:sum(int(r[k+'_'+e]) for r in raw) for e in ['recovered','lost','new_fp','removed_fp']}))
        allrows+=raw
    if len(folds)==3 and (P/'runs/done.json').exists():
        final=read(P/'runs/done.json')
        assert final['n']==len(allrows)==5283
        assert abs(mean(r['dice'] for r in summ if r['method']=='dual2')-mean(r['dice'] for r in summ if r['method']=='self2')-final['delta'])<1e-9
    table(dest/'seg_metrics.csv',summ);table(dest/'seg_edits.csv',edits)
    table(dest/'seg_pairs.csv',[{k:r[k] for k in ['group','series','index','duplicate','empty','base','self2','dual2','delta']} for r in allrows])
    return summ,edits,allrows

def precision_curve(truth,pred,c):
    from detection_metrics import iou
    n=sum(b[0]==c for b in truth.values())
    assert n>0
    ranked=sorted([(d[5],k,d[1:5]) for k,boxes in pred.items() for d in boxes if d[0]==c],key=lambda x:(-x[0],x[1]))
    hit=set();tp=[]
    for conf,k,b in ranked:
        gt=truth[k]
        if k not in hit and gt[0]==c and iou(b,[gt[1:]])[0]>=.5-1e-7:hit.add(k)
        tp.append(len(hit))
    p=np.array(tp)/np.arange(1,len(tp)+1)
    envelope=np.r_[np.maximum.accumulate(p[::-1])[::-1],0.]
    grid=np.arange(101)/100
    return grid,envelope[np.searchsorted(np.asarray(tp)/n,grid)]
def detection(dest):
    from zipfile import ZipFile
    from dataset import splits
    from detection_metrics import evaluate,iou
    with ZipFile(T/'data/collision_detection.zip') as z:groups,gt=splits(z)
    done=read(T/'runs/done.json')
    curves={};curve_rows=[];scores=[];err=[]
    for domain in ['valid_phantom','valid_animal']:
        ref=done['result'][domain]['metrics']
        keys=groups[domain]
        samples={}
        for lo in range(0,len(keys),100):
            chunk=read(T/'runs'/domain/f'{lo:05d}.json')
            assert chunk['sig']==done['sig']
            samples.update(chunk['predictions'])
        assert list(samples)==keys
        truth={k:gt[k] for k in keys}
        for m,rec in ref.items():
            p={k:samples[k][m] for k in keys}
            assert rec['frames']==len(keys)
            scores.append(dict(domain=domain,method=m,n=len(keys),mAP=rec['mAP'],mAP50=rec['mAP50'],
                       AP0=rec['classes']['0']['AP'],AP1=rec['classes']['1']['AP'],
                       AP50_0=rec['classes']['0']['AP50'],AP50_1=rec['classes']['1']['AP50']))
            if m not in ('base','self2','dual2'):continue
            check=evaluate({k:[v] for k,v in truth.items()},p,[0,1])
            assert abs(check['mAP']-rec['mAP'])<1e-9
            for c in [0,1]:
                x,y=precision_curve(truth,p,c)
                assert abs(y.mean()-rec['classes'][str(c)]['AP50'])<1e-9
                curves[domain,c,m]=(x,y)
                curve_rows.extend(dict(domain=domain,method=m,cls=c,recall=a,precision=b) for a,b in zip(x,y))
            counts=Counter();offset=[]
            for k in keys:
                boxes=p[k];g=truth[k]
                if not boxes or boxes[0][-1]<.25:
                    counts['miss']+=1;continue
                top=boxes[0]
                offset.append(float(np.linalg.norm(np.subtract(top[1:3],g[1:3]))*384))
                if iou(top[1:5],[g[1:]])[0]<.5:counts['location']+=1
                elif g[0]!=top[0]:counts['class_error']+=1
                else:counts['hit']+=1
            assert sum(counts.values())==len(keys)
            q=np.quantile(offset,[.25,.5,.75]) if offset else [None]*3
            err.append(dict(domain=domain,method=m,n=len(keys),**{s:counts[s] for s in ('hit','class_error','location','miss')},
                       center_px_q1=q[0],center_px_median=q[1],center_px_q3=q[2]))
        assert abs(ref['dual2']['mAP']-ref['self2']['mAP']-done['result'][domain]['delta'])<1e-9
    table(dest/'det_metrics.csv',scores);table(dest/'det_pr50.csv',curve_rows);table(dest/'det_errors.csv',err)
    return scores,err,curves
