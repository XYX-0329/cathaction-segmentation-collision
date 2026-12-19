"""Recompute validation scores and coverage from saved binary masks, after inference."""
from pathlib import Path
import json, csv, hashlib, math
from collections import defaultdict
import numpy as np
import cv2
from neighbors import build

V=Path(__file__).resolve().parent
P=V.parent
R=V/'runs'
names={'tuned':'V3 基准','temporal':'相邻三帧','miss':'漏检加权','center':'软 clDice'}
def get(path):
    return json.loads(path.read_text())
def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
def rows(path):
    with path.open() as f:return list(csv.DictReader(f))
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dice(tp,fg,pos):
    return 2*tp/(fg+pos) if fg+pos else 1.
cross=cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3))
square=np.ones((3,3),np.uint8)
def skeleton(binary):
    # Binary analogue of the six residual layers used for training.
    y=np.ascontiguousarray(binary,dtype=np.uint8)
    skel=np.zeros_like(y)
    for _ in range(6):
        eroded=cv2.erode(y,cross)
        skel|=cv2.subtract(y,cv2.dilate(eroded,square))
        y=eroded
        if cv2.countNonZero(y)==0:break
    return skel
def masks(folder,n):
    parts=sorted((folder/'masks').glob('*.npy'))
    assert len(parts)==(n+3)//4
    for i,path in enumerate(parts):
        m=np.load(path,allow_pickle=False)
        assert int(path.stem)==i*4 and m.shape==(min(4,n-i*4),512,64) and m.dtype==np.uint8
        yield from np.unpackbits(m,axis=2)
def checkrun(folder,arm,k,idx):
    log=lines(folder.parent/'reads.jsonl')
    log=[r for r in log if r['run']==folder.name]
    assert [e['stage'] for e in log]==['train','predict','score']
    assert all(r['held']==1 and r['train']==5-k and r['group']==(5-k if r['stage']=='train' else k)
               and r['labels']==(r['stage']!='predict') for r in log)
    cfg=get(folder/'config.json')
    assert (cfg['validation'],cfg['train'],cfg['steps'],cfg['variant'],cfg['patch'],cfg['threshold'])==(k,5-k,800,arm,256,.5)
    for path,digest in cfg['code'].items():assert sha(P/path)==digest
    assert any(e.get('run')==folder.name and e.get('step')==800 for e in lines(folder.parent/'events.jsonl'))
    done=get(folder/'done.json')
    assert sha(folder/'per_frame.csv')==done['csv_sha']
    records=rows(folder/'per_frame.csv')
    assert [r['key'] for r in records]==[r['key'] for r in idx]
    if arm!='tuned':
        assert sha(folder/'paired.csv')==done['pairs_sha']
    return records
def validate(k):
    idx=[r for r in rows(P/'checks/pairs.csv') if int(r['group'])==k]
    n=len(idx)
    pairs,details=build(idx)
    assert pairs==[tuple(x) for x in get(R/'temporal_index.json')['indices'][str(k)]]
    folders={'tuned':P/f'base_v3/runs/tuned_segformer_{5-k}_to_{k}'}
    folders.update({a:R/f'{a}_{5-k}_to_{k}' for a in list(names)[1:]})
    records={a:checkrun(folder,a,k,idx) for a,folder in folders.items()}
    truth=np.load(P/f'data/cache/g{k}.npy',mmap_mode='r')[:,1]
    streams=[masks(folder,n) for folder in folders.values()]
    totals={a:defaultdict(int) for a in names}
    observed={a:[] for a in names}
    for i,(y,*preds) in enumerate(zip(truth,*streams,strict=True)):
        y=(y>0).astype(np.uint8)
        sk=skeleton(y)
        fg=cv2.countNonZero(y)
        assert fg==int(idx[i]['foreground'])
        for a,p in zip(names,preds,strict=True):
            rec=records[a][i]
            tp=cv2.countNonZero(y&p)
            pos=cv2.countNonZero(p)
            d=dice(tp,fg,pos)
            assert [int(rec[x]) for x in ('tp','fp','fn','fg','pos')]==[tp,pos-tp,fg-tp,fg,pos]
            assert float(rec['dice'])==d
            observed[a].append(d)
            t=totals[a]
            for key,value in [('tp',tp),('fp',pos-tp),('fn',fg-tp),('empty',int(pos==0)),
                              ('covered',cv2.countNonZero(sk&p)),('length',cv2.countNonZero(sk))]:
                t[key]+=value
    for a,t in totals.items():
        done=get(folders[a]/'done.json')
        assert all(t[x]==done[x] for x in ('tp','fp','fn','empty'))
        t['dice']=float(np.mean(observed[a]))
        assert abs(t['dice']-done['dice'])<1e-10
        t['coverage']=t['covered']/t['length']
        t['precision']=t['tp']/max(1,t['tp']+t['fp'])
        t['recall']=t['tp']/(t['tp']+t['fn'])
        delta=np.subtract(observed[a],observed['tuned'])
        series=defaultdict(list)
        unique=defaultdict(list)
        for x,r in zip(delta,idx):
            series[r['series']].append(x)
            unique[r['pixel_sha256']].append(x)
        t['series_wins']=sum(int(np.mean(g)>0) for g in series.values())
        t['unique_delta']=float(np.mean([np.mean(g) for g in unique.values()]))
        if a!='tuned':
            assert t['series_wins']==done['improved']
            assert abs(t['unique_delta']-done['timestamp_delta'])<1e-10
            paired=rows(folders[a]/'paired.csv')
            assert len(paired)==n
            for j,item in enumerate(paired):
                assert item['key']==idx[j]['key'] and float(item['delta_dice'])==delta[j]
                for col in ['fp','fn']:
                    assert int(item['delta_'+col])==int(records[a][j][col])-int(records['tuned'][j][col])
    return totals

def main():
    cv2.setNumThreads(1)
    assert not (R/'PAUSE').exists() and (R/'done.json').exists()
    summary=get(R/'done.json')
    assert not summary['correction_started']
    data={k:validate(k) for k in [2,3]}
    macro={}
    for a in names:
        score={c:sum(data[k][a][c] for k in data)/2 for c in ('dice','coverage','recall','precision','unique_delta')}
        score.update({c:sum(data[k][a][c] for k in data) for c in ('fp','fn','series_wins')})
        assert abs(summary['macro'][a]-score['dice'])<1e-10
        macro[a]=score
    print(json.dumps(macro,indent=2))
    (V/'verified.json').write_text(json.dumps(dict(groups=data,macro=macro),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
