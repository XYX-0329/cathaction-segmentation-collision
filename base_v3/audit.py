"""Read-only audit of completed arms and matched, existing internal predictions."""
import csv, json, numpy as np
from pathlib import Path
from transfer import HERE,sha
P=HERE.parent
R=HERE/'runs'
def load(path):
    return json.loads(path.read_text())
def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))
def metrics(counts):
    tp,pos,fg=counts.T
    both=pos+fg
    d=np.divide(2*tp,both,out=np.ones(len(tp)),where=both>0)
    return dict(n=len(d),dice=float(d.mean()),positive_dice=float(d[fg>0].mean()),
                precision=float(tp.sum()/pos.sum()) if pos.sum() else None,
                recall=float(tp.sum()/fg.sum()),empty=int((pos==0).sum()),
                tp=int(tp.sum()),fp=int((pos-tp).sum()),fn=int((fg-tp).sum())),d
def audit():
    raw=rows(P/'checks/pairs.csv')
    reads=[json.loads(line) for line in (R/'reads.jsonl').read_text().splitlines() if line]
    assert all(r['group'] in (2,3) and r['held']==1 and r['train'] in (2,3)
               and (r['group']==r['train'])==(r['stage']=='train') and
               r['labels']==(r['stage']!='predict') for r in reads)
    results={}
    for k in (2,3):
        folders=sorted(p.parent for p in R.glob(f'*_to_{k}/done.json'))
        if not folders:
            continue
        expected=[r for r in raw if int(r['group'])==k]
        labels=np.load(P/f'data/cache/g{k}.npy',mmap_mode='r')[:,1]
        n=len(labels)
        for model in ['v2','segformer']:
            p=P/model/f'runs/fold_1/oof_{k}.npy'
            spec=load(p.with_suffix('.json'))
            assert spec['train']==[5-k] and spec['target']==k and sha(p)==spec['digest']
            prob=np.load(p,mmap_mode='r')
            counts=[]
            for x,y in zip(prob,labels,strict=True):
                m=x>=.5
                counts.append((np.count_nonzero(m&(y>0)),np.count_nonzero(m),np.count_nonzero(y)))
            results[model+'_old',k]=metrics(np.asarray(counts))
        for folder in folders:
            cfg=load(folder/'config.json')
            assert (cfg['train'],cfg['validation'],cfg['threshold'],cfg['steps'])==(5-k,k,.5,800)
            done=load(folder/'done.json')
            assert done['csv_sha']==sha(folder/'per_frame.csv')
            records=rows(folder/'per_frame.csv')
            assert [x['key'] for x in records]==[x['key'] for x in expected]
            stages=[r['stage'] for r in reads if r['run']==folder.name]
            assert stages[0]=='train' and stages[-1]=='score' and stages.index('predict')<stages.index('score')
            counts=[]
            for path in sorted((folder/'masks').glob('*.npy')):
                assert int(path.stem)==len(counts)
                for mask in np.unpackbits(np.load(path),axis=-1):
                    y=labels[len(counts)]
                    counts.append((np.count_nonzero(mask & (y>0)),np.count_nonzero(mask),np.count_nonzero(y)))
            assert len(counts)==n
            summary,d=metrics(np.asarray(counts))
            for key,val in summary.items():
                assert val==done[key], (folder,key,val,done[key])
            for (tp,pos,fg),dice,rec in zip(counts,d,records,strict=True):
                assert (tp,pos-tp,fg-tp,float(dice))==(int(rec['tp']),int(rec['fp']),int(rec['fn']),float(rec['dice']))
            results[cfg['model']+'_'+cfg['variant'],k]=(summary,d)
    return results
if __name__=='__main__':
    for pair,(s,_) in audit().items():
        print(pair,s)
