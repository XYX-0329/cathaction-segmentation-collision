"""Evaluate saved binary predictions, with one record per source frame."""
from collections import Counter
import csv,json
import numpy as np
from protocol import C
METHODS=['base']+[k+str(i) for k in ('self','dual','add','shift') for i in (1,2,3)]
def compare(m,y):
    truth=int(y.sum())
    metrics={}
    for i,name in enumerate(METHODS):
        a=m[i]
        pos=int(a.sum());tp=int((a&y).sum());den=pos+truth
        metrics[name]=2*tp/den if den else 1.0
        metrics[name+'_fp']=pos-tp
        metrics[name+'_fn']=truth-tp
        if i==0:continue
        prev='base' if name.endswith('1') else METHODS[i-1]
        old=m[0] if prev=='base' else m[i-1]
        plus=a&~old;minus=old&~a
        recovered=int((plus&y).sum());added=int(plus.sum())-recovered
        lost=int((minus&y).sum());cleared=int(minus.sum())-lost
        assert metrics[prev+'_fp']-metrics[name+'_fp']==cleared-added
        assert metrics[prev+'_fn']-metrics[name+'_fn']==recovered-lost
        if name.startswith('add'):assert not minus.any()
        for label,num in zip(['recovered','new_fp','lost','removed_fp'],[recovered,added,lost,cleared]):
            metrics[name+'_'+label]=num
    metrics['delta']=metrics['dual2']-metrics['self2']
    return metrics

def stats(rows):
    assert rows
    return {k:float(np.mean([r[k] for r in rows])) for k in METHODS+['delta']}|dict(n=len(rows),improved=sum(r['delta']>0 for r in rows),worse=sum(r['delta']<0 for r in rows))
def score_fold(work,labels,rows,pause):
    b=C['inference_batch'];out=[]
    counts=Counter(r['pixel_sha256'] for r in rows)
    assert len(labels)==len(rows)
    for j in range(0,len(rows),b):
        pause()
        x=np.load(work/'pred'/f'{j:05d}.npy',allow_pickle=False)
        assert x.dtype==np.uint8 and x.shape==(min(b,len(rows)-j),13,512,64)
        for i,m in enumerate(np.unpackbits(x,axis=-1).astype(bool),j):
            r=rows[i];y=labels[i]>0
            assert int(y.sum())==int(r['foreground'])
            out.append(dict(group=r['group'],series=r['series'],index=i,duplicate=int(counts[r['pixel_sha256']]>1),empty=int(not y.any()),**compare(m,y)))
    assert len(out)==len(rows)
    with (work/'scores.tmp').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    (work/'scores.tmp').replace(work/'scores.csv')
    return stats(out)|dict(nonempty=stats([r for r in out if not r['empty']]),exclude_repeats=stats([r for r in out if not r['duplicate']]))
def summarize(run):
    reports=[]
    for k,n in zip([1,2,3],[3094,1327,862]):
        p=run/f'fold_{k}'
        res=json.loads((p/'done.json').read_text())
        with (p/'scores.csv').open() as f:rows=list(csv.DictReader(f))
        assert len(rows)==res['n']==n
        assert [int(r['index']) for r in rows]==list(range(n))
        assert all(int(r['group'])==k and abs(float(r['dual2'])-float(r['self2'])-float(r['delta']))<1e-12 for r in rows)
        assert abs(np.mean([float(r['delta']) for r in rows])-res['delta'])<1e-12
        reports.append(res)
    result={m:sum(r[m] for r in reports)/3 for m in METHODS+['delta']}
    for subset in ('nonempty','exclude_repeats'):
        result[subset+'_delta']=sum(r[subset]['delta'] for r in reports)/3
    return result|dict(n=sum(r['n'] for r in reports),frame_weighted_delta=sum(r['delta']*r['n'] for r in reports)/5283,groups=reports)
