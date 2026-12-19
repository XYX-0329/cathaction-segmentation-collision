"""Audit split, access log, packed masks and CSVs after evaluation without importing torch."""
from protocol5 import *
import statistics
def check():
    by,hold,meta=inputs()
    cfgs={a:split(by,hold,a) for a in ARMS}
    for a,c in cfgs.items():
        dst=R/a
        if not (dst/'config.json').exists():continue
        config=read(dst/'config.json')
        assert all(config[k]==v for k,v in c.items())
        assert all(sha(P/k)==v for k,v in config['code'].items())
        if (dst/'done.json').exists():
            done=read(dst/'done.json')
            assert done['checkpoint']==sha(dst/'latest.pt') and done['config']==sha(dst/'config.json')
            assert all(sha(dst/k)==v for k,v in done['files'].items())
    observed=set()
    for line in (R/'reads.jsonl').read_bytes().splitlines(keepends=True):
        if not line.endswith(b'\n'):continue
        rec=json.loads(line)
        arm,g,s,stage=[rec[k] for k in ('arm','group','step','stage')]
        c=cfgs[arm]
        assert not rec['external_test'] and g in GROUPS and rec['labels']==(stage!='predict')
        if stage=='train':
            assert g==c['source'] and rec['indices']==c['training']
        else:
            assert stage in ('predict','score') and s in CHECKS and rec['indices']==c['eval_sets'][str(g)]
            if stage=='score':assert (arm,g,s,'predict') in observed
        observed.add((arm,g,s,stage))
    total=0
    all_scores={}
    for p in sorted(R.glob('v5?_g?/step_*/metrics.json')):
        a=read(p)
        arm=a['arm'];g=a['target'];s=a['step'];c=cfgs[arm]
        assert (arm,g,s,'score') in observed and any(x[0]==arm and x[-1]=='train' for x in observed)
        assert a['source']==c['source'] and p.parent==R/arm/f'step_{s:04d}_g{g}'
        assert sha(p.parent/'frames.csv')==a['csv_sha'] and sha(p.parent/'masks.npy')==a['mask_sha']
        frames=rows(p.parent/'frames.csv')
        ix=c['eval_sets'][str(g)]
        assert len(frames)==len(ix)==a['n']
        m=np.load(p.parent/'masks.npy',mmap_mode='r',allow_pickle=False)
        cached=np.load(CACHE/f'g{g}.npy',mmap_mode='r',allow_pickle=False)
        hits=[];extra=[];miss=[];ds=[]
        for j in range(0,len(ix),16):
            pred=np.unpackbits(m[j:j+16],axis=2).astype(bool)
            truth=cached[ix[j:j+16],1]>0
            for src,values in ((pred&truth,hits),(pred&~truth,extra),(~pred&truth,miss)):
                values.extend(np.count_nonzero(src,axis=(1,2)).tolist())
        for i,r,t,f,n in zip(ix,frames,hits,extra,miss,strict=True):
            z=by[g][i]
            assert r['key']==z['key'] and r['series']==z['series']
            assert [int(r[k]) for k in ('tp','fp','fn','pos','fg')]==[t,f,n,t+f,t+n]
            assert int(z['foreground'])==t+n
            d=2*t/(2*t+f+n) if t+f+n else 1.
            assert abs(float(r['dice'])-d)<1e-12
            ds.append(d)
        assert abs(statistics.mean(ds)-a['dice'])<1e-12
        assert [a[k] for k in ('tp','fp','fn')]==list(map(sum,(hits,extra,miss)))
        assert a['empty']==sum(not (h+f) for h,f in zip(hits,extra))
        assert a['precision']==(sum(hits)/(sum(hits)+sum(extra)) if sum(hits)+sum(extra) else None)
        assert a['recall']==sum(hits)/(sum(hits)+sum(miss))
        all_scores[arm,g,s]=a['dice']
        total+=len(ix)
    out=dict(time=stamp(),evaluations=len(all_scores),frame_records=total,complete=(R/'done.json').exists())
    if out['complete']:
        summary=read(R/'done.json')
        assert total==10708 and len(all_scores)==24
        for label,prefix,same in [('v52','v52',False),('v53_same','v53',True),('v53_cross','v53',False)]:
            val=statistics.mean(all_scores[f'{prefix}_g{g if same else 5-g}',g,STEPS] for g in GROUPS)
            assert abs(val-summary[label])<1e-12
    save(H/'verified.json',out)
    print(out)
if __name__=='__main__':check()
