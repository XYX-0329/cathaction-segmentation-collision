"""MPS integration check. A synthetic outer group and two tiny development subsets."""
from pathlib import Path
import tempfile,sys,traceback,json
import numpy as np
from experiment_sf import e,V,fold,configure
def smoke():
    import torch,hybrid
    assert torch.backends.mps.is_available()
    configure(True)
    e.signature='smoke-only'
    e.C.update(initial_steps=3,refine_steps=2,inference_batch=2)
    with tempfile.TemporaryDirectory(dir=V) as d:
        temp=Path(d)
        e.ROOT=e.RUN=temp
        e.rows=[];e.groups={}
        for k in [1,2,3]:
            if k==1:
                arr=np.zeros((2,2,512,512),np.uint8)
                arr[:,0]=155;arr[0,0,35:407,241:246]=52;arr[0,1,35:407,241:246]=255
            else:
                src=np.load(e.CACHE/f'g{k}.npy',mmap_mode='r')
                arr=src[[i for i in range(30) if src[i,1].any()][:3]]
                assert len(arr)==3
            np.save(temp/f'g{k}.npy',arr)
            e.groups[k]=[]
            for i in range(len(arr)):
                e.groups[k].append(len(e.rows))
                e.rows.append(dict(group=k,series=k,pixel_sha256=f'{k}_{i}',foreground=int(np.count_nonzero(arr[i,1]))))
        e.CACHE=temp
        fold(1)
        w=temp/'fold_1'
        results=json.loads((w/'done.json').read_text())
        assert results['n']==2 and 'dual_minus_base' in results
        seed=e.C['seed']+110
        m=e.train('initial','init',[2,3],seed)
        start=e.make('init',seed,'cpu')
        diff=[(m['A'].stages[j].blocks[0].q.weight.detach().cpu()-start['A'].stages[j].blocks[0].q.weight).abs().max().item() for j in range(4)]
        assert min(diff)>0 and not torch.equal(m['A'].decode[-1].weight.detach().cpu(),start['A'].decode[-1].weight)
        count=sum(p.numel() for p in m.parameters())
        assert 3_500_000<count<4_000_000
        try:e.read_group(1,'initial')
        except RuntimeError:pass
        else:raise AssertionError('holdout guard')
        try:e.read_group(1,'validation',True)
        except RuntimeError:pass
        else:raise AssertionError('holdout label guard')
        for name in ['dual','self']:
            state=torch.load(w/(name+'.pt'),map_location='cpu',weights_only=True)
            s=e.make(name,state['meta']['seed'],'cpu').state_dict()
            for prefix in (['B','R'] if name=='dual' else ['R']):
                assert not torch.equal(s[prefix+'.out.2.weight'],state['net'][prefix+'.out.2.weight'])
        with torch.inference_mode():
            full=hybrid.features(torch.rand(4,1,512,512,device='mps'))
            p=m['A'](full).sigmoid()
            assert p.shape==(4,1,512,512) and torch.isfinite(p).all()
        return dict(device='mps',development_groups=[2,3],outer='synthetic only',stage_q_changes=diff,params=count,full_resolution=True,
                    updates=['R_self','R_dual','B','A'],checkpoint=True,holdout_guard=True,
                    sources={n:e.sha(V/n) for n in ('network.py','experiment_sf.py','smoke.py','../v2/hybrid.py','../v2/experiment.py')})
if __name__=='__main__':
    result=smoke()
    e.save(V/'smoke.json',result)
    print('SegFormer 自检通过',result)

