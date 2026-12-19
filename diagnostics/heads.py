"""Inspect CPU float32 output heads in project checkpoints. No pickle execution."""
import numpy as np,zipfile,pickletools,json
from pathlib import Path
here=Path(__file__).resolve().parent
r={}
for k in (1,2,3):
 for path in sorted((here.parent/'runs'/f'fold_{k}').glob('*.pt')):
    with zipfile.ZipFile(path) as z:
        base=path.name+'/'
        assert z.read(base+'byteorder')==b'little'
        ops=list(pickletools.genops(z.read(base+'data.pkl')))
        tensors={}
        for i,(op,v,p) in enumerate(ops):
            if v in ('A.out.weight','A.out.bias','R.out.weight','R.out.bias'):
                key=ops[i+7][1]
                assert key.isdecimal() and ops[i+14][1]==0
                tensors[v]=np.frombuffer(z.read(base+'data/'+key),'<f4')
        for prefix,n,c in [('A',1,16),('R',2,8)]:
            if prefix+'.out.weight' not in tensors:continue
            weights=tensors[prefix+'.out.weight'].reshape(n,c)
            for j,(w,b) in enumerate(zip(weights,tensors[prefix+'.out.bias'])):
                row=dict(w=w.tolist(),bias=float(b),positive=int((w>0).sum()),ceiling=float(1/(1+np.exp(-b))) if max(w)<=0 else None)
                key=str(k)+'/'+path.stem+'/'+prefix+str(j)
                r[key]=row
                print(key,'positive',row['positive'],'max_weight',round(float(w.max()),4),'bias',round(float(b),4),'ceiling',row['ceiling'])
(here/'heads.json').write_text(json.dumps(r,indent=2)+'\n')

