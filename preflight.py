"""Use a temporary directory for a complete, short integration test."""
from tempfile import TemporaryDirectory
from pathlib import Path
import json
import numpy as np
import run
from protocol import ROOT,C
def main():
    import torch
    from model import make,objective,refine
    from scoring import compare
    run.torch=torch;run.make=make;run.objective=objective;run.refine=refine
    run.device='mps' if torch.backends.mps.is_available() else 'cpu'
    run.signature='disposable-test'
    data=run.records()
    full=run.plan(data)
    C.update(initial_steps=2,refine_steps=2,inference_batch=2)
    with TemporaryDirectory(dir=ROOT/'checks') as tmp:
        temp=Path(tmp);run.RUN=temp;run.ROOT=temp;run.PAUSE=temp/'PAUSE'
        run.groups={};run.rows=[]
        for k,ids in full.items():
            keep=[i for i in ids if int(data[i]['foreground'])>0][:3]
            run.groups[k]=list(range(len(run.rows),len(run.rows)+3))
            run.rows.extend(data[i] for i in keep)
            array=np.load(run.CACHE/f'g{k}.npy',mmap_mode='r')
            np.save(temp/f'g{k}.npy',array[[ids.index(i) for i in keep]])
        run.CACHE=temp
        run.fold(1)
        work=temp/'fold_1'
        assert json.loads((work/'done.json').read_text())['n']==3
        try:run.read_group(1,'inner_for_3')
        except RuntimeError:pass
        else:raise AssertionError('held group accessed')
        path=work/'initial.pt'
        ck=torch.load(path,map_location='cpu',weights_only=True)
        assert ck['step']==2
        run.train('initial','init',[2,3],C['seed']+110)
        assert compare(np.zeros((13,4,4),bool),np.zeros((4,4),bool))['base']==1
    (ROOT/'checks/preflight.json').write_text(json.dumps(dict(device=run.device,synthetic=False,temporary=True,fold_check=True,checkpoint_load=True,held_guard=True)))
    print('PASS | 短程检查完成，临时权重已移除。')
if __name__=='__main__':main()
