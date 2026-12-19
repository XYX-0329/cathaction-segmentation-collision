"""Exercise both adapters with temporary records. Neither real labels nor training jobs are opened."""
import json
import csv
import tempfile
from pathlib import Path
import numpy as np
import sys
import evidence as ev
from detection_metrics import evaluate
from unittest.mock import patch
from zipfile import ZipFile
from dataset import VALID
sys.path.append(str(ev.P))
from scoring import compare,stats

def dump(path,r):
    path.write_text(json.dumps(r))
def check_seg(root):
    folder=root/'runs/fold_3';folder.mkdir(parents=True)
    (root/'checks').mkdir()
    dump(folder/'manifest.json',dict(held=3))
    (folder/'reads.jsonl').write_text(json.dumps(dict(held=3,group=3,stage='score',labels=True))+'\n')
    y=np.zeros((16,16),bool);y[6:8,1:10]=True
    m=np.stack([np.roll(y,i%2,axis=0) for i in range(13)])
    m[7:10]=m[0]
    good=compare(m,y)
    rs=[dict(group=3,index=i,series=3,duplicate=0,empty=0,**good) for i in range(862)]
    registry=[dict(group=3,series=3,foreground=int(y.sum()),pixel_sha256=str(i)) for i in range(862)]
    ev.table(folder/'scores.csv',rs);ev.table(root/'checks/pairs.csv',registry)
    for p in [folder/'scores.csv',root/'checks/pairs.csv']:
        p.write_text(p.read_text(encoding='utf-8-sig'))
    dump(folder/'done.json',stats(rs))
    summ,edits,raw=ev.segmentation(root,[3])
    assert len(raw)==862 and len(edits)==12 and len(summ)==13
    assert abs(summ[0]['dice']-good['base'])<1e-12
    rs[0]['dual2']=1.7
    ev.table(folder/'scores.csv',rs)
    p=folder/'scores.csv';p.write_text(p.read_text(encoding='utf-8-sig'))
    try:ev.segmentation(root,[3])
    except AssertionError:pass
    else:raise ValueError('Missing rejection of a corrupted pair')
def check_det(root):
    (root/'data').mkdir()
    with ZipFile(root/'data/collision_detection.zip','w'):pass
    groups={d:[d+str(i) for i in range(4)] for d in VALID}
    done={'sig':'fixture','result':{}}
    gt={}
    for domain,ids in groups.items():
        folder=root/'runs'/domain;folder.mkdir()
        gt.update({k:[i%2,.5,.5,.1,.1] for i,k in enumerate(ids)})
        chart={k:{} for k in ids}
        metrics={}
        for method in ['base','self1','self2','self3','dual1','dual2','dual3']:
            for i,k in enumerate(ids):
                choices=[[gt[k]+[.6]],[[0,.3,.3,.08,.08,.91]],[],[[0,.5,.5,.1,.1,.99]]]
                chart[k][method]=choices[i]
            metrics[method]=evaluate({k:[gt[k]] for k in ids},{k:chart[k][method] for k in ids},[0,1])
        dump(folder/'00000.json',dict(sig='fixture',predictions=chart))
        done['result'][domain]=dict(metrics=metrics,delta=0)
    dump(root/'runs/done.json',done)
    with patch('dataset.splits',return_value=(groups,gt)):
        scores,errors,curves=ev.detection(root)
    assert len(scores)==14 and len(curves)==12
    assert all([e[k]==1 for e in errors for k in ['hit','location','miss','class_error']])
    assert len(ev.rows(root/'det_pr50.csv'))==1212
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        r=Path(tmp)
        with patch.object(ev,'P',r),patch.object(ev,'T',r):
            check_seg(r);check_det(r)
        print('PASS | All frame and class metrics; invalid pairs rejected; 1,212 PR samples. No real inputs accessed.')

