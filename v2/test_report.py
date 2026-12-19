"""Exercise V2 reporting in a disposable sandbox with existing V1 rows as stubs."""
from pathlib import Path
import json, tempfile,shutil
import report_v2 as r
from statistics import mean
from collections import Counter
from types import SimpleNamespace
import logging
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)
V=r.V
P=V.parent
with tempfile.TemporaryDirectory(dir=V) as t:
    temp=Path(t)
    r.V=temp/'test'
    root=r.V/'runs';root.mkdir(parents=True)
    (temp/'checks').symlink_to(P/'checks',target_is_directory=True)
    (temp/'data').symlink_to(P/'data',target_is_directory=True)
    shutil.copyfile(P/'runs/events.jsonl',root/'events.jsonl')
    for i in (1,2):
        test=root/f'fold_{i}';test.mkdir()
        src=P/'runs'/test.name
        for f in ('manifest.json','scores.csv','reads.jsonl'):
            shutil.copyfile(src/f,test/f)
        (test/'pred').symlink_to(src/'pred',target_is_directory=True)
        done=r.read(src/'done.json')
        done['cnn']=done['base']
        (test/'done.json').write_text(json.dumps(done))
        truth=[int(a['foreground']) for a in r.rows(P/'checks/pairs.csv') if int(a['group'])==i]
        out=[]
        for j,a in enumerate(r.rows(src/'scores.csv')):
            flags={m+'_max':int(truth[j]-int(a[m+'_fn'])+int(a[m+'_fp'])>0) for m in ('base','self2','dual2')}
            out.append(dict(index=j,cnn=a['base'],tp=truth[j]-int(a['base_fn']),fp=a['base_fp'],fn=a['base_fn'],cnn_max=flags['base_max'],**flags))
        r.table(test/'control.csv',out)
    r.build()
    audit=r.read(r.V/'output/audit.json')
    assert len(audit['layout'])==7 and audit['folds']==[1,2]
    print(audit)
    assert not any(a['issues'] for a in audit['layout'])
print('Temporary test files removed')

