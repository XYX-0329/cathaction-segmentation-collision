"""Exercise SegFormer reporting in a disposable sandbox with existing V1 rows as stubs."""
from pathlib import Path
import json, tempfile,shutil
import compare as r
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
        shutil.copyfile(src/'done.json',test/'done.json')
    (temp/'v2').symlink_to(r.V,target_is_directory=True)
    r.build()
    assert float(r.rows(r.V/'output/paired_groups.csv')[-1]['gain_diff'])==0
    audit=r.read(r.V/'output/audit.json')
    assert len(audit['layout'])==7 and audit['folds']==[1,2]
    print(audit)
    assert not any(a['issues'] for a in audit['layout'])
print('Temporary test files removed')

