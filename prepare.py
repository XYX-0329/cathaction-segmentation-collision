"""Build a local indexed cache of raw pixels. No learned transforms."""
from pathlib import Path
from collections import Counter
import json, hashlib, os
from zipfile import ZipFile
import numpy as np
from protocol import ROOT,ARCHIVE,C
from data_io import records,frame

CACHE=ROOT/'data/cache'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def plan(rows):
    groups={k:[i for i,r in enumerate(rows) if int(r['group'])==k] for k in (1,2,3)}
    assert list(map(len,groups.values()))==[3094,1327,862]
    for col in ['series','pixel_sha256']:
        unique=[{rows[i][col] for i in ix} for ix in groups.values()]
        assert sum(map(len,unique))==len(set.union(*unique))
    for k,ix in groups.items():
        assert all(rows[i]['key'].split('_')[0]==rows[ix[0]]['key'].split('_')[0] for i in ix)
    assert len({r['key'].split('_')[0] for r in rows})==3
    return groups

def build():
    CACHE.mkdir(exist_ok=True)
    rows=records()
    groups=plan(rows)
    index=ROOT/'checks/pairs.csv'
    files={}
    with ZipFile(ARCHIVE) as z:
        for k,ids in groups.items():
            name=f'g{k}.npy'
            tmp=CACHE/(name+'.tmp')
            arr=np.lib.format.open_memmap(tmp,mode='w+',dtype='uint8',shape=(len(ids),2,512,512))
            for j,i in enumerate(ids):
                x,y=frame(z,rows[i]); arr[j,0]=x;arr[j,1]=y
            arr.flush()
            del arr
            files[name]=sha(tmp)
            tmp.replace(CACHE/name)
            print(k,len(ids),'cached',flush=True)
    manifest=dict(files=files,archive=C['archive_sha256'],index=sha(index),sizes=[len(ids) for ids in groups.values()])
    p=CACHE/'manifest.json'
    p.write_text(json.dumps(manifest,indent=2))
if __name__=='__main__':build()
