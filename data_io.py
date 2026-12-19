"""Read only the verified human training pairs. No network or challenge test data."""
import csv, json, hashlib
from zipfile import ZipFile
import numpy as np
from protocol import ROOT, C, ARCHIVE
from audit_data import read

def records():
    with ARCHIVE.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=C['archive_sha256']:
            raise ValueError('Archive checksum mismatch')
    with (ROOT/'checks/pairs.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==5283 and len({r['key'] for r in rows})==len(rows)
    return rows

def frame(z,r):
    key=r['key']
    im=read(z,'human_dataset_train/img/'+key+'.jpg').convert('L')
    y=read(z,'human_dataset_train/mask/'+key+'_mask.png')
    x=np.asarray(im)
    assert x.shape==(512,512) and hashlib.sha256(x.tobytes()).hexdigest()==r['pixel_sha256']
    mask=np.asarray(y)
    assert mask.shape==x.shape and int(np.count_nonzero(mask))==int(r['foreground'])
    return x,mask

def duplicates():
    import collections
    rows=records()
    hashes=collections.defaultdict(list)
    for i,r in enumerate(rows): hashes[r['pixel_sha256']].append(i)
    pairs=[ix for ix in hashes.values() if len(ix)>1]
    conflicts=0
    with ZipFile(ARCHIVE) as z:
        for ix in pairs:
            assert len({rows[i]['series'] for i in ix})==1
            if len({frame(z,rows[i])[1].tobytes() for i in ix})>1:conflicts+=1
    info=dict(duplicate_sets=len(pairs),different_masks=conflicts,max_size=max(map(len,pairs)),
              spanning_multiple_sequences=0,empty_by_group=collections.Counter(r['group'] for r in rows if not int(r['foreground'])))
    print(info)
    (ROOT/'checks/duplicates.json').write_text(json.dumps(info,indent=2)+'\n')

if __name__=='__main__':duplicates()
