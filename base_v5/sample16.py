"""Fixed sample selection before fitting. Training archive only."""
from pathlib import Path
import sys,json,hashlib,collections,csv
import numpy as np
from zipfile import ZipFile
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from data_io import frame,records,ARCHIVE
from base_v3.transfer import sha,FILES
R=HERE/'runs'/'overfit16'
SEED=20261219
def load16():
    manifest=json.loads((ROOT/'data/cache/manifest.json').read_text())
    assert sha(ROOT/'checks/pairs.csv')==manifest['index']
    data=[a for a in records() if a['group'] in ('2','3')]
    freq=collections.Counter(a['pixel_sha256'] for a in data)
    selected=[]
    rng=np.random.default_rng(SEED)
    for group in ['2','3']:
        byseries=collections.defaultdict(list)
        for row in data:
            if row['group']==group and int(row['foreground'])>0 and freq[row['pixel_sha256']]==1:
                byseries[int(row['series'])].append(row)
        for number in sorted(rng.choice(sorted(byseries),8,replace=False)):
            part=byseries[int(number)]
            selected.append(part[int(rng.integers(len(part)))])
    assert len(set(x['series'] for x in selected))==len(set(x['pixel_sha256'] for x in selected))==16
    images=[];masks=[]
    with ZipFile(ARCHIVE) as z:
        for item in selected:
            im,mask=frame(z,item)
            assert np.array_equal(np.unique(mask),[0,255])
            item['mask_sha256']=hashlib.sha256(mask.tobytes()).hexdigest()
            images.append(im);masks.append(mask>0)
    return selected, np.stack(images), np.stack(masks)
if __name__=='__main__':
    rows,x,y=load16()
    print(x.shape,y.shape,[(r['group'],r['series'],r['foreground']) for r in rows])
