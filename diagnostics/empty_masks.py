"""Count empty binary masks without reading any annotations or unverified batches."""
from pathlib import Path
import numpy as np
import json
root=Path(__file__).resolve().parents[1]
for k in [1,2,3]:
    path=root/'runs'/f'fold_{k}'
    files=sorted((path/'pred').glob('*.npy'))
    if not files: continue
    counts=np.zeros(13,dtype=np.int64)
    n=0
    for p in files:
        assert int(p.stem)==n
        a=np.load(p,allow_pickle=False)
        assert a.shape[1:]==(13,512,64) and a.dtype==np.uint8
        counts+=(a.max(axis=(2,3))==0).sum(0)
        n+=len(a)
    print(dict(fold=k,scored=(path/'done.json').exists(),n=n,empty=counts.tolist()),flush=True)
