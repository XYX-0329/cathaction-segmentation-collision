import re
from collections import defaultdict

def build(rows):
    locs=defaultdict(list)
    keys=[]
    for i,r in enumerate(rows):
        m=re.fullmatch(r'(\d+)-(\d+)(?:_\d+)?',r['frame'])
        if not m:
            raise ValueError(r['frame'])
        key=(r['group'],r['series'],r['key'].split('_img-')[0],m[1],int(m[2]))
        locs[key].append(i)
        keys.append(key)
    for ids in locs.values():
        if len({rows[i]['pixel_sha256'] for i in ids})!=1:
            raise ValueError('一个帧号对应不同图像')
    pairs=[]
    for i,k in enumerate(keys):
        # Exact +/-1, no bridging missing frames or crossing clip boundaries.
        before=locs.get((*k[:-1],k[-1]-1),[i])[0]
        after=locs.get((*k[:-1],k[-1]+1),[i])[0]
        for j,offset in ((before,-1),(after,1)):
            assert i==j or (keys[j][:-1]==k[:-1] and keys[j][-1]==k[-1]+offset)
        pairs.append((before,i,after))
    return pairs,dict(rows=len(rows),timestamps=len(locs),series=len(set(x[1] for x in keys)),
                      repeated=len(rows)-len(locs),left_padded=sum(a==b for a,b,c in pairs),
                      right_padded=sum(b==c for a,b,c in pairs))
