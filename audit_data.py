"""Verify the pinned public archive and inspect pixels in place, without extraction."""
from collections import Counter,defaultdict
from hashlib import sha256,file_digest
from io import BytesIO
from pathlib import Path
import csv, json, zipfile
from PIL import Image
from protocol import ROOT,C,ARCHIVE

def read(z,name):
    with Image.open(BytesIO(z.read(name))) as im:
        im.load()
        return im

def audit():
    with ARCHIVE.open('rb') as f:
        digest=file_digest(f,'sha256').hexdigest()
    if digest!=C['archive_sha256']:raise ValueError('Unexpected SHA-256')
    base='human_dataset_train/'
    dims=Counter(); modes=Counter(); values=Counter(); repeats=defaultdict(set)
    rows=[]; groups={}; series={}; nzero=0
    with zipfile.ZipFile(ARCHIVE) as z:
        names=[f.filename for f in z.infolist() if not f.is_dir()]
        assert len(names)==len(set(names))==10566
        ids=sorted(Path(s).stem for s in names if s.endswith('.jpg'))
        assert len(ids)==len(set(ids))==5283
        assert set(names)=={base+sub+key+ext for key in ids for sub,ext in [('img/','.jpg'),('mask/','_mask.png')]}
        for i,key in enumerate(ids,1):
            seq,frame=key.split('_img-')
            g=groups.setdefault(seq.split('_')[0],len(groups)+1)
            s=series.setdefault(seq,len(series)+1)
            a=read(z,base+'img/'+key+'.jpg')
            m=read(z,base+'mask/'+key+'_mask.png')
            assert a.size==m.size and m.mode=='L'
            dims[str(a.size)]+=1
            modes[a.mode]+=1
            hist=m.histogram()
            values.update({k:v for k,v in enumerate(hist) if v})
            empty=hist[0]==a.width*a.height
            nzero+=empty
            h=sha256(a.convert('L').tobytes()).hexdigest()
            repeats[h].add(g)
            rows.append([key,g,s,frame,h,hist[255]])
            if i%1000==0:print('checked',i,flush=True)
    assert set(values)=={0,255}
    report=dict(file=ARCHIVE.name,bytes=ARCHIVE.stat().st_size,sha256=digest,all_crc_verified=True,
        pairs=len(rows),dimensions=dims,channels=modes,mask_pixels=values,empty_masks=nzero,
        group_frames=Counter(r[1] for r in rows),sequences=len(series),
        group_sequences={g:len(set(r[2] for r in rows if r[1]==g)) for g in groups.values()},
        unique_grayscale_frames=len(repeats),cross_group_repeated_hashes=sum(len(v)>1 for v in repeats.values()),
        grouping='First filename token, a proxy, not confirmed patient identity. Sequence key precedes _img-.')
    out=ROOT/'checks'
    out.mkdir(exist_ok=True)
    with (out/'pairs.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['key','group','series','frame','pixel_sha256','foreground']);w.writerows(rows)
    (out/'dataset.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
if __name__=='__main__':audit()
