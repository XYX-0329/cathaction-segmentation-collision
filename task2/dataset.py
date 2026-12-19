"""Official CathAction YOLO archive, split by source videos and input fingerprints."""
import io, json, re, zipfile, hashlib
from collections import Counter
import numpy as np
from PIL import Image
from source import DATA,OUT,ROOT,ZIP,SHA,SIZE,save,digest
C=json.loads((ROOT/'config.json').read_text())
BASE='collision_detection/'
VALID=['valid_phantom','valid_animal']

def video(key):
    m=re.fullmatch(r'video_(\d+)(_animal)?_(\d+)',key)
    if not m:raise ValueError(key)
    return key.rsplit('_',1)[0]
def annotation(text):
    parts=text.split()
    if len(parts)!=5:raise ValueError('Expected one YOLO box')
    c,x,y,w,h=map(float,parts)
    if c not in (0,1) or not(0<=x<1 and 0<=y<1 and 0<w<=1 and 0<h<=1):raise ValueError(text)
    return [int(c),x,y,w,h]
def splits(z):
    items={}
    for name,n in zip(['train_phantom']+VALID,[35788,11024,398]):
        lines=z.read(BASE+name+'.txt').decode('utf-8-sig').splitlines()
        assert all(v.startswith('labels/') and v.endswith('.txt') for v in lines)
        items[name]=sorted(v[7:-4] for v in lines)
        assert len(set(items[name]))==len(lines)==n
    all_ids=set.union(*(set(v) for v in items.values()))
    assert len(all_ids)==46506
    assert len(set(items['train_phantom'])&set(items['valid_phantom']))==704
    assert not set(items['valid_phantom'])&set(items['valid_animal'])
    valid_src={video(k) for n in VALID for k in items[n]}
    result={'base':[],'review':[],**{n:items[n] for n in VALID}}
    for key in items['train_phantom']:
        if video(key) in valid_src: continue
        group='review' if int(video(key).split('_')[1])%4==0 else 'base'
        result[group].append(key)
    assert len(result['base'])+len(result['review'])==35079
    assert sum(len({video(k) for k in v}) for v in result.values())==len({video(k) for k in all_ids})
    assert len(set(z.namelist()))==len(z.namelist())
    for key in all_ids:z.getinfo(BASE+'images/'+key+'.jpg')
    targets={k:annotation(z.read(BASE+'labels/'+k+'.txt').decode()) for k in sorted(all_ids)}
    return result,targets

def details(groups,targets):
    return {name:{'frames':len(v),'videos':len(set(map(video,v))),'classes':dict(Counter(targets[k][0] for k in v))} for name,v in groups.items()}
def load_img(z,key):
    with Image.open(io.BytesIO(z.read(BASE+'images/'+key+'.jpg'))) as img:
        return np.asarray(img.convert('L').resize((C['size'],)*2,Image.Resampling.BILINEAR))
def prepare():
    if ZIP.stat().st_size!=SIZE or digest(ZIP)!=SHA:raise ValueError('archive signature')
    with zipfile.ZipFile(ZIP) as z:
        groups,targets=splits(z)
        keys=sorted(set.union(*(set(x) for x in groups.values())))
        index={k:i for i,k in enumerate(keys)}
        path=DATA/'frames.npy'
        marker=DATA/'cache.json'
        fingerprint=hashlib.sha256(('\n'.join(keys)+SHA+str(C['size'])+digest(ROOT/'dataset.py')).encode()).hexdigest()
        if marker.exists() and path.exists():
            old=json.loads(marker.read_text())
            if old['id']==fingerprint and old['sha']==digest(path):
                return np.load(path,mmap_mode='r'),index,old['groups'],targets
        tmp=DATA/'frames.tmp'
        array=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.uint8,shape=(len(keys),C['size'],C['size']))
        hashes={}
        for i,k in enumerate(keys):
            if i%500==0:
                if (ROOT/'PAUSE').exists() or (ROOT.parent/'runs/PAUSE').exists():raise SystemExit('暂停预处理')
                print('解码',i,len(keys),flush=True)
            array[i]=load_img(z,k)
            hashes[k]=hashlib.sha256(array[i].tobytes()).hexdigest()
        array.flush();del array
        tmp.replace(path)
        original=details(groups,targets)
        seen={hashes[k] for name in VALID for k in groups[name]}
        for name in ('review','base'):
            groups[name]=[k for k in groups[name] if hashes[k] not in seen]
            seen.update(hashes[k] for k in groups[name])
            assert set(targets[k][0] for k in groups[name])=={0,1}
        for name in ['base','review']:
            others=set(groups)-{name}
            assert not {hashes[k] for k in groups[name]}&{hashes[k] for n in others for k in groups[n]}
        summary={'official_overlap':704,'excluded_video0':709,'before_hash_filter':original,'used':details(groups,targets),
                 'unique_inputs':{n:len({hashes[k] for k in v}) for n,v in groups.items()}}
        save(OUT/'audit.json',summary)
        save(marker,{'id':fingerprint,'sha':digest(path),'groups':groups})
        return np.load(path,mmap_mode='r'),index,groups,targets

def target(box):
    n=C['size']//C['stride']
    y=np.zeros((2,5,n,n),dtype=np.float32)
    c,x,t,w,h=box
    u,v=min(n-1,int(x*n)),min(n-1,int(t*n))
    radius=max(1,min(4,int(min(w,h)*n/2)))
    yy,xx=np.ogrid[max(v-3*radius,0):min(v+3*radius+1,n),max(u-3*radius,0):min(u+3*radius+1,n)]
    y[c,0,yy,xx]=np.exp(-((yy-v)**2+(xx-u)**2)/(2*radius**2))
    y[c,1:,v,u]=[x*n-u,t*n-v,w,h]
    return y

def sample(data,stage,step):
    frames,index,groups,targets=data
    pool=groups['base' if stage=='base' else 'review']
    rng=np.random.default_rng(C['seed']+step+(100000 if stage=='base' else 0))
    images=[];gt=[]
    for j in rng.integers(0,len(pool),size=C['batch']):
        key=pool[j];im=frames[index[key]]
        c,x,y,w,h=targets[key]
        if rng.integers(2):im=im[:,::-1];x=min(1-x,1-1e-7)
        if rng.integers(2):im=im[::-1];y=min(1-y,1-1e-7)
        images.append(im);gt.append(target([c,x,y,w,h]))
    return np.stack(images)[:,None].astype('f')/255,np.stack(gt)
