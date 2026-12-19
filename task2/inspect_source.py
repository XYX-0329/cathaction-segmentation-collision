from source import *
from zipfile import ZipFile
from collections import Counter
if __name__=='__main__':
    n=24*1024*1024
    path=DATA/'sample.end'
    for t in range(5):
        if path.exists() and path.stat().st_size==n:break
        try:fetch(SIZE-n,SIZE-1,path);break
        except OSError as e: print(e,flush=True)
    sparse=DATA/'tail_index.tmp'
    with sparse.open('wb') as f:
        f.seek(SIZE-n);f.write(path.read_bytes())
    try:
        with ZipFile(sparse) as z:
            print(Counter('/'.join(x.split('/')[:2]) for x in z.namelist()).most_common(9))
            for name in z.namelist():
                if name.count('/')==1 and not name.endswith('/'):
                    print(name,z.getinfo(name).header_offset,z.read(name)[:215])
            for k in ['images','labels']:
                items=[x for x in z.namelist() if '/'+k+'/' in x and not x.endswith('/')]
                print(len(items),items[:2],items[-2:],z.getinfo(items[0]).header_offset)
                if k=='labels':
                    print([(x,z.read(x)[:120]) for x in items[::12500]])
    finally:sparse.unlink()
