from pathlib import Path
import hashlib, os, json, fcntl, time, subprocess
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
OUT=ROOT/'runs'
DATA.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)
ZIP=DATA/'collision_detection.zip'
URL='https://huggingface.co/datasets/airvlab/CathAction/resolve/main/collision_detection.zip'
SIZE=4349341729
SHA='e8f89936903ba0efef72c23c9bcb2322ac89999a338a5dd9d9042bf5fcdedb77'
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(path,text):
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(text,encoding='utf-8')
    temp.replace(path)
def save(path,obj):
    write(path,json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def lock(path):
    handle=path.open('a')
    fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return handle
def fetch(lo,hi,path):
    length=hi-lo+1
    cmd=['curl','--http1.1','--proto','=https','--proto-redir','=https','-fsSL','--connect-timeout','18',
        '--max-time','180','--speed-limit','2048','--speed-time','35','--range',f'{lo}-{hi}',
        '--max-filesize',str(length),'-o',str(path),'-w','%{http_code}',URL]
    r=subprocess.run(cmd,capture_output=True,text=True)
    if r.returncode or r.stdout!='206' or path.stat().st_size!=length:
        raise IOError(f'curl {r.returncode}, HTTP {r.stdout}, {path.stat().st_size if path.exists() else 0}/{length}')
