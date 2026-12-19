"""Local checkpoint verification. Only public model weights are downloaded."""
import hashlib, subprocess, time, shutil
from pathlib import Path

HERE=Path(__file__).resolve().parent
W=HERE/'weights'
W.mkdir(exist_ok=True)
FILES={
 'segvit': ('ade_51.3.pth','11c980e810280f98951bf8a9001d0c3ad53a0679c91897bfd631f8dbc5a0a182',
            'https://huggingface.co/Akide/SegViTv1/resolve/main/ade_51.3.pth'),
 'segformer': ('mit_b0.bin','4af8348c2a802bf76115d34797ff5ce1d9f110bb8593c22d9b66d8bd7fa227fc',
               'https://huggingface.co/nvidia/mit-b0/resolve/main/pytorch_model.bin')}
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def _checkpoint(name,log,pause):
    if name=='unet':
        return None
    filename,digest,url=FILES[name]
    dest=W/filename
    if dest.exists():
        if sha(dest)!=digest:
            raise ValueError(f'权重校验失败 {dest}')
        return dest
    external=W/(filename+'.part')
    temp=W/(filename+'.resume')
    if external.exists() and not temp.exists():
        while time.time()-external.stat().st_mtime < 100:
            pause()
            size=external.stat().st_size
            if size>1_300_000_000 and sha(external)==digest:
                external.replace(dest)
                return dest
            log('等待预训练文件',model=name,MB=round(size/1e6,1))
            time.sleep(10)
        if sha(external)==digest:
            external.replace(dest)
            return dest
        shutil.copyfile(external,temp)
    for attempt in range(2):
        pause()
        if temp.exists() and sha(temp)==digest:
            temp.replace(dest)
            return dest
        log('续传官方权重',model=name,attempt=attempt+1)
        proc=subprocess.Popen(['curl','-q','-fsSL','--proto','=https','--proto-redir','=https',
               '--connect-timeout','20','--speed-limit','1024','--speed-time','60',
               '-C','-','-o',str(temp),url])
        try:
            while proc.poll() is None:
                pause()
                time.sleep(2)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
        if temp.exists() and sha(temp)==digest:
            temp.replace(dest)
            return dest
    raise RuntimeError(f'{name} 权重续传或校验失败，已保留临时文件')

# Only this exact scoring fix may reuse the original 800-step checkpoint.
SCORE_FIX_SHA='f800c822a82957ca7e8a2e4bbc42e66a8bb496d2e8f061ed5e185bfc133c122b'

# Download on the VS Code process lifetime, without a second training process.
# One future owns the .resume file and its single allowed retry.
_pending=None
def checkpoint(name,log,pause):
    global _pending
    if name=='segvit' and _pending is not None:
        while not _pending.done():
            pause()
            temp=W/(FILES[name][0]+'.resume')
            log('等待预训练权重',model=name,MB=round(temp.stat().st_size/1e6,1) if temp.exists() else 0)
            time.sleep(10)
        return _pending.result()
    path=_checkpoint(name,log,pause)
    if name=='segformer' and _pending is None and not (W/FILES['segvit'][0]).exists():
        from concurrent.futures import ThreadPoolExecutor
        import datetime
        def record(event,**kw):
            with (HERE/'runs'/'download.log').open('a') as out:
                print(datetime.datetime.now().isoformat(timespec='seconds'),event,kw,file=out)
        def fetch():
            try:
                weight=_checkpoint('segvit',record,pause)
                record('SegViT SHA-256 校验通过',size=weight.stat().st_size)
                return weight
            except Exception as e:
                record('未完成',reason=str(e))
                raise
        pool=ThreadPoolExecutor(max_workers=1)
        _pending=pool.submit(fetch)
        pool.shutdown(wait=False)
    return path
