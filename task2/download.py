"""Resumable single-stream download into this project only. No registration data stored."""
from source import ROOT,OUT,DATA,ZIP,URL,SIZE,SHA,lock,digest,write
import time,subprocess,shutil,zipfile,sys

def progress(msg):
    line=time.strftime('%Y-%m-%d %H:%M:%S')+' '+msg
    print(line,flush=True)
    write(ROOT/'DOWNLOAD.md','# Task 2 · 数据下载\n\n'+line+'\n')
def download():
    part=DATA/'collision_detection.zip.part'
    failures=0
    if not ZIP.exists():
        while True:
            if (ROOT/'PAUSE').exists() or (ROOT.parent/'runs/PAUSE').exists():sys.exit('暂停')
            offset=part.stat().st_size if part.exists() else 0
            if offset==SIZE:break
            if offset>SIZE or shutil.disk_usage(DATA).free<SIZE-offset+5_000_000_000:raise RuntimeError('文件长度异常或磁盘空间不足')
            progress(f'{offset:,} / {SIZE:,} 字节，{offset/SIZE:.2%}，支持断点续传')
            result=subprocess.run(['curl','--http1.1','--proto','=https','--proto-redir','=https','-fsSL','--connect-timeout','25','--speed-limit','2048','--speed-time','45','--max-time','180','-C','-','-o',str(part),URL],capture_output=True)
            cur=part.stat().st_size if part.exists() else 0
            if cur>offset:failures=0
            else:
                failures+=1
                progress(f'已下载 {cur:,} 字节，网络未推进，curl 代码 {result.returncode}，连续 {failures} 次')
                if failures>=40:raise ConnectionError('长时间无进展，已保留下载断点')
                time.sleep(min(15*failures,180))
    target=ZIP if ZIP.exists() else part
    progress('正在验证 SHA-256 和压缩包完整性')
    if target.stat().st_size!=SIZE or digest(target)!=SHA:raise ValueError('SHA-256 或大小不符，不启用数据')
    with zipfile.ZipFile(target) as z:
        if z.testzip() is not None:raise ValueError('CRC 失败')
    if target!=ZIP:part.replace(ZIP)
    progress('4,349,341,729 字节，SHA-256 和全部 ZIP 条目 CRC 校验通过。')
if __name__=='__main__':
    with lock(OUT/'download.lock'):download()
