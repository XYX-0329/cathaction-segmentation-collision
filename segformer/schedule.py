"""Wait for V2, use download gaps, give Task 2 priority. Single SegFormer worker."""
from pathlib import Path
import time,os,json,sys,fcntl,subprocess,traceback,hashlib
V=Path(__file__).resolve().parent
P=V.parent
T=P/'task2'
R=V/'runs'
R.mkdir(exist_ok=True)
def log(s):
    t=time.strftime('%Y-%m-%d %H:%M:%S')
    print(t,s,flush=True)
    tmp=V/'QUEUE.tmp'
    tmp.write_text(f'# SegFormer · 本机队列\n\n{t} · PID {os.getpid()}\n\n{s}\n\n[运行进度](STATUS.md) · [设计](README.md)\n')
    tmp.replace(V/'QUEUE.md')
def paused():
    return any(p.exists() for p in [P/'runs/PAUSE',P/'v2/PAUSE',P/'v2/runs/PAUSE',T/'PAUSE',R/'PAUSE',V/'PAUSE'])
def busy(path):
    if not path.exists():return False
    with path.open('rb') as f:
        try:fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
        except BlockingIOError:return True
    return False
def call(file):
    return subprocess.call([sys.executable,'-u',str(V/file)],cwd=V)
def smoke_valid():
    if not (V/'smoke.json').exists():return False
    r=json.loads((V/'smoke.json').read_text())
    return all(hashlib.sha256((V/n).read_bytes()).hexdigest()==r['sources'][n] for n in ['network.py','experiment_sf.py','smoke.py','../v2/hybrid.py','../v2/experiment.py'])
def main():
    if paused():log('已暂停');return
    if not smoke_valid():
        log('在临时目录自检，正式训练尚未启动。')
        if call('smoke.py') or not smoke_valid():raise RuntimeError('自检未通过')
    while not paused():
        if (R/'done.json').exists():
            if call('compare.py'):raise RuntimeError('报告未生成')
            log('SegFormer 三折完成，见 [报告](output/SegFormer.pdf)。');return
        if not (P/'v2/runs/done.json').exists():
            if not busy(P/'v2/runs/queue.lock'):raise RuntimeError('V2 尚未完成且已退出')
            log('自检通过。等待 V2 三折完成，未启动 SegFormer 正式训练。')
        elif busy(P/'v2/runs/queue.lock') or busy(P/'v2/runs/lock') or busy(P/'runs/lock') or busy(T/'runs/train.lock'):
            log('等待现有训练释放设备。')
        elif not (T/'runs/done.json').exists() and ((T/'data/collision_detection.zip').exists() or
              ((T/'data/collision_detection.zip.part').exists() and (T/'data/collision_detection.zip.part').stat().st_size>=4_200_000_000)):
            if not busy(T/'runs/queue.lock'):raise RuntimeError('请检查 Task 2 队列')
            log('优先运行 Task 2，SegFormer 等待中。')
        else:
            record=json.loads((P/'v2/runs/done.json').read_text())
            assert record['n']==5283 and len(record['groups'])==3
            log('SegFormer 运行中。每折验收后生成对照报告。')
            rc=call('experiment_sf.py')
            if paused():break
            if rc==76:
                if call('compare.py'):raise RuntimeError('阶段报告未生成')
                continue
            if rc not in (0,75):raise RuntimeError(f'SegFormer 异常退出 {rc}')
            if rc==0:
                if (R/'done.json').exists():continue
                log('SegFormer 已停止。');return
        time.sleep(45)
    log('已暂停，保留断点。')
if __name__=='__main__':
    with (R/'queue.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:sys.exit('已有 SegFormer 队列')
        with (R/'queue.log').open('a',buffering=1) as f:
            os.dup2(f.fileno(),1);os.dup2(f.fileno(),2)
            try:main()
            except Exception:
                traceback.print_exc()
                log('队列已停，请核查 runs/queue.log。')
                raise

