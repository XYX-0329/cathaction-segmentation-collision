"""Local, single-instance scheduler for two CATHACTION tasks. Never starts Task 1."""
import os,sys,json,time,traceback,subprocess
from source import ROOT,DATA,OUT,SIZE,ZIP,write,lock
T1=ROOT.parent/'runs'
def log(text):
    print(text,flush=True)
    write(ROOT/'QUEUE.md','# CATHACTION · 串行任务\n\n'+time.strftime('%Y-%m-%d %H:%M:%S')+'  ·  PID '+str(os.getpid())+'\n\n'+text+'\n\n[Task 1](../STATUS.md) · [下载](DOWNLOAD.md) · [Task 2](STATUS.md)\n')
def busy(path):
    try:lock(path).close()
    except BlockingIOError:return True
    return False
def ready():
    if not (T1/'done.json').is_file() or busy(T1/'lock'):return False
    done=json.loads((T1/'done.json').read_text())
    assert done['n']==5283 and len(done['groups'])==3
    for i,n in enumerate([3094,1327,862],1):
        d=T1/f'fold_{i}'
        record=json.loads((d/'done.json').read_text())
        assert record==done['groups'][i-1] and record['n']==n
        assert (d/'scores.csv').is_file() and (d/'manifest.json').is_file()
    return True
def run():
    if (OUT/'done.json').exists():log('Task 2 已完成，不重复执行。');return
    if (ROOT/'PAUSE').exists() or (T1/'PAUSE').exists():log('已暂停。');return
    child=None
    if not ZIP.exists() and not busy(OUT/'download.lock'):
        child=subprocess.Popen([sys.executable,'-u','download.py'],cwd=ROOT)
    log('正在执行 Task 2 隔离自检，正式训练尚未启动。')
    subprocess.run([sys.executable,'-u','test_pipeline.py'],cwd=ROOT,check=True)
    while True:
        if (ROOT/'PAUSE').exists() or (T1/'PAUSE').exists():log('检测到暂停标记，队列已退出，保留断点。');return
        phase='已完成' if ready() else '尚未完成'
        if phase!='已完成' and not busy(T1/'lock'):
            log('Task 1 未完成且训练锁已释放。已停止排队，需核对 Task 1 状态。');return
        partial=DATA/'collision_detection.zip.part'
        size=ZIP.stat().st_size if ZIP.exists() else (partial.stat().st_size if partial.exists() else 0)
        if not ZIP.exists() and not busy(OUT/'download.lock'):
            if child is not None and child.poll() is not None:
                raise RuntimeError('下载进程已停止，保留断点。请检查连接和下载状态。')
            if child is None:
                child=subprocess.Popen([sys.executable,'-u','download.py'],cwd=ROOT)
        if ZIP.exists() and not busy(OUT/'download.lock') and phase=='已完成':break
        log(f'Task 1 {phase}。Task 2 文件已到 {size:,} / {SIZE:,} 字节（{size/SIZE:.2%}）。等待两个条件满足，未占用 GPU。')
        time.sleep(45)
    log('Task 1 已完成。正在复核 Task 2 输入，随后训练。')
    subprocess.run([sys.executable,'-u','train.py'],cwd=ROOT,check=True)
    log('Task 2 完成，报告见 runs/REPORT.md。' if (OUT/'done.json').exists() else 'Task 2 已停止，请查看 STATUS.md。')
if __name__=='__main__':
    try:handle=lock(OUT/'queue.lock')
    except BlockingIOError:sys.exit('已有串行任务，不重复启动。')
    with handle:
        try:run()
        except Exception:
            with (OUT/'queue_errors.log').open('a') as f:traceback.print_exc(file=f)
            log('任务已停止，诊断记录见 runs/queue_errors.log。')
            raise
