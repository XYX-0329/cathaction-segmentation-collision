"""Observe one running task. No launch, changes to model, or automatic retry."""
import sys,time,fcntl,statistics,json
from pathlib import Path
from datetime import datetime,timedelta
H=Path(__file__).resolve().parent
R=H/'runs'
def events():
    lines=(R/'events.jsonl').read_bytes().splitlines(keepends=True)
    return [json.loads(x) for x in lines if x.endswith(b'\n')]
def watch(target=0,seconds=0):
    start=time.monotonic()
    with (R/'lock').open() as lock:
        while True:
            ee=events()
            last=ee[-1]
            running=True
            try:
                fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
                running=False
                fcntl.flock(lock,fcntl.LOCK_UN)
            except BlockingIOError:pass
            results=[e for e in ee if e['event']=='完成留出评估']
            train=[e for e in ee if e['event']=='训练中']
            stale=(datetime.now()-datetime.fromisoformat(last['time'])).total_seconds()
            if not running or stale>240 or len(results)>=target or time.monotonic()-start>=seconds or (R/'done.json').exists():break
            time.sleep(min(8,max(0,seconds+start-time.monotonic())))
    print('local',datetime.now().isoformat(timespec='seconds'),'active',running,'age_sec',int(stale),'evaluations',len(results))
    print(last)
    if train:
        t=train[-1]
        per=statistics.median([e['seconds_per_step'] for e in train[-10:]])
        print('training',t['global_step'],'/ 12800','median_s',round(per,3),'training_minutes_remaining_excl_inference',round((12800-t['global_step'])*per/60,1))
    if results:
        for item in results[-2:]:
            print(item['arm'],item['step'],'target group',item['target'],'dice',round(item['dice'],5),'P',item['precision'],'R',item['recall'],'empty',item['empty'])
    if (R/'errors.log').exists():print((R/'errors.log').read_text()[-800:])
if __name__=='__main__':watch(*map(int,sys.argv[1:]))
