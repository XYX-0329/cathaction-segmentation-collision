"""Build, validate and atomically publish snapshots independently of the two training jobs."""
import time, sys, os, fcntl, shutil, tempfile, traceback, logging, hashlib
from zipfile import ZipFile, ZIP_DEFLATED
from figures import *
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)
BASE=HERE/'output'
BASE.mkdir(exist_ok=True)
def status():
    return (tuple(valid_folds()),(P/'runs/done.json').is_file(),ready())
def build():
    folds,t1,t2=status()
    assert not t1 or folds==(1,2,3)
    assert not t2 or t1
    name='CATHACTION_双任务报告' if t2 else 'CATHACTION_阶段报告'
    tag='内部验证    /    两项完成' if t2 else f'阶段预览    /    分割 {len(folds)} 组已验收    ·    检测待验收'
    with tempfile.TemporaryDirectory(dir=HERE) as s:
        out=Path(s)
        figs=[('01_study_design',design(tag)),('02_cohort',cohort(tag)),('03_distribution',dataset_figure(tag,out)),('04_training',training(tag,out))]
        if folds:
            seg=segmentation(out,folds)
            figs.extend([('05_segmentation',seg_page(seg,tag)),('05b_diagnostics',diagnostics(seg,tag,out)),('06_sensitivity',robust(seg,tag,out)),('07_seg_cases',seg_cases(seg,tag))])
        if t2:
            det=detection(out)
            figs.extend([('08_detection',detection_page(det,tag)),('09_PR',pr_page(det,tag)),('10_detection_cases',det_error(det,tag))])
        figs.append(('11_protocol',plan(tag,len(folds),t2)))
        if drive():figs.append(('12_DRIVE',drive_page(out)))
        figs.append(('13_sources',sources(tag)))
        qa=[]
        with PdfPages(out/(name+'.pdf'),metadata={'Title':name,'Subject':'器械分割和尖端检测的双模型纠错实验','Author':'CATHACTION'}) as pdf:
            for i,(key,f) in enumerate(figs,1):
                qa.append(export(f,key,pdf,out,i))
        record={'time':time.strftime('%Y-%m-%d %H:%M:%S'),'folds':folds,'task1':t1,'task2':t2,'figures':qa,
                'sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()}}
        (out/'manifest.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
        with ZipFile(out/(name+'_图表.zip'),'w',ZIP_DEFLATED) as z:
            for p in sorted(out.iterdir()):
                if p.suffix not in ['.zip','.pdf']:z.write(p,p.name)
        with ZipFile(out/(name+'_图表.zip')) as z:assert z.testzip() is None
        for p in sorted(out.iterdir(),key=lambda p:p.name=='manifest.json'):p.replace(BASE/p.name)
        print(name,'pages:',len(figs),flush=True)

def main():
    if '--watch' not in sys.argv:build();return
    handle=(HERE/'watch.lock').open('a')
    try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:sys.exit('已有报告任务')
    last=None
    while True:
        if (HERE/'STOP').exists():return
        if (P/'runs/PAUSE').exists() or (T/'PAUSE').exists():
            time.sleep(90);continue
        signature=status()
        if signature!=last:
            if (BASE/'manifest.json').exists():
                r=read(BASE/'manifest.json')
                before=(tuple(r['folds']),r['task1'],r['task2'])
            else:before=None
            if before!=signature:build()
            last=signature
        (HERE/'watch.json').write_text(json.dumps({'time':time.strftime('%Y-%m-%d %H:%M:%S'),'pid':os.getpid(),'status':signature,'finished':signature[-1]}))
        if signature[-1]:return
        if (T/'runs/queue_errors.log').exists() and not signature[-1]:
            print('请核查队列状态，等待验收文件',flush=True)
        time.sleep(90)
if __name__=='__main__':
    try:main()
    except Exception:
        with (HERE/'report_errors.log').open('a') as err:traceback.print_exc(file=err)
        raise
