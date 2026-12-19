"""Read-only Task 1 score audit, started only after all 3 folds finish."""
import csv,json
from pathlib import Path
from statistics import mean
from source import ROOT,OUT,write
import numpy as np
from PIL import Image
from PIL.ImageDraw import Draw
P=ROOT.parent

def validate_row(row):
    scores={}
    for key in ['base','self2','dual2']:
        scores[key]=float(row[key])
        assert 0<=scores[key]<=1
    assert abs(scores['dual2']-scores['self2']-float(row['delta']))<1e-10
    for method in ('self','dual','shift','add'):
        for round_no in range(1,4):
            old='base' if round_no==1 else method+str(round_no-1)
            new=method+str(round_no)
            a,b,c,d=[int(row[new+'_'+key]) for key in ('recovered','new_fp','lost','removed_fp')]
            assert min(a,b,c,d)>=0
            assert int(row[old+'_fp'])-int(row[new+'_fp'])==d-b
            assert int(row[old+'_fn'])-int(row[new+'_fn'])==a-c

def example(row,destination):
    k=int(row['group']);i=int(row['index'])
    x,y=np.load(P/f'data/cache/g{k}.npy',mmap_mode='r')[i]
    masks=np.load(P/f'runs/fold_{k}/pred/{i//4*4:05d}.npy',allow_pickle=False)
    base,solo,dual=np.unpackbits(masks[i%4,[0,2,5]],axis=-1).astype(bool)
    gt=y>0
    sheet=Image.new('RGB',(4*512,550),'#102c3d')
    draw=Draw(sheet)
    for j,(name,m) in enumerate(zip(['GT','base','self2','dual2'],[gt,base,solo,dual])):
        pix=np.repeat(x[:,:,None],3,axis=2)
        pix[m & gt]=[37,231,169];pix[m & ~gt]=[255,128,62];pix[~m & gt]=[80,169,255]
        if j:
            den=int(m.sum()+gt.sum())
            dice=2*(m & gt).sum()/den if den else 1
            assert abs(float(row[name])-dice)<1e-10
        sheet.paste(Image.fromarray(pix),(512*j,38))
        draw.text((512*j+12,12),name+(f'  Dice {dice:.4f}' if j else ''),fill='white')
    sheet.save(destination)
def combine():
    done=json.loads((P/'runs/done.json').read_text())
    lines=['# CATHACTION 双模型实验汇总','',
           '两项任务都把第 2 轮双模型与自主修正作为主比较。任务 1 按器械像素算 Dice，任务 2 按尖端框与类别算 mAP，两个指标分别解释。','',
           '## 任务 1　人体训练子集分割','',
           '|留出前缀组|帧数|初始|自主第 2 轮|双模型第 2 轮|差值|','|---|---:|---:|---:|---:|---:|']
    rows=[];deltas=[]
    for group,n in enumerate([3094,1327,862],1):
        with (P/f'runs/fold_{group}/scores.csv').open() as f:part=list(csv.DictReader(f))
        assert len(part)==n and [int(x['index']) for x in part]==list(range(n))
        for r in part:
            assert int(r['group'])==group
            validate_row(r)
        summary=[mean(float(r[k]) for r in part) for k in ('base','self2','dual2','delta')]
        rows.extend(part);deltas.append(summary[-1])
        lines.append(f'|{group}|{n}|'+ '|'.join(f'{s:.5f}' for s in summary)+'|')
    assert len(rows)==done['n']==5283 and abs(done['delta']-mean(deltas))<1e-10
    lines.extend(['',f"三组等权 Dice 差值为 {done['delta']:+.5f}。逐帧等权为 {done['frame_weighted_delta']:+.5f}。剔除空掩膜后为 {done['nonempty_delta']:+.5f}，剔除重复帧后为 {done['exclude_repeats_delta']:+.5f}。",'',
                  '文件名前缀未经患者身份核实。相邻帧相关，仅作描述性比较。以下在非空且非重复帧中选择最大正差和最大负差。绿色表示重合，橙色表示误检，蓝色表示漏检。',''])
    for name,sign in [('gain',1),('loss',-1)]:
        candidates=[r for r in rows if not int(r['empty']) and not int(r['duplicate']) and float(r['delta'])*sign>0]
        if not candidates:continue
        row=max(candidates,key=lambda r:sign*float(r['delta']))
        example(row,OUT/f'seg_{name}.png')
        lines.extend([f"组 {row['group']}，组内索引 {row['index']}，差值 {float(row['delta']):+.5f}。",'',f'![{name}](seg_{name}.png)',''])
    lines+=['## 任务 2　尖端定位及状态检测','']
    if (OUT/'done.json').exists():
        rec=json.loads((OUT/'done.json').read_text())['result']
        for domain,title in [('valid_phantom','体模'),('valid_animal','动物')]:
            r=rec[domain];a=r['metrics']['self2']['mAP'];b=r['metrics']['dual2']['mAP']
            assert abs(b-a-r['delta'])<1e-10
            lines+= [f'{title}数据的自主修正 mAP 为 {a:.5f}，双模型为 {b:.5f}，差值 {b-a:+.5f}。','']
        lines+=['[检测明细与案例](REPORT.md)']
    else:lines+=['尚无正式检测成绩。']
    write(OUT/'BOTH.md','\n'.join(lines)+'\n')
if __name__=='__main__':combine()
