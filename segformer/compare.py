"""SegFormer exports only after scoring; reuse audited segmentation readers and page layouts."""
from pathlib import Path
import sys,tempfile,json,os,zipfile
V=Path(__file__).resolve().parent
sys.path.insert(0,str(V.parent/'reporting'))
import evidence,figures
from figures import *
class Project:
    def __truediv__(self,part):
        return (V.parent if Path(part).parts[0] in ('data','checks') else V)/part
evidence.P=figures.P=Project()

import logging
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)

def design2(tag):
    f=start('Task 1    /    配对设计','换成 SegFormer 后，第二个模型还能改善分割吗？',
            '比较同一批人体透视图上的初始分割、自主修正和独立复核。5,283 帧按三个文件名前缀组轮流留出。', 
            'SegFormer-B0 采用 MiT 多尺度编码和 MLP 解码。两组均从头训练，未使用官方测试集。',tag)
    panel(f,40,162,'A','先比较分割模型，再比较复核的收益')
    grid(f,40,192,[250,252,281,289],['主模型 A','初始预测','自主修正 · 第 2 轮','双模型复核 · 第 2 轮'],
        [['U-Net + Transformer','混合主干','同一初始图 + 自主修正','同一初始图 + 独立复核'],['SegFormer-B0','四尺度特征融合','同一初始图 + 自主修正','同一初始图 + 独立复核']],42,[1],13)
    panel(f,40,363,'B','每个主模型都用各自的折外预测训练复核器')
    for j,(a,b) in enumerate([('初始分割','保留原始概率图'),('模型 B 复核','标出漏检和误检'),('修正模块','结合提示更新概率'),('再检查','共 3 轮，主比较取第 2 轮')]):
        nodes(f,40+j*280,394,232,85,a,b,TEAL if j in (1,2) else BLUE)
        if j<3:arrow(f,279+j*280,436,313+j*280,436)
    text(f,40,509,'每组都保留只补漏和错位提示对照，核对误检、漏检与全背景预测。每个主模型 800 步，每条修正分支 600 步。',13,FG)
    note(f,'主比较为 SegFormer 双模型减自主修正。另比较两套主模型各自从双模型复核中获得的 Dice 增量。')
    return f

def ablation(tag,out,folds,seg):
    scores=[];details=[]
    for k in folds:
        old=V.parent/f'v2/runs/fold_{k}'
        previous=rows(old/'scores.csv')
        current=[r for r in seg[2] if int(r['group'])==k]
        assert len(previous)==len(current)
        assert read(old/'manifest.json')['held']==k
        group=[]
        for i,(x,y) in enumerate(zip(previous,current)):
            assert int(x['index'])==int(y['index'])==i
            assert all(x[a]==y[a] for a in ['series','group','empty','duplicate'])
            record=dict(group=k,index=i,series=x['series'])
            for label,z in [('v2',x),('sf',y)]:
                for m in ('base','self2','dual2','add2','shift2'):record[label+'_'+m]=float(z[m])
                record[label+'_gain']=float(z['dual2'])-float(z['self2'])
            record.update(gain_diff=record['sf_gain']-record['v2_gain'],
                initial_diff=record['sf_base']-record['v2_base'],dual_diff=record['sf_dual2']-record['v2_dual2'],
                sf_change=record['sf_dual2']-record['sf_base'],sf_alignment=record['sf_dual2']-record['sf_shift2'])
            details.append(record);group.append(record)
        scores.append(dict(group=k,**{key:mean(z[key] for z in group) for key in list(group[0])[3:]}))
        for label,path in [('v2',old),('sf',V/f'runs/fold_{k}')]:
            done=read(path/'done.json')
            for m in ('base','self2','dual2','shift2','add2'):
                assert abs(done[m]-scores[-1][label+'_'+m])<1e-9
    avg={key:mean(z[key] for z in scores) for key in scores[0] if key!='group'}
    table(out/'paired_frames.csv',details)
    table(out/'paired_groups.csv',scores+[dict(group='macro',**avg)])
    f=start('Task 1    /    配对结果','模型 A 的变化与模型 B 的贡献分别有多大？','每帧计算 Dice 差值，在各留出组内取均值，再对已验收组等权汇总。增量为第 2 轮双模型减自主修正。',
    '混合主干指 V2 的 U-Net + Transformer。增量差为 SegFormer 增量减去混合主干增量。帧间相关，结果仅作描述性比较。',tag)
    panel(f,40,162,'A','同一留出组上的逐帧平均 Dice')
    keys=['v2_base','sf_base','v2_self2','sf_self2','v2_dual2','sf_dual2','v2_gain','sf_gain']
    body=[[str(row['group'])]+[f'{row[m]:.4f}' if i<6 else f'{row[m]:+.4f}' for i,m in enumerate(keys)] for row in scores+[dict(group='均值',**avg)]]
    grid(f,40,194,[80]+[124]*8,['组','混合初始','SF 初始','混合自主','SF 自主','混合双模型','SF 双模型','混合增量','SF 增量'],body,35,[len(body)-1],12)
    panel(f,40,399,'B','差值大于 0 表示前者分数更高。SF 代表 SegFormer。')
    for j,(m,title) in enumerate([('initial_diff','初始 SF − 混合'),('dual_diff','双模型 SF − 混合'),('sf_gain','SF 双模型 − 自主'),('gain_diff','复核增量差')]):
        nodes(f,40+271*j,429,257,84,f'{avg[m]:+.5f}',title,TEAL if avg[m]>=0 else ORANGE)
    note(f,"SF 双模型相对初始的变化为 "+format(avg['sf_change'],'+.5f')+"，相对错位提示为 "+format(avg['sf_alignment'],'+.5f')+"。同时检查精确率、召回率和空预测帧数。")
    return f

def build():
    folds=valid_folds()
    tag=f'SegFormer    /    已验收 {len(folds)} 组' if folds else 'SegFormer    /    等待首折结果'
    dest=V/'output';dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=V) as tmp:
        out=Path(tmp)
        pages=[('01_design',design2(tag))]
        if folds:
            seg=segmentation(out,folds)
            loss_page=training(tag,out)
            for t in loss_page.texts:
                if '10,800' in t.get_text():t.set_text('每折 3 个 SegFormer 各 800 步，2 个修正分支各 600 步。三折共 10,800 步。')
            pages.extend([('02_ablation',ablation(tag,out,folds,seg)),('03_loss',loss_page),('04_metrics',seg_page(seg,tag)),('05_foreground',diagnostics(seg,tag,out)),('06_sensitivity',robust(seg,tag,out)),('07_cases',seg_cases(seg,tag))])
        with PdfPages(out/'SegFormer.pdf') as book:
            checks=[export(f,name,book,out,i) for i,(name,f) in enumerate(pages,1)]
        (out/'audit.json').write_text(json.dumps(dict(folds=folds,layout=checks),indent=2))
        with zipfile.ZipFile(out/'SegFormer_figures.zip','w',zipfile.ZIP_DEFLATED) as z:
            for p in out.iterdir():
                if p.suffix in ('.png','.svg','.csv','.json'):z.write(p,p.name)
        for p in out.iterdir():p.replace(dest/p.name)
if __name__=='__main__':build()

