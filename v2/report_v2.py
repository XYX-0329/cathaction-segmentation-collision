"""V2 exports only after scoring; reuse audited segmentation readers and page layouts."""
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

def design2(tag):
    f=start('V2    /    研究设计','加上全局信息，再让第二个模型检查分割错误','人体训练集 5,283 帧，按三个文件名前缀组轮流留出。每折仅用两个开发组互换生成折外预测，训练纠错模块。','探索性内部验证。参考 Chen 等的 TransUNet 架构思路。模型从头训练，未使用官方测试集。',tag)
    panel(f,40,161,'A','前景分割与主干对照')
    nodes(f,40,191,211,82,'单帧透视图','灰度与两种局部对比度',BLUE)
    nodes(f,302,191,229,82,'卷积编码器','保留局部细线与边缘',BLUE)
    nodes(f,586,191,230,82,'Transformer','4 头注意力，捕捉上下文')
    nodes(f,871,191,240,82,'U-Net 解码器','跳跃连接，生成初始概率图',BLUE)
    for a,b in [(251,302),(531,586),(816,871)]:arrow(f,a+5,232,b-6,232)
    text(f,41,301,'对照组跳过 Transformer。两组都使用前景采样、加权 BCE 和批次 Dice，各训练 800 步。',14,FG)
    line(f,40,327,1112,327)
    panel(f,40,355,'B','每轮重新检查漏检和误检')
    nodes(f,40,388,211,82,'模型 A','原图、初始图、当前图',BLUE)
    nodes(f,302,388,229,82,'模型 B 查错','保持 / 漏检 / 误检')
    nodes(f,586,388,230,82,'A 的修正模块','结合提示更新像素分数')
    nodes(f,871,388,240,82,'修正后概率图','第 1、2、3 轮均记录',BLUE)
    for a,b in [(251,302),(531,586),(816,871)]:arrow(f,a+5,429,b-6,429)
    line(f,990,471,990,498,TEAL);line(f,990,498,415,498,TEAL);arrow(f,415,498,415,472)
    text(f,698,513,'把修正结果交回 B 再检查',12,TEAL,True,'center')
    note(f,'主比较为第 2 轮双模型减自主修正。自主修正也学习错误类别，但不接收独立模型 B 的提示。')
    return f

def ablation(tag,out,folds,seg):
    records=[];details=[]
    for k in folds:
        d=V/'runs'/f'fold_{k}'
        with (d/'control.csv').open(encoding='utf-8-sig') as source:c=list(csv.DictReader(source))
        a=[r for r in seg[2] if int(r['group'])==k]
        assert len(a)==len(c)
        for i,(x,y) in enumerate(zip(c,a)):
            assert int(x['index'])==int(y['index'])==i
            tp,fp,fn=[int(x[s]) for s in ('tp','fp','fn')]
            assert tp+fn==y['fg'] and min(tp,fp,fn)>=0
            assert abs(divide(2*tp,2*tp+fp+fn,1.)-float(x['cnn']))<1e-9
            for m in ('base','self2','dual2'):
                assert (float(x[m+'_max'])>=.5)==(y['fg']-int(y[m+'_fn'])+int(y[m+'_fp'])>0)
            details.append(dict(group=k,**x,**{m:y[m] for m in ('base','self2','dual2','shift2','add2')}))
        r=read(d/'done.json')
        assert abs(mean(float(x['cnn']) for x in c)-r['cnn'])<1e-9
        record={m:r[m] for m in ('cnn','base','self2','dual2','shift2','add2')}
        records.append(dict(group=k,**record,attention=r['base']-r['cnn'],feedback=r['dual2']-r['self2'],aligned=r['dual2']-r['shift2']))
    table(out/'control_pairs.csv',details)
    table(out/'ablation.csv',records)
    f=start('V2    /    对照实验','Transformer 和错误提示分别带来多少变化？','每折取逐帧 Dice 均值，再按留出组等权汇总。所有主要比较固定阈值 0.50，第 2 轮后不再挑选最佳结果。','同一组内帧相互关联。差值仅用于描述，复核分支增加了模型参数，不能将差值全部归因于交互。',tag)
    panel(f,40,161,'A','各留出组的 Dice 和配对差值')
    cols=['cnn','base','self2','dual2','attention','feedback','aligned']
    avg={m:mean(r[m] for r in records) for m in cols}
    grid(f,40,194,[108,120,125,125,125,143,151,175],['留出组','纯 U-Net','混合主干','自主 2','双模型 2','混合 − 纯','双模型 − 自主','正确提示 − 错位'],[[label]+[f'{r[m]:.4f}' if j<4 else f'{r[m]:+.4f}' for j,m in enumerate(cols)] for label,r in [(str(r['group']),r) for r in records]+[('组均值',avg)]],36,[len(records)],12.1)
    panel(f,40,421,'B','如何看这三项差值')
    for j,(m,title) in enumerate([('attention','加入 Transformer'),('feedback','加入独立模型 B'),('aligned','保持提示位置正确')]):
        nodes(f,40+364*j,450,343,70,f'{avg[m]:+.4f}',title,TEAL if avg[m]>=0 else ORANGE)
    note(f,'各项差值大于 0 表示左侧方法分数更高。若错位提示也能取得相近结果，需要谨慎解释复核的作用。')
    return f

def build():
    folds=valid_folds()
    tag=f'V2    /    已验收 {len(folds)} 组' if folds else 'V2    /    等待首折结果'
    dest=V/'output';dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=V) as tmp:
        out=Path(tmp)
        pages=[('01_design',design2(tag))]
        if folds:
            seg=segmentation(out,folds)
            loss_page=training(tag,out)
            for t in loss_page.texts:
                if '10,800' in t.get_text():t.set_text('每折 3 个混合模型和 1 个纯卷积对照各 800 步，2 个修正分支各 600 步。三折共 13,200 步。')
            pages.extend([('02_ablation',ablation(tag,out,folds,seg)),('03_loss',loss_page),('04_metrics',seg_page(seg,tag)),('05_foreground',diagnostics(seg,tag,out)),('06_sensitivity',robust(seg,tag,out)),('07_cases',seg_cases(seg,tag))])
        with PdfPages(out/'V2.pdf') as book:
            checks=[export(f,name,book,out,i) for i,(name,f) in enumerate(pages,1)]
        (out/'audit.json').write_text(json.dumps(dict(folds=folds,layout=checks),indent=2))
        with zipfile.ZipFile(out/'V2_figures.zip','w',zipfile.ZIP_DEFLATED) as z:
            for p in out.iterdir():
                if p.suffix in ('.png','.svg','.csv','.json'):z.write(p,p.name)
        for p in out.iterdir():p.replace(dest/p.name)
if __name__=='__main__':build()

