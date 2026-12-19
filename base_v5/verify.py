"""Independent recount from local packed predictions. Does not import torch or alter training."""
import json, csv, sys
import numpy as np
from sample16 import HERE, ROOT, R, load16, sha, FILES

def rows(name):
    with (R/name).open() as file:
        return list(csv.DictReader(file))

def checked(row, **fields):
    for name,value in fields.items():
        if value is None:
            assert row[name] in ('', None)
        else:
            np.testing.assert_allclose(float(row[name]),value,rtol=0,atol=1e-12,err_msg=name)

def audit():
    done=json.loads((R/'done.json').read_text())
    cfg=json.loads((R/'config.json').read_text())
    assert done['same_training_images'] and not done['validation']
    assert cfg['threshold']==.5 and cfg['target']==done['goal']==.90 and cfg['steps']==800
    assert all(sha(ROOT/k)==v for k,v in cfg['code'].items())
    weights,expected=FILES['segformer'][:2]
    assert sha(ROOT/'base_v3/weights'/weights)==cfg['weights']==expected
    assert sha(R/'latest.pt')==done['checkpoint_sha']
    items,imgs,y=load16()
    assert items==cfg['items']==rows('sample.csv')
    records=[json.loads(line) for line in (R/'reads.jsonl').read_text().splitlines()]
    assert records and all(d['images']==[r['key'] for r in items] and not d['external_test'] and
        d['groups']==[2,3] and d['archive']=='segmentation_human_train.zip' for d in records)
    curve=rows('curve.csv')
    assert [int(r['step']) for r in curve]==list(range(0,801,40))
    series=[]
    for summary in curve:
        s=int(summary['step'])
        batch=rows(f'frames_{s:04d}.csv')
        masks=np.unpackbits(np.load(R/f'masks_{s:04d}.npy',allow_pickle=False),axis=2).astype(bool)
        assert masks.shape==y.shape==(16,512,512)
        tp,fp,fn=[a.sum(axis=(1,2)) for a in (masks&y,masks&~y,~masks&y)]
        dice=2*tp/(2*tp+fp+fn)
        series.append(dice)
        for i,(frame,item) in enumerate(zip(batch,items,strict=True)):
            assert all(frame[k]==item[k] for k in ('key','series','group'))
            pos,fg=tp[i]+fp[i],tp[i]+fn[i]
            checked(frame,fg=fg,pos=pos,tp=tp[i],fp=fp[i],fn=fn[i],dice=dice[i],
                precision=tp[i]/pos if pos else None,recall=tp[i]/fg)
        count=tp.sum()+fp.sum()
        checked(summary,epochs=s//8,dice=dice.mean(),median=np.median(dice),lowest=dice.min(),
            g2=dice[:8].mean(),g3=dice[8:].mean(),reached=(dice>=.90).sum(),empty=((tp+fp)==0).sum(),
            precision=tp.sum()/count if count else None,recall=tp.sum()/y.sum(),fp=fp.sum(),fn=fn.sum())
    z=np.load(R/'logits.npy',allow_pickle=False)
    assert np.isfinite(z).all() and np.array_equal(z>=0,masks)
    for k,row in [('final',curve[-1]),('best',max(curve,key=lambda r:float(r['dice'])))]:
        checked(done[k],**{name:float(v) if v else None for name,v in row.items()})
    assert done['passes']==bool(dice.mean()>=.90)
    print('Verified 21 evaluations, 336 frame records, weights, checkpoint and final logits.')
    return done,items,imgs,y,masks,np.stack(series)

def figure(d,items,path):
    sys.path.insert(0,str(ROOT/'reporting'))
    from layout import start,axes,text,note,panel,plt,INK,TEAL,BLUE,ORANGE,GRAY,SUB,PercentFormatter
    mean=d.mean(axis=1)
    final=d[-1]
    steps=np.arange(len(d))*40
    f=start('TASK 1     /     V5     •     SegFormer-B0',f'16 张训练图的分割重合度达到 {mean[-1]:.1%}',
        '每张图重复训练 100 轮，按帧等权计算 Dice。两组各 8 张，训练和评分使用相同图像。',
        '模型 A 单独训练    /    512 × 512 整图    /    无增强    /    固定阈值 0.50    /    虚线为 90% 自检参考线','同图拟合   ·   不代表新序列表现')
    panel(f,40,163,'A','每隔 40 步评估一次')
    panel(f,624,163,'B','第 800 步的单图 Dice')
    ax=axes(f,90,215,460,254)
    bx=axes(f,674,215,426,254)
    for a in (ax,bx):
        a.set_ylim(0,1.025)
        a.set_yticks([0,.2,.4,.6,.8,1])
        a.yaxis.set_major_formatter(PercentFormatter(1,0))
        a.axhline(.9,ls='--',lw=1.4,c=ORANGE,zorder=2.5)
    for values,color,lbl,width in [(d[:,:8].mean(1),BLUE,'前缀组 2',1.8),(d[:,8:].mean(1),TEAL,'前缀组 3',1.8),
                                    (mean,INK,'全部',2.8)]:
        ax.plot(steps,values,color=color,label=lbl,lw=width,marker='o',ms=3)
    ax.set_xticks([0,160,320,480,640,800])
    ax.set_xlim(-5,810)
    ax.set_xlabel('训练步数',labelpad=9)
    ax.legend(loc='lower right',ncol=1,fontsize=11)
    bx.bar(range(16),final,width=.75,color=[BLUE]*8+[TEAL]*8)
    bx.set_xticks(range(16),[str(x['series']) for x in items],fontsize=9)
    bx.set_xlabel('序列编号（每个序列仅取一帧）',labelpad=9)
    bx.set_xlim(-.7,15.7)
    text(f,773,190,f'前缀组 2   {final[:8].mean():.1%}',12,BLUE,True,'center')
    text(f,991,190,f'前缀组 3   {final[8:].mean():.1%}',12,TEAL,True,'center')
    note(f,f'单图 Dice 范围为 {final.min():.1%} 至 {final.max():.1%}，其中 {(final>=.90).sum()} 张达到 90%。最后 200 步，平均 Dice 变化了 {(mean[-1]-mean[-6])*100:+.2f} 个百分点。')
    f.savefig(path,dpi=120)
    plt.close(f)

def examples(y,p,d,items,path):
    from layout import start,axes,text,plt,INK,TEAL,ORANGE,BLUE,SUB
    from matplotlib.colors import to_rgb
    from scipy.ndimage import uniform_filter
    from matplotlib.patches import Rectangle
    f=start('TASK 1     /     V5     •     SegFormer-B0','预测线条和标注在哪些地方不一致？',
        '按第 800 步单帧 Dice 选出最高与最低两帧。每帧放大错误像素最多的 96 × 96 区域。',
        '从左到右为人工标注、预测、全图叠加和局部放大。灰框表示放大范围，所有图像均保留原始方向。','同图拟合   ·   仅展示掩膜')
    for k,(title,color) in enumerate([('人工标注',INK),('模型预测',INK),('全图对照',INK),('局部放大',INK)]):
        text(f,319+k*219,155,title,13,color,True,'center')
    for j,(label,i) in enumerate([('最高分',np.argmax(d)),('最低分',np.argmin(d))]):
        a,b=y[i],p[i]
        top=174+210*j
        text(f,40,top+27,label+'  /  序列 '+items[i]['series'],13,SUB,True)
        text(f,39,top+62,f'{d[i]:.2%}',22,INK,True)
        text(f,40,top+100,f'重合  {(a&b).sum():,} 像素',12,TEAL)
        text(f,40,top+124,f'漏画  {(a&~b).sum():,} 像素',12,ORANGE)
        text(f,40,top+148,f'多画  {(~a&b).sum():,} 像素',12,BLUE)
        ov=np.ones((512,512,3))
        for mask,c in [(a&b,TEAL),(a&~b,ORANGE),(~a&b,BLUE)]:
            ov[mask]=to_rgb(c)
        error=uniform_filter((a^b).astype(float),size=96,mode='constant')[48:465,48:465]
        # Among equally dense windows, keep the error pixels close to the centre.
        windows=np.argwhere(np.isclose(error,error.max(),rtol=0,atol=1e-12))
        if error.max()>0:
            def centring(rc):
                u,v=rc
                loc=np.argwhere((a^b)[u:u+96,v:v+96])
                return np.square(loc.mean(0)-47.5).sum()
            r,c=min(windows,key=centring)
        else:
            r,c=(208,208)
        for k,pic in enumerate([a,b,ov,ov[r:r+96,c:c+96]]):
            ax=axes(f,222+219*k,top,194,194)
            ax.set_xticks([]);ax.set_yticks([])
            for edge in ax.spines.values(): edge.set_visible(True)
            ax.imshow(pic,cmap='Greys',vmin=0,vmax=1,interpolation='nearest' if k==3 else 'hanning')
            if k==2:ax.add_patch(Rectangle((c-.5,r-.5),96,96,fill=False,lw=1.3,edgecolor=SUB))
    f.savefig(path,dpi=150)
    plt.close(f)

def distances(y,p):
    from scipy.ndimage import distance_transform_edt
    def measure(a,b):
        vals=np.concatenate([distance_transform_edt(~t)[src&~t] if t.any() else np.full(src.sum(),np.inf)
                             for src,t in zip(a,b,strict=True)])
        return ((vals<=2).sum(),len(vals))
    return measure(y,p),measure(p,y)

def trace_case(items,y,d):
    from layout import start,axes,text,plt,INK,TEAL,ORANGE,BLUE,SUB,note
    from matplotlib.colors import to_rgb
    i=d[5].argmin()
    a=y[i]
    series=items[i]['series']
    f=start('TASK 1     /     V5     •     SegFormer-B0',f'同一张图在训练中怎样变化？    序列 {series}',
        '选取第 200 步 Dice 最低的一帧，固定跟踪到第 800 步。每个面板都叠加了同一份人工标注。',
        '对照图按原始方向展示。颜色用于定位错误，统计值均在原始 512 × 512 像素掩膜上计算。','同图拟合   ·   难例跟踪')
    for j,(name,color) in enumerate([('重合',TEAL),('漏画',ORANGE),('多画',BLUE)]):
        text(f,473+103*j,158,'■  '+name,13,color,True,'center')
    history=[]
    for j,step in enumerate([200,400,600,800]):
        b=np.unpackbits(np.load(R/f'masks_{step:04d}.npy')[i],axis=-1).astype(bool)
        ov=np.ones((512,512,3))
        for mask,c in [(a&b,TEAL),(a&~b,ORANGE),(~a&b,BLUE)]:
            ov[mask]=to_rgb(c)
        x=42+271*j
        text(f,x+127,198,f'第 {step} 步    ·    Dice {d[step//40,i]:.1%}',13,INK,True,'center')
        ax=axes(f,x,219,254,254)
        ax.set_xticks([]);ax.set_yticks([])
        for edge in ax.spines.values(): edge.set_visible(True)
        ax.imshow(ov,interpolation='hanning')
        fn,fp=distances(a[None],b[None])
        text(f,x+127,499,f'漏画 {fn[1]:,}    多画 {fp[1]:,} 像素',12,SUB,False,'center')
        history.append((fn[1]-fn[0],fp[1]-fp[0]))
    message=f'序列 {series} 的这张图中，距最近预测超过 2 像素的漏画点从第 200 步的 {history[0][0]:,} 个变为第 800 步的 {history[-1][0]:,} 个。'
    note(f,message)
    f.savefig(HERE/'V5_难例跟踪.png',dpi=150)
    plt.close(f)
    return message

def report(done,items,y,p,d):
    final=done['final']
    best=done['best']
    mean=d.mean(axis=1)
    passes=done['passes']
    steps=np.where(mean>=.90)[0]*40
    fn,fp=distances(y,p)
    def spatial(name,pair):
        near,total=pair
        if not total:return f'没有{name}像素。'
        return f'{total:,} 个{name}像素中，{near:,} 个（{near/total:.1%}）距对侧前景不超过 2 像素，{total-near:,} 个更远。'
    ix_min,ix_max=np.argmin(d[-1]),np.argmax(d[-1])
    reached=f'最早在第 {steps[0]} 步记录到均值达到 90%。' if steps.size else '在 21 个评估时点中，平均 Dice 均未达到 90%。'
    worst=np.argsort(d[-1])[:2]
    pair='、'.join(items[w]['series'] for w in worst)
    share=(y[worst]&~p[worst]).sum()/max(1,fn[1])
    mass=y[worst].sum()/y.sum()
    case=trace_case(items,y,d)
    text=f"""# V5 ｜ 16 张固定训练图的过拟合实验

**第 800 步的逐帧平均 Dice 为 {mean[-1]:.2%}，{'达到' if passes else '未达到'}预设的 90% 自检参考值。** {reached} 最高记录为第 {best['step']} 步的 {best['dice']:.2%}。

本次只检查 SegFormer-B0 能否重现见过的标注。训练和评分共用相同的 16 张图，没有评估新视频，也没有运行第二个纠错模型。与此前跨组 Dice 的差异不能算作性能提升。

![训练曲线和逐图结果](V5_过拟合曲线.png)

## 学习过程

每个前缀组各选 8 个序列，每个序列一张有前景的完整图像。所有帧的评分权重相同。精确率指画出的像素中有多少与标注一致，召回率指标注像素中有多少被画出，两者均按像素合计。

| 训练步数 | 平均 Dice | 组 2 | 组 3 | 精确率 | 召回率 | 达到 90% 的张数 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
"""
    for row in rows('curve.csv'):
        if int(row['step']) in [0,40,80,120,200,400,600,800]:
            vals=' | '.join(f'{float(row[k]):.2%}' if row[k] else '—' for k in ['dice','g2','g3','precision','recall'])
            text+=f"| {row['step']} | {vals} | {row['reached']} / 16 |\n"
    text+=f"""
## 最后一步还错在哪里

- 中位 Dice 为 {final['median']:.2%}，预测全背景的图像有 {final['empty']} 张。序列 {items[ix_max]['series']} 的样本得分最高（{d[-1,ix_max]:.2%}），序列 {items[ix_min]['series']} 的样本最低（{d[-1,ix_min]:.2%}）。
- 最低分的两帧来自序列 {pair}。它们占全部标注前景像素的 {mass:.1%}，占全部漏画像素的 {share:.1%}。这两帧根据末次得分选出。
- {spatial('漏画',fn)}{spatial('多画',fp)}
- 距离按原图像素的欧氏距离计。漏画与最近的预测像素比较，多画与最近的标注像素比较。此项用于定位误差，所有错误仍全额计入 Dice。

![最高和最低分样本](V5_逐帧对照.png)

## 跟踪第 200 步最难的一张图

{case} 该样本按中期得分挑选，只用于观察错误变化。

![同一帧的训练过程](V5_难例跟踪.png)

## 复核与复现

已从训练包核对抽样、图像和标注指纹，核对模型代码、预训练权重和断点校验值。从保存的二值掩膜独立重算 21 个时点的 336 条逐帧记录，并核对最终模型输出按概率阈值 0.50 二值化后与保存的预测一致。

[实验配置与操作](README.md) · [固定样本清单](runs/overfit16/sample.csv) · [完整曲线](runs/overfit16/curve.csv) · [末次逐图结果](runs/overfit16/frames_0800.csv) · [训练代码](overfit16.py) · [复算代码](verify.py)
"""
    (HERE/'RESULTS.md').write_text(text)
    print(text)

if __name__=='__main__':
    done,items,_,y,p,d=audit()
    figure(d,items,HERE/'V5_过拟合曲线.png')
    examples(y,p,d[-1],items,HERE/'V5_逐帧对照.png')
    report(done,items,y,p,d)
