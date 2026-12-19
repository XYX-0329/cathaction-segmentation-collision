"""Generate a local figure from audited scores. Fixed final checkpoint, no refitting."""
from protocol5 import *
sys.path.insert(0,str(P/'reporting'))
from layout import start,axes,text,note,panel,plt,INK,TEAL,BLUE,ORANGE,GRAY,SUB,PercentFormatter

def make():
    assert read(H/'verified.json')['complete']
    def fetch(arm,k,s):
        return read(R/arm/f'step_{s:04d}_g{k}/metrics.json')['dice']
    def curve(g):return np.array([fetch(f'v52_g{5-g}',g,s) for s in CHECKS])
    def control(g):return read(P/f'base_v3/runs/tuned_segformer_{5-g}_to_{g}/done.json')['dice']
    def data(g,same):
        name=f'v53_g{g if same else 5-g}'
        return rows(R/name/f'step_3200_g{g}/frames.csv')
    macro=(curve(2)+curve(3))/2
    ref=(control(2)+control(3))/2
    summary=read(R/'done.json')
    assert abs(macro[-1]-summary['v52'])<1e-12
    gap=summary['v53_same']-summary['v53_cross']
    f=start('TASK 1     /     V5.2  +  V5.3     •     SegFormer-B0',
      f'整图训练后，跨组 Dice 为 {macro[-1]:.2%}，较 V3 变化 {(macro[-1]-ref)*100:+.2f} 个百分点',
      '左图比较两个训练方向。右图固定评价帧，以相同序列为单位对比同组与跨组模型，线段两端为该序列的平均 Dice。',
      '原始训练包内的探索性比较。前缀组未证实对应患者。V5.2 与 V5.3 训练集不同，主结果均为第 3,200 步。','独立复算   /   24 项评估')
    panel(f,40,166,'A','V5.2  全组训练与跨组验证')
    panel(f,618,166,'B','V5.3  留出 8 个完整序列')
    a=axes(f,93,218,447,250)
    a.set_ylim(0,1.0)
    a.yaxis.set_major_formatter(PercentFormatter(1,0))
    a.set_yticks([0,.2,.4,.6,.8,1])
    a.set_xticks(CHECKS);a.set_xlim(680,3330)
    a.set_xlabel('训练步数',labelpad=9)
    a.axhline(ref,color=GRAY,ls='--',lw=1.4)
    for v,c,l in [(curve(2),BLUE,'3 → 2'),(curve(3),TEAL,'2 → 3'),(macro,INK,'两组等权')]:
        a.plot(CHECKS,v,marker='o',ms=5,lw=2.4,c=c,label=l)
    a.legend(loc='upper left',ncol=3,fontsize=11)
    a.text(800,.67,f'虚线代表 V3 两组等权值 {ref:.2%}',color=SUB,fontsize=11)
    b=axes(f,712,218,375,250)
    b.set_xlim(-.02,1.02)
    b.set_xticks(np.arange(6)/5)
    b.xaxis.set_major_formatter(PercentFormatter(1,0))
    b.set_xlabel('序列内平均 Dice',labelpad=9)
    b.set_ylim(7.6,-.6)
    seqs=[];pairs=[]
    for g in GROUPS:
        u,v=data(g,True),data(g,False)
        assert [r['key'] for r in u]==[r['key'] for r in v]
        for seq in sorted({r['series'] for r in u}):
            i=len(seqs)
            seqs.append(f'{g} 组  ·  {seq}')
            m,n=[np.mean([float(r['dice']) for r in batch if r['series']==seq]) for batch in (u,v)]
            pairs.append(dict(group=g,series=seq,n=sum(r['series']==seq for r in u),same=m,cross=n,gap=m-n))
            b.plot([m,n],[i,i],lw=2.6,color=GRAY)
            b.scatter([m],[i],s=54,color=TEAL,zorder=3,label='同组' if not i else None)
            b.scatter([n],[i],s=54,color=ORANGE,marker='D',zorder=3,label='跨组' if not i else None)
    b.set_yticks(range(8),seqs);b.axhline(3.5,c=GRAY,ls=':',lw=1.1)
    b.legend(ncol=2,loc='lower right',bbox_to_anchor=(1,1.01),fontsize=11)
    table(H/'paired_series.csv',pairs)
    note(f,'按组内帧平均、两组等权计算，V5.3 同组 Dice 为 {:.2%}，跨组为 {:.2%}，相差 {:+.2f} 个百分点。'.format(summary['v53_same'],summary['v53_cross'],100*gap))
    f.savefig(H/'V5_泛化对照.png',dpi=130)
    plt.close(f)
    print(summary,pairs)
if __name__=='__main__':make()
