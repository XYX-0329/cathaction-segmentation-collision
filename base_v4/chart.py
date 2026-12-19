"""Plot only recomputed, paired scores."""
from pathlib import Path
import sys,json
V=Path(__file__).resolve().parent
sys.path.insert(0,str(V.parent/'reporting'))
from layout import start,axes,text,note,grid,panel,plt,INK,TEAL,BLUE,ORANGE,GRAY,SUB,PercentFormatter
import numpy as np

def draw():
    verified=json.loads((V/'verified.json').read_text())
    macro=verified['macro']
    groups=verified['groups']
    names={'tuned':'V3 基准','temporal':'相邻三帧','miss':'漏检加权','center':'软 clDice'}
    best=max(macro,key=lambda x:macro[x]['dice'])
    f=start('TASK 1    /    SegFormer-B0','导管与导丝分割的三项独立对照',
      '在相同的 40 段视频上比较三个改动。每个方向独立训练 800 步，按组内逐帧平均，再给两个验证组相同权重。',
      '前缀组仅用于开发，非独立外部验证。中心线覆盖率按标注骨架中被预测掩膜覆盖的像素比例计算。相邻三帧需要后一帧。','开发集    /    2,189 帧')
    panel(f,40,163,'A','各组的分割重叠度（Dice）')
    panel(f,606,163,'B','精确率和召回率')
    for col,(left,series,legends) in enumerate([(170,[(groups['2'],'dice'),(groups['3'],'dice')],['第 2 组','第 3 组']),
                                                  (736,[(macro,'precision'),(macro,'recall')],['精确率','召回率'])]):
        ax=axes(f,left,213,348,146)
        ax.grid(False)
        ax.grid(axis='x',alpha=.25)
        y=np.arange(4)
        for j,(d,metric) in enumerate(series):
            v=[d[a][metric] for a in names]
            color=[BLUE,TEAL][j]
            ax.barh(y+(j-.5)*.38,v,height=.33,color=color)
            text(f,left+110*j,191,'■  '+legends[j],11,color,True)
            for i,x in enumerate(v):
                ax.text(x+.008,i+(j-.5)*.38,f'{x:.1%}',va='center',color=INK,fontsize=9)
        ax.set_xlim(0,max(.55 if not col else .65,max(d[a][metric] for d,metric in series for a in names)+.1))
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
        ax.set_yticks(y,list(names.values()))
        ax.invert_yaxis()
    body=[]
    for a,name in names.items():
        d=macro[a]
        body.append([name,f"{d['dice']:.2%}",f"{100*(d['dice']-macro['tuned']['dice']):+.2f}" if a!='tuned' else '—',
          f"{d['coverage']:.2%}",f"{d['fp']:,}",f"{d['fn']:,}",f"{d['series_wins']}/40" if a!='tuned' else '—'])
    grid(f,40,399,[167,120,165,163,151,151,155],['方法','平均 Dice','变化（百分点）','中心线覆盖率','误报像素','漏检像素','改善视频数'],body,h=28,accent=(list(names).index(best),),font=11)
    note(f,f"两组等权 Dice 最高的是{names[best]}（{macro[best]['dice']:.2%}）。开发目标为 50%，本轮未启用双模型纠错。",y=565)
    f.savefig(V/'V4_对照图.png',dpi=145)
    plt.close(f)

if __name__=='__main__':
    draw()
