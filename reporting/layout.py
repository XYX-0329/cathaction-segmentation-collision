"""Local 16:9 research figures. Coordinates follow the printed page in points."""
import os
from evidence import *
os.environ.setdefault('MPLCONFIGDIR',str(HERE/'.mpl'))
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle,FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator,PercentFormatter
from PIL import Image
from matplotlib.ft2font import FT2Font
W,H=1152,648
INK='#122f45';FG='#26485e';SUB='#496679';TEAL='#00776f';BLUE='#355f9e';ORANGE='#be522b';GOLD='#cf8a2c';GRAY='#7891a0';GRID='#dbe5e9';LIGHT='#f2f6f8';MINT='#e3f3ef'
PAL={'base':GRAY,'self':BLUE,'dual':TEAL,'add':GOLD,'shift':'#875989'}
CN={'base':'初始','self':'自主修正','dual':'双模型','add':'只补画','shift':'提示错位'}
font=next((n for n in ('Heiti SC','Heiti TC','Noto Sans CJK SC','Microsoft YaHei','Arial Unicode MS') if n in [f.name for f in fm.fontManager.ttflist]),'DejaVu Sans')
mpl.rcParams.update({'font.family':['DejaVu Sans',font],'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':GRID,'axes.linewidth':1,'font.size':12,'text.color':INK,'axes.labelcolor':SUB,'xtick.color':SUB,'ytick.color':SUB,'axes.unicode_minus':False,'pdf.fonttype':42,'svg.fonttype':'path','figure.facecolor':'white','legend.frameon':False,'axes.axisbelow':True})
def text(f,x,y,s,n=13,c=INK,b=False,align='left',**kw):
    return f.text(x/W,1-y/H,str(s),va='center',ha=align,fontsize=n,color=c,fontweight='bold' if b else 'normal',**kw)
def rect(f,x,y,w,h,c,level=-3):
    f.add_artist(Rectangle((x/W,1-(y+h)/H),w/W,h/H,transform=f.transFigure,edgecolor='none',facecolor=c,zorder=level))
def line(f,x,y,u,v,c=GRID,l=1):
    f.add_artist(Line2D([x/W,u/W],[1-y/H,1-v/H],lw=l,color=c,transform=f.transFigure,zorder=-1))
def arrow(f,x,y,u,v):
    f.add_artist(FancyArrowPatch((x/W,1-y/H),(u/W,1-v/H),mutation_scale=13,color=SUB,lw=1.35,arrowstyle='-|>',transform=f.transFigure))
def axes(f,x,y,w,h):
    ax=f.add_axes([x/W,1-(y+h)/H,w/W,h/H])
    ax.tick_params(length=0,pad=6,labelsize=11.5)
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.grid(axis='y',color=GRID,lw=.65)
    return ax
def pic(f,x,y,w,h,a):
    ax=axes(f,x,y,w,h);ax.axis('off');ax.imshow(a,cmap='gray',vmin=0,vmax=255,interpolation='nearest')
    return ax
def start(label,title,desc,foot,tag):
    f=plt.figure(figsize=(16,9),dpi=90)
    rect(f,0,0,W,5,TEAL)
    text(f,40,31,'CATHACTION',13,TEAL,True)
    text(f,187,31,label,12,FG,True)
    text(f,1110,31,tag,12,ORANGE if '阶段' in tag else TEAL,True,'right')
    text(f,39,74,title,25,INK,True)
    text(f,41,110,desc,14,FG)
    line(f,40,132,1112,132)
    text(f,40,618,foot,11.25,SUB)
    line(f,40,594,1112,594)
    return f
def panel(f,x,y,code,s):
    text(f,x,y,code,15,TEAL,True)
    text(f,x+26,y,s,15,INK,True)
def pointlegend(f,labels,x,y,step=108):
    for i,k in enumerate(labels):
        line(f,x+i*step,y,x+i*step+16,y,PAL[k],3)
        text(f,x+i*step+22,y,CN[k],11.3,FG)
def grid(f,x,y,widths,labels,body,h=36,accent=(),font=12.5):
    for i,row in enumerate([labels]+body):
        yy=y+i*h
        rect(f,x,yy,sum(widths),h,INK if not i else MINT if i-1 in accent else ('white' if i%2 else LIGHT))
        for j,(s,w) in enumerate(zip(row,widths,strict=True)):
            pos=x+sum(widths[:j])+(10 if j==0 else w/2)
            text(f,pos,yy+h/2,s,font,'white' if not i else TEAL if i-1 in accent else FG,not i or i-1 in accent,'left' if j==0 else 'center')
    line(f,x,y+h*(len(body)+1),x+sum(widths),y+h*(len(body)+1))
def note(f,s,y=558):
    rect(f,40,y-19,1072,38,MINT);rect(f,40,y-19,4,38,TEAL);text(f,54,y,s,12.6,INK)
def nodes(f,x,y,w,h,t,sub,color=TEAL):
    rect(f,x,y,w,h,MINT if color==TEAL else LIGHT)
    rect(f,x,y,w,3,color)
    text(f,x+w/2,y+h*.38,t,15,color,True,'center')
    text(f,x+w/2,y+h*.73,sub,11.6,FG,False,'center')
def trace(ax,series,labels):
    ax.axvspan(1.91,2.09,color=MINT,zorder=0)
    for k in labels:
        ax.plot(range(4),series[k],color=PAL[k],marker={'dual':'o','self':'s','shift':'^','add':'D'}[k],markersize=5.7,lw=2 if k in ('dual','self') else 1.5,linestyle='-' if k in ('dual','self') else '--')
    ax.set_xticks(range(4),['初始','第 1 轮','第 2 轮','第 3 轮'])
    ax.margins(y=.20);ax.ticklabel_format(axis='y',useOffset=False,style='plain')
def export(f,name,book,out,num):
    text(f,1111,618,f'{num:02}',12,TEAL,True,'right')
    f.canvas.draw()
    renderer=f.canvas.get_renderer()
    boxes=[t.get_window_extent(renderer) for t in f.texts if t.get_text()]
    issues=[]
    for i,t in enumerate(boxes):
        if t.x0<0 or t.x1>f.bbox.width or t.y0<0 or t.y1>f.bbox.height:issues.append(('outside',i))
        for j,u in enumerate(boxes[:i]):
            if t.shrunk(.99,.87).overlaps(u.shrunk(.99,.87)):issues.append(('text',j,i))
    for i,a in enumerate(f.axes):
        for b in f.axes[:i]:
            if a.get_position().shrunk(.999,.999).overlaps(b.get_position().shrunk(.999,.999)):issues.append(('axes',i))
    print(name,'layout',issues[:6],flush=True)
    book.savefig(f,dpi=180)
    f.savefig(out/(name+'.png'),dpi=155)
    f.savefig(out/(name+'.svg'),dpi=150)
    plt.close(f)
    return dict(figure=name,issues=issues)
