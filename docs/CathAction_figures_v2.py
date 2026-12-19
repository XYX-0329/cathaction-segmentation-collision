"""Reproduce CathAction report figures in English (NumPy + Matplotlib).
All image panels are deterministic geometric illustrations. Numerical panels use
aggregate study records only. No data downloads or training are performed.
Run python CathAction_figures_v2.py. Figure files go to ./figures beside this file.
"""
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle,Polygon,FancyArrowPatch
out=Path(__file__).resolve().parent/'figures'
out.mkdir(exist_ok=True)
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
 'font.size':8.3,'pdf.fonttype':42,'svg.fonttype':'none','figure.facecolor':'white',
 'axes.unicode_minus':False,'svg.hashsalt':'cathaction-v2'})
K='#19232C';S='#455360';D='#8F9CA6';G='#D5DEE4';B='#2169A0';T='#008876';O='#BB4F23'
PB='#E8F1F8';PT='#E3F3EF';PO='#FBEDE5';L='#F1F4F6'
def begin(h):
    global f,ax,hei
    hei=h;f=plt.figure(figsize=(490/72,h/72))
    ax=f.add_axes([0,0,1,1],xlim=(0,490),ylim=(h,0));ax.axis('off')
def txt(x,y,t,z=8.5,c=K,ha='left',b=False):
    return ax.text(x,y,t,fontsize=z,color=c,fontweight='bold' if b else 'normal',ha=ha,va='center',linespacing=1.24)
def center(x,y,t,z=8.5,c=K,b=False):return txt(x,y,t,z,c,'center',b)
def panel(x,y,k,t):
    txt(x,y,k,11.4,'#111111',b=True);txt(x+13,y,t,9.2,K,b=True)
def rect(x,y,w,h,fc='none',ec='none',lw=.7):
    ax.add_patch(Rectangle((x,y),w,h,fc=fc,ec=ec,lw=lw))
def line(x,y,u,v,c=G,lw=.55,ls='-'):
    ax.plot([x,u],[y,v],lw=lw,c=c,ls=ls,solid_capstyle='butt')
def arrow(x,y,u,v,c=S):
    ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',mutation_scale=7.7,color=c,lw=.8,shrinkA=0,shrinkB=0))
def mark(x,y,c,style='o',r=5.4):
    ax.plot(x,y,marker=style,ms=r,mfc=c,mec='white',mew=.45,zorder=5,ls='none')
def finish(n):
    f.canvas.draw();r=f.canvas.get_renderer()
    boxes=[(t,t.get_window_extent(r)) for t in ax.texts]
    for j,(t,box) in enumerate(boxes):
        assert f.bbox.contains(*box.min) and f.bbox.contains(*box.max),(n,t.get_text())
        for other,prev in boxes[:j]:
            if box.shrunk(.99,.9).overlaps(prev.shrunk(.99,.9)):
                raise ValueError((n,t.get_text(),other.get_text()))
    for ext in ('png','svg','pdf'):
        f.savefig(out/f'fig{n}.{ext}',dpi=450 if ext=='png' else 320)
    plt.close(f)
# Synthetic image plate: the same coordinate system is used for all three masks.
def scene():
    y,x=np.mgrid[0:1:400j,0:1:400j]
    bg=168+18*np.cos(4*x-1)+11*np.sin(5*y)+10*np.sin(7*x+2*y)
    for shift in np.arange(-.45,1.2,.22):
        dist=y-.55*(x-.63)**2-shift
        bg-=12*np.exp(-(dist/.035)**2)+6*np.exp(-((dist-.05)/.014)**2)
    bg-=13*np.exp(-((x-.19-.03*np.sin(6*y))/.095)**2)
    bg+=np.random.default_rng(12).normal(0,4,x.shape)
    return bg
def path(t):
    return .52-.175*np.sin(2*np.pi*t)+.10*t, .97-.821*t
def tile(x,y,w,kind):
    if kind==0:
        ax.imshow(scene(),extent=(x,x+w,y+w,y),cmap='gray',interpolation='bilinear',vmin=0,vmax=255,aspect='auto')
    else:rect(x,y,w,w,'#12161B')
    col='#363E42' if kind==0 else '#FFFFFF'
    for l,r in ([(0,.47),(.59,.91)] if kind==2 else [(0,1)]):
        t=np.linspace(l,r,220);u,v=path(t)
        ax.plot(x+u*w,y+v*w,c=col,lw=w*.012,solid_capstyle='round')
    t=np.linspace(0,.26,63);u,v=path(t)
    ax.plot(x+u*w,y+v*w,c=col,lw=w*.033,solid_capstyle='round')
def fig1():
    begin(180)
    for j,n in enumerate(['Synthetic input','Reference mask','Example prediction']):
        x=2+123*j;panel(x,9,'abc'[j],n);tile(x,23,113,j)
        for t,c,width in [(.53,'#E34B6E',.267),(.96,'#FFCC36',.235)]:
            u,v=path(t);rect(x+113*(u-width/2),23+113*(v-width/2),113*width,113*width,'none',c,1.1)
    panel(371,9,'d','Tip–wall contact')
    for i in range(2):
        y=23+i*65;x=372
        rect(x,y,115,39,L)
        u=np.linspace(0,1,121);wall=y+11-5*np.sin(2*u)
        xx=x+4+106*u;ax.fill_between(xx,wall,wall+23,color='#D7E5ED')
        for d in [0,23]:ax.plot(xx,wall+d,c='#597489',lw=.95)
        tip=wall+12-(12 if i else 5)*(u/.74)**4;k=90
        ax.plot(xx[:k],tip[:k],color=K,lw=1.7);mark(xx[k-1],tip[k-1],O if i else B)
        rect(xx[k-1]-7,tip[k-1]-6,14,14,'none',O if i else B,.8)
        center(x+57,y+47,['No contact','Contact'][i],8.3,K,True)
    rect(3,150,9,9,'none','#E34B6E',1.1);txt(17,154.5,'Gap in the shaft',8.6)
    rect(101,150,9,9,'none','#DAA000',1.1);txt(115,154.5,'Missed tip',8.6)
    txt(487,154.5,'Illustration only',8.2,S,'right')
    line(2,166,487,166);txt(3,174,'A short tip error can leave most of the mask intact while changing the inferred endpoint.',8.1,S)
    finish(1)
def module(x,y,w,h,t,c):
    ax.add_patch(Polygon([(x,y+2),(x+w-5,y-3),(x+w,y+h+3),(x,y+h-2)],fc=c,ec='none'))
    center(x+w/2,y+h/2,t,8.2,'white',True)
def fig2():
    begin(194)
    for i,(title,tag,clr) in enumerate([('Instrument segmentation','80 sequences',B),('Tip localisation and contact classification','24 training videos',T)]):
        y=i*99
        panel(2,y+9,'ab'[i],title);line(1,y+19,488,y+19,G)
        for j in [2,1]:
            rect(3+j*2,y+26+j*2,43,43,L,'#A4AFBA',.7);ax.patches[-1].set_zorder(-2)
        tile(3,y+26,43,0);txt(3,y+84,tag,7.6,S)
        arrow(54,y+48,69,y+48);module(73,y+33,68,30,['Segmentation\nnetwork','Anchor-free\ndetector'][i],clr)
        arrow(145,y+48,161,y+48)
        tile(165,y+26,43,1 if not i else 0)
        if i:rect(187.5,y+28.5,9,9,'none','#FCCA44',1)
        center(186,y+84,['Binary mask','Box + class'][i],7.8,S)
        line(212,y+48,223,y+48,S,.75)
        dy=13 if i else 19
        line(223,y+48-dy,223,y+48+dy,S,.75)
        labs=['Leave one group out','Swap groups 2 and 3','Hold out 4 sequences per group'] if not i else ['Phantom: 1 video, 11,024 frames','Animal: 3 videos, 398 frames']
        offs=[-19,0,19] if not i else [-13,13]
        for v,n in zip(offs,labs):
            yy=y+48+v;arrow(223,yy,235,yy);txt(240,yy,n,8)
            line(364,yy,377,yy,S,.65)
        line(377,y+48-dy,377,y+48+dy,S,.75);arrow(377,y+48,389,y+48)
        rect(393,y+27,94,42,[PB,PT][i])
        center(440,y+41,['Dice','mAP'][i],9.7,clr,True)
        center(440,y+57,['By frame and video','By domain'][i],7.8,S)
    finish(2)
def fig3():
    begin(194);panel(2,9,'a','Human fluoroscopy');panel(2,105,'b','Class balance in the validation videos')
    for x,n in [(3,'Group'),(66,'Sequences'),(196,'Frames'),(390,'Median mask area')]:txt(x,30,n,8.2,S)
    for i,(n,m,t) in enumerate([(40,3094,.230789),(22,1327,1.076126),(18,862,.295067)]):
        y=48+i*17;txt(4,y,f'Group {i+1}',8.3)
        for x,w,k,q,c in [(66,88,n,40,B),(196,136,m,3094,T)]:
            rect(x,y-4,w*k/q,8,c);txt(x+w*k/q+6,y,f'{k:,}',8.4)
        center(424,y,f'{t:.3f}%',8.5)
    line(2,94,488,94)
    for i,(name,v,w) in enumerate([('Phantom',10612,412),('Animal',126,272)]):
        y=142+i*23;txt(3,y,name)
        q=v/(v+w);rect(57,y-6,q*218,12,B);rect(57+q*218,y-6,(1-q)*218,12,O)
        center(333,y,f'{v:,} ({q:.2%})',8.3);center(437,y,f'{w:,} ({1-q:.2%})',8.3)
    for x,t,c in [(333,'Class 0',B),(437,'Class 1',O)]:
        rect(x-22,117,7,7,c);txt(x-10,120.5,t,8.3,c,b=True)
    for j in range(5):
        x=57+218*j/4;line(x,176,x,179,S);center(x,186,str(25*j)+'%',7.7,S)
    line(57,176,275,176,S);finish(3)
def fig4():
    begin(205)
    data=[('a','Three-group holdout','V2 · 128 × 128 patches',
           [('U-Net',27.90),('U-Net + Transformer',22.66)]),
          ('b','Backbone comparison','V3 · 192 × 192 patches',
           [('U-Net',25.14),('SegViT',24.07),('SegFormer-B0',28.96)]),
          ('c','Single changes','V4 · 256 × 256 patches',
           [('Tuned baseline',33.23),('Three frames',31.31),('Miss penalty',32.01),('Soft clDice',31.26)])]
    for i,(tag,h,small,d) in enumerate(data):
        x=2+166*i;panel(x,9,tag,h);txt(x,26,small,8.15,S)
        for u in range(5):
            v=x+u*30;line(v,138,v,141,S)
            center(v+2 if not u else v,149,str(u*10),7.6,S)
        line(x,138,x+120,138,S)
        for j,(name,val) in enumerate(d):
            y=44+j*24
            txt(x,y,name,8.1);rect(x,y+6,3*val,6.5,[B,T,B][i])
            txt(x+3*val+4,y+9.3,f'{val:.2f}',8.1,K,b=True)
        center(x+60,162,'Mean Dice (%)',8,S)
    line(1,175,488,175)
    txt(2,189,'V3 tuning',8.6,K,b=True);txt(61,189,'SegFormer-B0',8.2)
    txt(132,189,'28.96%',8.3);arrow(166,189,188,189);txt(195,189,'33.23%',8.5,B,b=True)
    txt(241,189,'Joint changes to patch size, loss and learning rate',8.2,S)
    finish(4)
def fig5():
    begin(172)
    panel(2,9,'a','Cross-group segmentation');panel(282,9,'b','Pixel metrics at step 3,200')
    xx=np.array([43,109,175,241])
    for v in range(0,51,10):
        y=137-1.86*v;line(23,y,26 if v else 259,y,S,.55);txt(21,y,str(v),7.7,S,'right')
    txt(3,28,'Dice (%)',8,S)
    for x,n in zip(xx,['800','1,600','2,400','3,200']):center(x,147,n,7.8,S)
    center(142,163,'Training step',8.2,S)
    for j,(name,c,sty,vals) in enumerate([('3 → 2',B,'o',[20.88,22.92,23.38,24.35]),('2 → 3',T,'s',[44.76,41.68,43.78,44.42]),('Mean',K,'D',[32.82,32.30,33.58,34.38])]):
        yy=137-1.86*np.array(vals)
        ax.plot(xx,yy,lw=1.2,c=c)
        for u,v,n in zip(xx,yy,vals):mark(u,v,c,sty,5.2);center(u,v-7.6,f'{n:.2f}',7.55,c)
        x=76+63*j;mark(x,28,c,sty);txt(x+7,28,name,8.1,c)
        if j<2:mark(336+78*j,28,c,sty);txt(343+78*j,28,name,8.1,c)
    for u in [0,25,50,75,100]:
        x=332+1.42*u;line(x,134,x,137,S,.55);center(x,147,str(u),7.7,S)
    line(332,134,474,134,S,.55)
    for k,(key,l,r) in enumerate([('Precision',70.28,38.04),('Recall',14.75,49.87)]):
        y=66+k*47;txt(281,y,key,8.35)
        for v,clr,m,dy in [(l,B,'o',-8),(r,T,'s',8)]:
            x=332+1.42*v;line(332,y+dy,x,y+dy,clr,1.15);mark(x,y+dy,clr,m,6)
            txt(x+6,y+dy,f'{v:.2f}',8,clr)
    center(402,163,'Pixel score (%)',8.2,S);finish(5)
pairs=[(2,44,20,.5819201552,.2026502582),(2,51,46,.6944866419,.1593614983),
 (2,57,8,.7228386636,.1918400040),(2,60,76,.5264364253,.2070963864),
 (3,63,44,.0514106011,.7454690657),(3,70,37,.5861808963,.3578799261),
 (3,73,10,.8383933205,.3761933393),(3,78,3,.4516143084,.2938854643)]
def fig6():
    begin(215)
    panel(2,9,'a','Dice by held-out sequence');panel(319,9,'b','Group 3 averaging schemes')
    for j,(m,c,name) in enumerate([('o',B,'Within group'),('D',O,'Across groups')]):
        x=104+93*j;mark(x,26,c,m,5.8);txt(x+7,26,name,8.1,c)
    txt(2,44,'Group / ID',7.9,S);txt(78,44,'Frames',7.9,S,'right')
    rect(1,130,304,16,PO)
    for u in range(0,101,25):
        x=98+u*2;center(x,44,str(u),7.65,S);line(x,50,x,54,S,.55)
    line(98,50,298,50,S,.55)
    line(2,126,305,126)
    for j,(g,k,n,m,v) in enumerate(pairs):
        y=62+18*j+4*(j>=4)
        txt(4,y,f'{g} / {k}',8.3);txt(75,y,str(n),8,S,'right')
        p,q=98+200*m,98+200*v;line(p,y,q,y,D,1.25)
        mark(p,y,B,'o',6.5);mark(q,y,O,'D',6)
        txt(min(p,q)-6,y,f'{min(m,v):.1%}',7.45,K,'right')
        txt(max(p,q)+6,y,f'{max(m,v):.1%}',7.45)
    center(198,207,'Mean Dice (%)',8.2,S)
    for i,(lab,w,m,v) in enumerate([('Equal weight per frame',44/94,.3584,.5392),('Equal weight per sequence',.25,.4819,.4434)]):
        y=40+i*87
        txt(319,y,lab,8.4,K,b=True)
        rect(319,y+11,167,8,L);rect(319,y+11,167*w,8,'#596E80')
        txt(319,y+30,f'Sequence 63 weight: {w:.1%}',8.1,S)
        for j,(name,c,val,sty) in enumerate([('Within group',B,m,'o'),('Across groups',O,v,'D')]):
            mark(323,y+47+14*j,c,sty);txt(330,y+47+14*j,name,8.2,c)
            txt(484,y+47+14*j,f'{val:.2%}',8.6,c,'right',True)
    finish(6)
def fig7():
    begin(165)
    panel(2,9,'a','Direct detection in phantom video');panel(234,9,'b','Highest-scoring box per frame')
    for j,(name,n) in enumerate([('mAP50',.09947935003843),('mAP',.029444110182),('Class 0 AP',.05888579761),('Class 1 AP',.00000242275451)]):
        y=38+j*23
        txt(2,y,name,8.15);rect(54,y-4,1110*n,8,B)
        txt(61+1110*n,y,f'{n:.5f}' if j!=3 else '0.00000242',8.1)
    line(54,124,165,124,S)
    for u in [0,.05,.1]:
        x=54+1110*u;line(x,124,x,127,S);center(x,135,f'{u:.2f}',7.6,S)
    txt(2,154,'Animal videos: all four metrics were zero.',8.15,S)
    for x,l,c in [(234,'Matched',T),(304,'Low overlap',O),(396,'No detection','#A2B2C0')]:
        rect(x,26,7,7,c);txt(x+11,29.5,l,8)
    for j,(title,n,counts) in enumerate([('Phantom',11024,[3921,5521,1582]),('Animal',398,[0,0,398])]):
        y=59+j*49;txt(234,y,title,8.4);x=282
        for v,c in zip(counts,[T,O,'#A2B2C0']):
            w=204*v/n;rect(x,y-7,w,14,c);x+=w
        txt(282,y+18,'   /   '.join(f'{x:,}' for x in counts)+' frames',8.2)
    txt(234,154,'Match requires score ≥ 0.25, IoU ≥ 0.50 and the correct class.',7.95,S)
    finish(7)
if __name__=='__main__':
    for draw in [fig1,fig2,fig3,fig4,fig5,fig6,fig7]:draw()
