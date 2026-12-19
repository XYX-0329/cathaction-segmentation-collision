"""Private rendering test, synthetic fixtures in a temporary tree. Never published."""
from figures import *
import tempfile,figures,evidence
def smoke():
    from detection_metrics import evaluate
    truth={'a':[0,.3,.4,.2,.2],'b':[1,.6,.2,.2,.2]}
    pred={k:[g+[.8]] for k,g in truth.items()}
    assert precision_curve(truth,pred,0)[1].mean()==1
    assert precision_curve(truth,{'a':[],'b':[]},0)[1].mean()==0
    with tempfile.TemporaryDirectory(dir=HERE) as s:
        p=Path(s);figures.P=p;figures.T=p;evidence.P=p
        from combine import validate_row
        sys.path.insert(0,str(P))
        from scoring import compare
        (p/'data/cache').mkdir(parents=True)
        (p/'checks').mkdir()
        (p/'runs').mkdir()
        rng=np.random.default_rng(24)
        total=[]
        y=np.zeros((512,512),bool);y[50:405,200:216]=True
        raw=[]
        for g in [1,2,3]:
            folder=p/f'runs/fold_{g}'
            (folder/'pred').mkdir(parents=True)
            np.save(p/f'data/cache/g{g}.npy',np.stack([np.stack([rng.integers(0,256,(512,512),dtype=np.uint8),y*255]) for _ in range(4)]))
            pm=[]
            for i in range(4):
                m=np.array([np.roll(y,3-j//4,axis=1) for j in range(13)])
                m[7:10]=m[0];m[5]=np.roll(y,i*2,axis=1)
                pm.append(np.packbits(m,axis=-1));rec=compare(m,y)
                r=dict(group=g,index=i,series=10*g+i,empty=0,duplicate=0,**rec)
                validate_row(r);raw.append(r)
            np.save(folder/'pred/00000.npy',np.stack(pm))
        summ=[];edits=[]
        for g in [1,2,3]:
            for m in ['base']+[x+str(i) for x in ['self','dual','add','shift'] for i in [1,2,3]]:
                summ.append(dict(method=m,group=g,**{k:float(rng.uniform(.4,.8)) for k in ['dice','iou','miou','precision','recall','specificity','accuracy']}))
                edits.append(dict(group=g,method=m,**{k:int(rng.integers(1,3500)) for k in ['recovered','lost','removed_fp','new_fp']}))
        seg=(summ,edits,raw)
        scores=[];err=[];curves={}
        for d in DOMS:
            loc=p/'runs'/d;loc.mkdir()
            (loc/'metrics.json').write_text(json.dumps(dict(cases={'gain':'a','loss':'b'},counts={'gain':20,'loss':40})))
            for kind in ['gain','loss']:Image.new('RGB',(1152,418),'#90a0a5').save(loc/(kind+'.png'))
            for m in ['base','dual1','dual2','dual3','self1','self2','self3']:
                scores.append(dict(domain=d,method=m,n=11024,**{k:float(rng.random()) for k in ['mAP','mAP50','AP0','AP1']}))
                if m in ('base','self2','dual2'):
                    err.append(dict(domain=d,method=m,**{k:1000 for k in ['hit','location','class_error','miss']}))
                    for c in [0,1]:
                        a=np.linspace(0,1,101);curves[d,c,m]=(a,1-a**rng.uniform(.6,2))
        det=(scores,err,curves);tag='排版测试  /  无实验数据'
        with PdfPages(HERE/'check/panels.pdf') as pdf:
            for i,f in enumerate([seg_page(seg,tag),robust(seg,tag,p),seg_cases(seg,tag),detection_page(det,tag),pr_page(det,tag),det_error(det,tag)]):
                text(f,550,310,'LAYOUT TEST   /   SYNTHETIC',27,'#a74d40',True,'center',alpha=.48)
                export(f,'test'+str(i),pdf,p,i)
if __name__=='__main__':smoke()
