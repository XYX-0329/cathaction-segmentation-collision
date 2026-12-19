"""Class-aware detection AP. Detections are [class,cx,cy,w,h,score], normalized."""
import numpy as np

def iou(box,boxes):
    boxes=np.asarray(boxes,dtype='f').reshape(-1,4)
    box=np.asarray(box,dtype='f')
    tl=np.maximum(box[:2]-box[2:]/2,boxes[:,:2]-boxes[:,2:]/2)
    br=np.minimum(box[:2]+box[2:]/2,boxes[:,:2]+boxes[:,2:]/2)
    cross=np.maximum(br-tl,0).prod(1)
    return cross/np.maximum(1.e-12,box[2:].prod()+boxes[:,2:].prod(1)-cross)

def decode(p,cap=20):
    # Two class-specific heatmaps, each with its own box parameters.
    output=[]
    for c,a in enumerate(p):
        heat=a[0]
        pad=np.pad(heat,1)
        H,W=heat.shape
        peak=np.maximum.reduce([pad[i:i+H,j:j+W] for i in range(3) for j in range(3)])
        y,x=np.nonzero((heat==peak)&(heat>=0.001))
        keep=[]
        for j in np.argsort(-heat[y,x],kind='stable')[:100]:
            v,u=y[j],x[j]
            score,dx,dy,w,h=map(float,a[:,v,u])
            box=[(u+dx)/W,(v+dy)/H,w,h]
            if min(w,h)<=0 or (keep and iou(box,keep).max()>.45):continue
            keep.append(box)
            output.append([c,*box,score])
            if len(keep)==cap:break
    return sorted(output,key=lambda d:-d[-1])[:cap]

def evaluate(truth,pred,classes):
    if set(truth)!=set(pred) or not truth:raise ValueError('预测与标注帧数不符')
    thresholds=np.arange(10)*.05+.50
    result={}
    for cls in classes:
        gt={k:[b[1:] for b in v if b[0]==cls] for k,v in truth.items()}
        n=sum(map(len,gt.values()))
        det=sorted(((d[5],k,d[1:5]) for k,ds in pred.items() for d in ds if d[0]==cls),key=lambda d:(-d[0],d[1]))
        if not n:
            result[str(cls)]={'targets':0,'AP50':None,'AP':None}
            continue
        hits=np.zeros((len(det),10),np.uint8)
        touched={}
        for i,(_,key,box) in enumerate(det):
            if not gt[key]:continue
            overlap=iou(box,gt[key])
            if overlap.max()<.5:continue
            if key not in touched:touched[key]=np.zeros((10,len(overlap)),bool)
            available=np.where(touched[key],-1,overlap[None,:])
            j=available.argmax(1)
            ok=np.flatnonzero(available[np.arange(10),j]>=thresholds-1.e-7)
            hits[i,ok]=1
            touched[key][ok,j[ok]]=True
        tp=np.cumsum(hits,axis=0)
        ap=[]
        for col in tp.T:
            pr=col/np.arange(1,len(col)+1)
            envelope=np.r_[np.maximum.accumulate(pr[::-1])[::-1],0.]
            idx=np.searchsorted(col/n,np.arange(101)/100.,side='left')
            ap.append(float(envelope[idx].mean()))
        result[str(cls)]={'targets':n,'AP50':ap[0],'AP':float(np.mean(ap))}
    defined=[r for r in result.values() if r['targets']]
    if not defined:raise ValueError('验证集无任何有效标注')
    return {'mAP50':float(np.mean([r['AP50'] for r in defined])),
            'mAP':float(np.mean([r['AP'] for r in defined])),'classes':result,'frames':len(truth)}
