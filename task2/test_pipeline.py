"""Single CPU thread, temporary synthetic data only. Never reads validation images."""
from pathlib import Path
import sys, json, tempfile
import numpy as np
from source import ROOT,OUT,save
from detection_metrics import evaluate,iou,decode
from dataset import C,annotation,target
def basic():
    a=annotation('0 .40 .20 .1 .12')
    b=annotation('1 .20 .45 .01 .02')
    truth={'a':[a],'b':[b]}
    assert evaluate(truth,{'a':[a+[1]],'b':[b+[1]]},[0,1])['mAP']==1
    assert evaluate(truth,{'a':[b+[1]],'b':[a+[1]]},[0,1])['mAP']==0
    assert evaluate(truth,{'a':[],'b':[]},[0,1])['mAP']==0
    assert evaluate(truth,{'a':[[0,.8,.8,.1,.1,.99],a+[.7]],'b':[b+[1]]},[0,1])['mAP']==.75
    d=decode(target(b))
    assert len(d)==1 and d[0][0]==1 and iou(d[0][1:5],[b[1:]])[0]>.999
    for line in ['0 .5 .3 0 1','0 nan .3 .2 .8','2 .5 .4 .1 .9','0 .9 .7 .1']:
        try:annotation(line)
        except ValueError:continue
        raise AssertionError(line)
    print('PASS | 标签、框坐标、类别、AP、空预测')
def integration():
    import torch
    torch.set_num_threads(1)
    import train,report
    train.paused=lambda:False
    C.update(size=64,batch=2,detector_steps=2,refiner_steps=2)
    groups={k:[k+'_0',k+'_1'] for k in ('base','review','valid_phantom','valid_animal')}
    ids=[key for g in groups.values() for key in g]
    data=(np.random.default_rng(23).integers(0,256,(8,64,64),dtype='uint8'),
          dict(zip(ids,range(8))),groups,{k:[i%2,.4,.6,.05,.05] for i,k in enumerate(ids)})
    with tempfile.TemporaryDirectory(dir=OUT) as temp:
        p=Path(temp)
        train.ROOT=train.OUT=report.OUT=p
        train.run(data,'cpu','synthetic')
        before=(p/'done.json').read_bytes()
        assert (p/'REPORT.md').exists()
        train.run(data,'cpu','synthetic')
        assert before==(p/'done.json').read_bytes()
        assert all(json.loads(before)['result'][dom]['metrics']['dual2']['frames']==2 for dom in ('valid_phantom','valid_animal'))
        net=train.Detector()
        x=torch.zeros(1,1,384,384)
        with torch.no_grad():
            z=net(x)
            assert tuple(z.shape)==(1,10,96,96)
            assert torch.isfinite(train.Corrector(True)(x,z)[0][-1]).all()
    save(OUT/'test.json',dict(cpu=True,temporary=True,checkpoint_reload=True,shape384=True,ap_tests=True))
    print('PASS | CPU 合成数据全流程与断点重载，临时模型已删除')
if __name__=='__main__':
    basic()
    if '--basic' not in sys.argv:integration()
