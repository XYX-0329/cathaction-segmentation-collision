"""Re-read saved predictions, produce AP curves' summaries and paired examples."""
import json,csv
import numpy as np
from PIL import Image,ImageDraw
from source import OUT,write,save
from detection_metrics import evaluate,iou
from dataset import C
METHODS=['base','self1','self2','self3','dual1','dual2','dual3']
def hit(boxes,truth):
    if not boxes or boxes[0][5]<.25 or boxes[0][0]!=truth[0]:return 0
    return int(iou(boxes[0][1:5],[truth[1:]])[0]>=.5)
def render(frame,g,items,path):
    im=Image.fromarray(frame).convert('RGB')
    n=im.width
    sheet=Image.new('RGB',(3*n,n+34),'#112d40')
    draw=ImageDraw.Draw(sheet)
    for i,m in enumerate(['base','self2','dual2']):
        sheet.paste(im,(i*n,34))
        top=items[m][:1]
        text=f'{m}   GT {g[0]}'
        if top:text+=f'    Pred {top[0][0]}   score {top[0][-1]:.3f}'
        draw.text((i*n+8,9),text,fill='white')
        for row,color in [(g,'#34efba')]+[(v,'#ff9448') for v in top]:
            x,y,w,h=np.array(row[1:5])*n
            draw.rectangle((i*n+x-w/2,34+y-h/2,i*n+x+w/2,34+y+h/2),outline=color,width=2)
    sheet.save(path)
def report(data,domain,sig,check):
    frames,index,groups,targets=data
    keys=groups[domain]
    info={}
    for lo in range(0,len(keys),100):
        check()
        rec=json.loads((OUT/domain/f'{lo:05d}.json').read_text())
        assert rec['sig']==sig and list(rec['predictions'])==keys[lo:lo+100]
        info.update(rec['predictions'])
    assert list(info)==keys
    for values in info.values():
        assert set(values)==set(METHODS)
        for boxes in values.values():
            assert len(boxes)<=5
            for d in boxes:
                assert len(d)==6 and d[0] in (0,1) and all(0<=p<=1 for p in d[1:]) and min(d[3:5])>0
    truth={k:[targets[k]] for k in keys}
    scores={}
    for m in METHODS:
        check()
        scores[m]=evaluate(truth,{k:info[k][m] for k in keys},C['classes'])
    cases={};counts={'gain':0,'loss':0,'same':0}
    with (OUT/domain/'paired.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['frame','class','self2_hit','dual2_hit','change'])
        for k in keys:
            a,b=[hit(info[k][m],targets[k]) for m in ('self2','dual2')]
            tag='gain' if b>a else ('loss' if b<a else 'same')
            w.writerow([k,targets[k][0],a,b,tag]);counts[tag]+=1
            if tag!='same' and tag not in cases:
                cases[tag]=k
                render(frames[index[k]],targets[k],info[k],OUT/domain/(tag+'.png'))
    record={'metrics':scores,'delta':scores['dual2']['mAP']-scores['self2']['mAP'],'cases':cases,'counts':counts}
    save(OUT/domain/'metrics.json',record)
    return record
def finish(result):
    lines=['# CATHACTION · 尖端定位与碰撞状态检测','',
           '本地复现，仅在公开验证清单上评估。主比较为体模验证集第 2 轮双模型减自主修正的 mAP，动物数据单独报告。两类使用原始编号，未凭类别频率推断碰撞与正常的对应关系。','',
           '先按类别做非极大值抑制，IoU 阈值 0.45，每帧最多保留 5 个候选。每类按置信度排序，与同帧同类真值一对一匹配。在 IoU 0.50 至 0.95 的十个阈值、101 个召回点上插值计算 AP，再对类别取平均。此为本地预设口径。','']
    for domain,r in result.items():
        name='体模验证' if domain=='valid_phantom' else '动物跨域验证'
        lines.extend([f"## {name} · {r['metrics']['base']['frames']} 帧",'',f"第 2 轮 mAP 差值为 {r['delta']:+.5f}。",'','|方法|mAP|mAP50|类别 0 AP|类别 1 AP|','|---|---:|---:|---:|---:|'])
        for m,s in r['metrics'].items():
            ap=['—' if s['classes'][c]['AP'] is None else format(s['classes'][c]['AP'],'.5f') for c in ['0','1']]
            lines.append(f"|{m}|{s['mAP']:.5f}|{s['mAP50']:.5f}|{ap[0]}|{ap[1]}|")
        a=r['counts']
        lines+=['',f"另看最高分框，要求同类、置信度至少 0.25 且 IoU 至少 0.50。双模型多命中 {a['gain']} 帧，丢失 {a['loss']} 帧，状态不变 {a['same']} 帧。这个计数仅用于选择案例。",'']
        for tag,label in [('gain','改善'),('loss','退步')]:
            if tag in r['cases']:lines+= [f"{label}示例取文件名排序首例 {r['cases'][tag]}。绿色为标注，橙色为最高分预测。",'',f"![{label}]({domain}/{tag}.png)",'']
            else:lines+= [f'按上述条件没有{label}示例。','']
    lines+=['## 局限','', '体模验证仅覆盖一个视频，动物验证覆盖三个视频。连续帧相关，验证集内可能存在重复，不将帧视为独立受试者。复核网络增加了参数量，差异不能全部归因于交互。禁止将结果用于术中决策。','', '[数据划分记录](audit.json) · [数据来源](https://huggingface.co/datasets/airvlab/CathAction) · [Huang et al., CathAction](https://arxiv.org/abs/2408.13126)']
    write(OUT/'REPORT.md','\n'.join(lines)+'\n')
