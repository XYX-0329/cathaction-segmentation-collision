from layout import *
def design(tag):
    f=start('01    /    研究设计','第二个模型复核后，器械分割和尖端检测会改善吗？','两项任务分别训练。每项从同一份初始预测出发，比较自主修正与双模型复核。','研究设计参考 CathAction 图 1、表 IV–V 与 PRISM 图 1–3。框图对应本机实现，两个任务不共享权重。',tag)
    panel(f,40,161,'A','Task 1   器械分割')
    panel(f,40,284,'B','Task 2   尖端定位与碰撞状态')
    for y,a,b,c in [(184,('人体 X 光图像','5,283 帧  /  80 个序列'),('按三个前缀组轮流留出','开发组互相生成折外预测'),('分割血管内器械','以组等权 Dice 衡量重叠')),(307,('体模与动物 X 光图像','46,506 帧  /  36 个视频'),('体模训练，按视频隔离','体模验证与动物验证分开'),('定位尖端并判别类别','以体模 mAP 为主指标'))]:
        for x,w,p,k in [(40,278,a,BLUE),(377,360,b,TEAL),(798,314,c,BLUE)]:
            nodes(f,x,y,w,72,*p,k)
        arrow(f,323,y+36,371,y+36);arrow(f,743,y+36,792,y+36)
    panel(f,40,412,'C','成对比较   /   每张图的初始预测一致')
    nodes(f,40,444,182,74,'初始模型 A','第 0 轮',BLUE)
    for j,(m,c) in enumerate([('自主网络直接修正',BLUE),('复核网络 B 提议，修正网络决定采纳幅度',TEAL)]):
        y=456+51*j
        arrow(f,228,481,272,y)
        rect(f,274,y-20,331,40,LIGHT if not j else MINT)
        text(f,440,y,m,12.6,c,True,'center')
        for n,x in enumerate([657,818,979],1):
            arrow(f,610 if n==1 else x-39,y,x-4,y)
            rect(f,x,y-20,120,40,c if n==2 else LIGHT)
            text(f,x+60,y,f'第 {n} 轮'+('  主比较' if n==2 else ''),12,'white' if n==2 else c,True,'center')
    note(f,'第 2 轮双模型得分减去自主修正得分。正值表示双模型更高，第 1、3 轮只用于观察变化。')
    return f
def cohort(tag):
    f=start('02    /    样本与隔离','两项任务如何划分训练数据和验证数据？','图像来自连续视频。分割以文件名前缀分组，检测以源视频隔离。两种分组都不能当作独立患者数。','来源为本机数据验收记录和官方清单。检测训练帧数为模型输入去重前的数量，完整解码后另行记录。',tag)
    panel(f,40,161,'A','分割  /  每次留出一组')
    panel(f,611,161,'B','检测  /  训练集移除视频 0')
    line(f,579,155,579,512)
    r=read(P/'checks/dataset.json')
    grid(f,40,191,[115,88,114,96,97],['前缀组','序列','帧数','空掩膜','占比'],[[f'组 {i}',r['group_sequences'][i],f"{n:,}",[56,2,0][int(i)-1],f"{n/5283:.1%}"] for i,n in r['group_frames'].items()],33)
    counts=read(T/'runs/split_preview.json')['before_hash_filter']
    lab=['检测器训练','修正器训练','体模验证','动物验证']
    grid(f,611,191,[135,68,96,101,101],['用途','视频','帧数','类别 0','类别 1'],[[n,v['videos'],f"{v['frames']:,}",f"{v['classes']['0']:,}",f"{v['classes']['1']:,}"] for n,v in zip(lab,counts.values())],33)
    panel(f,40,366,'C','按原始图像核对重复与空标注')
    for j,(n,s) in enumerate([('5,214','不同灰度图'),('69 对','重复图、不同掩膜'),('58','空掩膜')]):
        x=41+j*173
        text(f,x,413,n,23,TEAL,True);text(f,x,447,s,12,SUB)
    text(f,41,491,'保留原始配对，另算剔除重复帧和剔除空标注的结果。',12.5)
    panel(f,611,396,'D','两份体模清单重叠 704 帧')
    for i,(n,s) in enumerate([('35,788','原训练清单'),('709','剔除同源帧'),('35,079','剩余训练帧')]):
        x=610+176*i
        text(f,x+68,447,n,22,ORANGE if i==1 else TEAL,True,'center')
        text(f,x+68,484,s,12,SUB,False,'center')
        if i!=2:arrow(f,x+137,448,x+170,448)
    note(f,'体模验证的 11,024 帧来自同一视频。跨域验证单列 3 个动物视频，不把连续帧当作独立样本做显著性检验。')
    return f
def dataset_figure(tag,out):
    f=start('03    /    数据特征','器械像素稀少，检测类别的占比随数据域变化','左侧展示前景最接近非空帧中位数的一张分割样本。右侧统计每个文件名前缀组和两个检测验证域。','器械标注以绿色叠加，只用于展示。右下采用原始类别编号，不依据频率推断碰撞语义。',tag)
    data=rows(P/'checks/pairs.csv')
    fg=np.array([int(r['foreground']) for r in data])
    k=int(np.argmin(abs(fg-np.median(fg[fg>0]))))
    g=int(data[k]['group']);idx=sum(r['group']==str(g) for r in data[:k])
    a=np.load(P/f'data/cache/g{g}.npy',mmap_mode='r')[idx]
    image=np.repeat(a[0][:,:,None],3,axis=2)
    image[a[1]>0]=[5,219,155]
    panel(f,40,161,'A','人体 X 光与人工标注')
    pic(f,40,192,350,350,image)
    text(f,41,565,f'组 {g}  /  索引 {idx}    ·    前景 {fg[k]:,} 像素',12)
    panel(f,433,161,'B','每帧前景像素占比的分布')
    ax=axes(f,506,194,565,121)
    vals=[fg[[r['group']==str(j) for r in data]]/512**2*100 for j in (1,2,3)]
    z=ax.boxplot(vals,orientation='horizontal',patch_artist=True,showfliers=True,medianprops=dict(color=INK,lw=2),boxprops=dict(facecolor='#a1d9cd',edgecolor=TEAL),flierprops=dict(marker='.',ms=2.4,alpha=.3,color=GRAY),whiskerprops=dict(color=GRAY),capprops=dict(color=GRAY))
    ax.set_yticks([1,2,3],['组 1','组 2','组 3']);ax.invert_yaxis();ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=1))
    text(f,434,357,'箱体为四分位间距，须线至 1.5 倍四分位间距内的最远值。',11.5,SUB)
    panel(f,433,398,'C','验证集类别构成')
    info=read(T/'runs/split_preview.json')['before_hash_filter']
    for i,name in enumerate(['valid_phantom','valid_animal']):
        d=info[name];r=d['classes']['0']/d['frames']
        y=443+i*62
        text(f,435,y,['体模','动物'][i],13)
        rect(f,493,y-11,433*r,22,BLUE);rect(f,493+433*r,y-11,433*(1-r),22,TEAL)
        text(f,943,y,f"{r:.1%}  /  {1-r:.1%}",12.5)
    rect(f,493,547,11,11,BLUE);text(f,512,552,'类别 0',12)
    rect(f,596,547,11,11,TEAL);text(f,615,552,'类别 1',12)
    table(out/'composition.csv',[dict(group=j+1,n=len(v),p25=np.percentile(v,25),median=np.median(v),p75=np.percentile(v,75),unit='percent') for j,v in enumerate(vals)])
    return f
def training(tag,out):
    f=start('04    /    训练监测','各训练阶段的损失如何变化？','每条线对应一个训练阶段，点为上次记录以来的平均损失。两种修正网络的目标函数不同，只看各自趋势。','来源为本机 events.jsonl。仅供运行诊断，不据此选择外层验证表现最好的轮次。',tag)
    e=events(P/'runs/events.jsonl')
    a=[r for r in e if r['event']=='训练中']
    records={(r['fold'],r['model'],r['step']):r for r in a}
    table(out/'training.csv',[{k:r[k] for k in ['fold','model','step','total','loss','seconds_per_step']} for r in records.values()])
    for i,(key,tit,n) in enumerate([('initial','初始分割',800),('self','自主修正',600),('dual','双模型修正与复核',600)]):
        x=40+365*i;panel(f,x,166,'ABC'[i],tit)
        ax=axes(f,x+49,213,270,218)
        for g,col in enumerate((TEAL,BLUE,ORANGE),1):
            readouts=sorted((s,r['loss']) for (fold,m,s),r in records.items() if m==key and fold==g)
            if readouts:ax.plot(*zip(*readouts),lw=2,marker='o',ms=4,color=col,label=f'组 {g} 留出')
        ax.set_xlim(-.04*n,1.04*n);ax.set_xticks(np.arange(0,n+1,200));ax.set_xlabel('优化步数')
        if ax.lines:ax.legend(loc='upper right',fontsize=10)
        else:ax.text(.5,.5,'等待该阶段的训练日志',ha='center',transform=ax.transAxes)
    text(f,40,507,'分割训练预算',14,TEAL,True)
    text(f,195,507,'每折 3 个初始模型 × 800 步，2 个修正模型 × 600 步。三折合计 10,800 步。',14)
    note(f,'双模型的损失包含复核建议的辅助项。损失下降只能说明优化在进行，留出数据上的 Dice 才回答分割是否改善。')
    return f
def drive_page(out):
    a,b=drive()
    tag='独立实验    /    DRIVE 五折已完成'
    f=start('附录    /    DRIVE 眼底血管','从眼底血管实验看双模型纠错的取舍','仅展示 DRIVE 的 20 张折外验证图。图中分数不计入 CATHACTION，二者使用不同数据和独立训练的参数。','来源为 DRIVE 的 paired.csv 和 metrics.csv。逐图等权，5 折各 4 张。未使用眼底测试集标注。',tag)
    def val(k,r,t):
        return mean(float(s[t]) for s in b if s['group']==(k if r else 'base') and int(s['round'])==r)
    panel(f,40,162,'A','平均 Dice 随修正轮数的变化')
    pointlegend(f,['self','dual'],273,188)
    ax=axes(f,104,215,380,119)
    labels=['self','dual']
    trace(ax,{k:[val(k,i,'dice') for i in range(4)] for k in labels},labels)
    panel(f,40,398,'B','第 2 轮的精确率与召回率')
    keys=['precision','recall','thin_recall']
    grid(f,40,421,[130,111,110,133],['方案','精确率','召回率','细血管召回'],[[CN[k]]+[f"{val(k,i,m):.4f}" for m in keys] for k,i in [('base',0),('self',2),('dual',2)]],33,[2])
    panel(f,578,162,'C','20 张图的第 2 轮配对差值')
    a=sorted(a,key=lambda r:-float(r['delta']))
    v=np.array([float(r['delta']) for r in a])
    ax=axes(f,636,203,456,311)
    ax.grid(False);ax.axvline(0,lw=.9,color=GRAY)
    ax.barh(range(len(a)),v,height=.68,color=[TEAL if s>0 else ORANGE for s in v])
    ax.set_yticks(range(len(a)),[r['image'] for r in a],fontsize=9.2)
    ax.set_ylim(19.8,-.8);ax.set_xlim(-.024,.025)
    ax.set_xticks([-.02,-.01,0,.01,.02])
    text(f,852,558,'双模型 Dice 减自主修正 Dice',12,SUB,False,'center')
    text(f,42,576,f'平均差 {np.mean(v):+.5f}     /     {sum(v>0)} 张提高，{sum(v<0)} 张下降',12.5,TEAL,True)
    table(out/'drive_pairs.csv',a)
    return f

def seg_page(seg,tag):
    summ,edits,raw=seg
    groups=sorted({r['group'] for r in summ})
    def val(m,k='dice'):return mean(s[k] for s in summ if s['method']==m)
    f=start('05    /    分割主结果','复核对分割精度和漏检有什么影响？',f'已验收 {len(groups)} 组，共 {len(raw):,} 帧。各组先逐帧平均，再对已验收组等权。第 2 轮为预设主比较。','横轴为修正轮数。D 图为两轮修改次数之和，同一像素反复修改会重复计数。所有结果均为内部验证。',tag)
    panel(f,40,163,'A','分割重叠度  /  Dice')
    panel(f,603,163,'B','第 2 轮差值  /  各组与组均值')
    pointlegend(f,['self','dual','add','shift'],52,192,110)
    ax=axes(f,107,219,401,96)
    labels=['self','dual','add','shift']
    trace(ax,{k:[val('base')]+[val(k+str(i)) for i in (1,2,3)] for k in labels},labels)
    ax=axes(f,686,203,380,112)
    ds=[mean(float(r['delta']) for r in raw if int(r['group'])==g) for g in groups]
    v=ds+[mean(ds)]
    lim=max(.0001,max(map(abs,v)))*1.52
    ax.axvline(0,lw=1,c=GRAY)
    for j,d in enumerate(v):
        ax.plot([0,d],[j,j],lw=2,c=TEAL if d>=0 else ORANGE)
        ax.scatter(d,j,marker='D' if j==len(v)-1 else 'o',s=38,color=TEAL if d>=0 else ORANGE,zorder=3)
        ax.text(d+(.04 if d>=0 else -.04)*lim,j,f'{d:+.5f}',ha='left' if d>=0 else 'right',va='center',fontsize=10)
    ax.set_xlim(-lim,lim);ax.set_ylim(len(v)-.55,-.55);ax.set_xticks([])
    ax.set_yticks(range(len(v)),[f'组 {g}' for g in groups]+['均值'])
    panel(f,40,377,'C','固定阈值 0.50 的分割指标')
    grid(f,40,401,[120,90,90,98,98],['模型','Dice','IoU','精确率','召回率'],[[name]+[nice(val(k,m)) for m in ['dice','iou','precision','recall']] for k,name in [('base','初始'),('self2','自主 2'),('dual2','双模型 2')]],30,[2],12)
    panel(f,603,377,'D','每帧修改的像素数  /  第 1、2 轮累计')
    ax=axes(f,660,413,423,78)
    for i,k in enumerate(['self','dual']):
        y=[sum(r[m] for r in edits if r['method'] in (k+'1',k+'2'))/len(raw) for m in ['recovered','lost','removed_fp','new_fp']]
        ax.bar(np.arange(4)+.34*(i-.5),y,.32,color=PAL[k])
    ax.set_xticks(np.arange(4),['补回','误删','清除误检','新增误检'])
    note(f,f'第 2 轮双模型与自主修正的 Dice 差值为 {mean(ds):+.5f}。精确率和召回率在组内汇总像素后计算。')
    return f
def robust(seg,tag,out):
    summ,edits,raw=seg
    groups=sorted({r['group'] for r in summ})
    f=start('06    /    稳健性与消融','换一种汇总方式，主比较的方向是否一致？','每一行都比较同一批帧的两种修正方式。连拍图像相关，序列分布只作描述，不用帧数推算置信区间。','前景 IoU 即 Jaccard。mIoU 是前景与背景 IoU 的平均。空标注且预测为空时 Dice 和前景 IoU 计 1。',tag)
    panel(f,40,165,'A','第 2 轮差值的敏感性分析')
    body=[];csvout=[]
    for label,flag in [('组等权',None),('帧等权','weighted'),('剔除空标注','empty'),('剔除重复帧','duplicate')]:
        v=[r for r in raw if flag in (None,'weighted') or not int(r[flag])]
        d=mean(float(r['delta']) for r in v) if flag=='weighted' else mean(mean(float(r['delta']) for r in v if int(r['group'])==g) for g in groups)
        body.append([label,f'{len(v):,}',f'{d:+.5f}'])
        csvout.append(dict(analysis=label,n=len(v),delta=d))
    table(out/'seg_sensitivity.csv',csvout)
    grid(f,40,194,[162,106,128],['方案','帧数','Dice 差值'],body,32,[0])
    panel(f,487,165,'B','每个点代表一个序列的平均 Dice 差值')
    ax=axes(f,553,201,520,118)
    ax.axvline(0,c=GRAY,lw=1)
    ser=[]
    for j,g in enumerate(groups):
        part=[r for r in raw if int(r['group'])==g]
        vs=[]
        for s in sorted({r['series'] for r in part},key=int):
            d=[float(r['delta']) for r in part if r['series']==s]
            ser.append(dict(group=g,series=s,n=len(d),delta=mean(d)));vs.append(mean(d))
        ax.scatter(vs,np.random.default_rng(g).uniform(-.2,.2,len(vs))+j,s=23,alpha=.75,c=[TEAL if v>=0 else ORANGE for v in vs])
    ax.set_yticks(range(len(groups)),[f'组 {g}' for g in groups]);ax.set_ylim(len(groups)-.55,-.55);ax.margins(x=.1)
    table(out/'seg_sequences.csv',ser)
    panel(f,40,386,'C','主比较与辅助对照')
    values=[]
    for key,name in [('self2','自主修正 2'),('dual2','双模型 2'),('add2','只补画 2'),('shift2','提示错位 2')]:
        values.append([name]+[nice(mean(r[k] for r in summ if r['method']==key)) for k in ['dice','iou','miou','precision','recall','specificity','accuracy']])
    grid(f,40,411,[185,120,123,124,131,124,130,135],['方法','Dice','前景 IoU','mIoU','精确率','召回率','特异度','准确率'],values,32,[1])
    return f
def seg_cases(seg,tag):
    raw=seg[-1]
    f=start('07    /    分割案例','在哪些图像上，复核改变了分割结果？','优先选非空且非重复的极端案例，退步只发生在空标注时另注明。绿色为正确检出，橙色为误检，蓝色为漏检。','案例按差值极端值选择，仅用于定位错误。最右列放大双模型误差图，中心取自主与双模型分歧最密集的 128 × 128 窗口。',tag)
    for j,t in enumerate(['X 光原图','人工标注','初始分割','自主修正 2','双模型 2','双模型局部']):
        text(f,126+j*181,159,t,13,INK,True,'center')
    for j,(label,sign) in enumerate([('改善',1),('退步',-1)]):
        y=178+j*207
        candidates=[r for r in raw if not int(r['empty']) and not int(r['duplicate']) and float(r['delta'])*sign>0]
        if sign==-1 and not candidates:
            candidates=[r for r in raw if int(r['empty']) and not int(r['duplicate']) and float(r['delta'])<0]
            label='退步（空标注）'
        if not candidates:
            text(f,40,y+80,f'没有符合条件的{label}案例。',15);continue
        r=max(candidates,key=lambda r:sign*float(r['delta']))
        g,i=int(r['group']),int(r['index'])
        x,m=np.load(P/f'data/cache/g{g}.npy',mmap_mode='r')[i]
        gt=m>0
        masks=np.unpackbits(np.load(P/f'runs/fold_{g}/pred/{i//4*4:05d}.npy')[i%4,[0,2,5]],axis=-1).astype(bool)
        a=[x,m]
        for mask in masks:
            frame=np.repeat(x[:,:,None],3,axis=2);frame[mask & gt]=[7,220,157];frame[mask&~gt]=[255,130,55];frame[~mask & gt]=[72,160,255];a.append(frame)
        diff=(masks[1]^masks[2]).astype('i')
        full=np.pad(diff.cumsum(0).cumsum(1),((1,0),(1,0)))
        win=full[128:,128:]-full[128:,:-128]-full[:-128,128:]+full[:-128,:-128]
        v,u=np.unravel_index(win.argmax(),win.shape)
        a.append(a[-1][v:v+128,u:u+128])
        for t,img in enumerate(a):
            ax=pic(f,40+t*181,y,165,165,img)
            if t in (3,4):ax.add_patch(Rectangle((u-.5,v-.5),128,128,ec='#ffe155',fc='none',lw=1))
        text(f,40,y+182,f"{label}    组 {g}  /  索引 {i}     自主 {float(r['self2']):.4f}      双模型 {float(r['dual2']):.4f}      差值 {float(r['delta']):+.5f}",12,TEAL if not j else ORANGE,True)
    return f

DOMS=['valid_phantom','valid_animal']
def detection_page(det,tag):
    scores,errs,curves=det
    f=start('08   /   尖端检测','复核能否同时改善尖端定位和状态判别？','按体模与动物数据分开计算。主结果为体模第 2 轮 mAP 差值，动物数据只用于观察跨域表现。','每帧最多保留 5 个框。AP 按 101 个召回点插值，mAP 对两类和 10 个 IoU 阈值等权平均。',tag)
    for i,domain in enumerate(DOMS):
        x=40+552*i
        sub={r['method']:r for r in scores if r['domain']==domain}
        panel(f,x,164,'AB'[i],('体模验证' if i==0 else '动物验证')+f"   /   {sub['base']['n']:,} 帧")
        pointlegend(f,['self','dual'],x+263,190)
        ax=axes(f,x+62,210,425,111)
        trace(ax,{k:[sub[m]['mAP'] for m in ['base',k+'1',k+'2',k+'3']] for k in ['self','dual']},['self','dual'])
        vals=[[m]+[f"{sub[k][p]:.4f}" for p in ('mAP','mAP50','AP0','AP1')] for k,m in [('base','初始'),('self2','自主 2'),('dual2','双模型 2')]]
        grid(f,x,379,[112,99,107,101,101],['方法','mAP','mAP50','类 0 AP','类 1 AP'],vals,31,[2],12)
        text(f,x,524,f"双模型减自主修正    {sub['dual2']['mAP']-sub['self2']['mAP']:+.5f}",13,TEAL,True)
    note(f,'类别编号沿用数据包。未核实 0 和 1 的语义对应关系前，不把分类别 AP 解读为特定碰撞状态。',561)
    return f
def pr_page(det,tag):
    scores,errs,curves=det
    f=start('09   /   检测阈值','当召回率提高时，精确率如何变化？','每条曲线使用同类一对一匹配，IoU 至少 0.50。横轴为召回率，纵轴为插值精确率。','按 101 个位置取精度包络，未达到的召回率对应精度为 0。此图对应 AP50，不等同于跨阈值 mAP。',tag)
    pointlegend(f,['base','self','dual'],805,107,98)
    for i,d in enumerate(DOMS):
        for c in [0,1]:
            x,y=40+552*c,160+i*218
            panel(f,x,y,'ABCD'[2*i+c],('体模' if not i else '动物')+f'   /   类别 {c}')
            ax=axes(f,x+50,y+31,440,136)
            for m,k,style in [('base','base',':'),('self2','self','--'),('dual2','dual','-')]:
                q,v=curves[d,c,m];ax.step(q,v,where='pre',color=PAL[k],linestyle=style,lw=2)
                if k=='dual':text(f,x+492,y,f'双模型 AP50   {np.mean(v):.4f}',12,TEAL,True,'right')
            ax.set_xlim(0,1);ax.set_ylim(-.015,1.02);ax.set_yticks([0,.5,1])
    return f
def det_error(det,tag):
    _,err,_=det
    f=start('10   /   检测案例','复核改变了哪些最高分框？','以置信度 0.25 为界。无框计为未检出，有框先核对位置，再核对类别。下方计数与全阈值 AP 分开解释。','案例为各域按文件名排序的首次改善或退步。绿色为人工标注，橙色为预测。框中心距离仅在有框时统计，见 det_errors.csv。',tag)
    for i,d in enumerate(DOMS):
        x=40+i*552;panel(f,x,161,'AB'[i],['体模验证','动物验证'][i])
        body=[]
        for r in err:
            if r['domain']==d:
                body.append([{'base':'初始','self2':'自主 2','dual2':'双模型 2'}[r['method']]]+[f"{r[m]:,}" for m in ['hit','location','class_error','miss']])
        grid(f,x,189,[110,105,105,105,95],['方法','命中','定位错误','类别错误','未检出'],body,28,[2],12)
        r=read(T/'runs'/d/'metrics.json')
        for j,(name,label) in enumerate([('gain','改善'),('loss','退步')]):
            u=x+j*264
            text(f,u,328,f"{label}    {r['counts'][name]:,} 帧",13,TEAL if j==0 else ORANGE,True)
            if name in r['cases']:
                im=np.array(Image.open(T/'runs'/d/(name+'.png')).convert('RGB'))
                pic(f,u+124,350,120,120,im[34:,768:1152])
                pic(f,u,350,120,120,im[34:,384:768])
                text(f,u,490,'自主 2',11,SUB)
                text(f,u+131,490,'双模型 2',11,SUB)
            else:text(f,u,399,'未出现该类型',13,SUB)
    note(f,'位置正确要求 IoU 至少 0.50。图中只比较最高分框，不能用命中帧数替代精确率和召回率。')
    return f

def plan(tag,seg,det):
    f=start('报告口径    /    输出清单','如何判断复核是否有效？','逐项核对性能、代价和失败案例。只有完成相应验收后，才把成绩和曲线纳入正式报告。','全部为课程内部验证，未提交竞赛平台。待计算项不填 0，不以演示数据代替成绩。',tag)
    for i,(k,t) in enumerate([('A','器械分割'),('B','尖端检测')]):
        x=40+552*i;panel(f,x,166,k,t)
        rows0=[('主要结果','三组等权的第 2 轮 Dice 差值'),('辅助指标','前景 IoU、mIoU、精确率、召回率'),('纠错行为','补回、误删、清除误检、新增误检'),('稳健性','逐帧加权、剔除空标注或重复帧'),('案例','原图、标签、对照、双模型与局部放大')]
        rows1=[('主要结果','体模第 2 轮 mAP 差值'),('辅助指标','分类别 AP、AP50、mAP50'),('阈值分析','体模和动物 × 两个类别的 PR 曲线'),('失败分析','未检出、定位错误、类别错误'),('案例','同一帧的人工框、预测框与状态编号')]
        grid(f,x,196,[123,395],['报告内容','计算与展示'],rows0 if not i else rows1,41,[0],13)
        status=[f'已有 {seg} / 3 组通过验收','已完成两域验证' if det else '等待完整验证结果'][i]
        text(f,x,481,status,14,TEAL,True)
    note(f,'两组模型的参数量和更新方式不同。即使分数提高，也不能把全部差异归因于两个模型之间的交互。')
    return f
def sources(tag):
    f=start('附录    /    论文依据','图表设计与实验依据','引用用于确定展示结构。图中数据和图像来自本机实验，未复制论文中的成绩或图版。','点击论文标题可打开原文。数据按 CathAction 的 CC BY-NC-SA 4.0 许可用于非商业研究，材料仅供本地课程汇报。',tag)
    citations=[
    ('01','Huang et al.   /   CathAction: A Benchmark for Endovascular Intervention Understanding','图 1、图 6、图 8 与表 IV、V、VIII。分开汇报分割、碰撞状态检测及跨域验证。','https://arxiv.org/abs/2408.13126'),
    ('02','PRISM   /   MICCAI 2024','图 1–4 与表 2。借鉴迭代曲线、同一图像逐轮对照及组件消融的编排。','https://papers.miccai.org/miccai-2024/paper/0293_paper.pdf'),
    ('03','Ambrosini et al.   /   Fully Automatic and Real-Time Catheter Segmentation in X-Ray Fluoroscopy','图 3–4。参考定位误差分布与局部叠加展示。没有物理标定，不把像素换算为毫米。','https://arxiv.org/abs/1707.05137'),
    ('04','Shit et al.   /   clDice   ·   CVPR 2021','图 5。用同视野对照展示细长结构的断裂和误检。当前主指标仍为 Dice。','https://arxiv.org/abs/2003.07311'),
    ('05','Erhan et al.   /   Scalable Object Detection using Deep Neural Networks   ·   CVPR 2014','图 3。并列展示不同类别的 PR 曲线，另表报告跨阈值 mAP。','https://arxiv.org/abs/1312.2249')]
    for j,(num,name,desc,url) in enumerate(citations):
        y=172+j*88
        text(f,40,y,num,14,TEAL,True)
        text(f,100,y,name,14,INK,True,url=url)
        text(f,100,y+30,desc,13,SUB)
        if j<4:line(f,100,y+56,1112,y+56)
    return f

def nice(x):
    return f'{x:.4f}' if np.isfinite(x) else '未定义'

def diagnostics(seg,tag,out):
    summ,_,rows0=seg;data=[];flags=[]
    for r in summ:
        m=r['method']
        if m not in ('base','self2','dual2'):continue
        g=r['group'];sub=[z for z in rows0 if int(z['group'])==g]
        blank=sum(int(z['fg'])-int(z[m+'_fn'])+int(z[m+'_fp'])==0 for z in sub)
        assert 0<=blank<=len(sub)
        name={'base':'初始','self2':'自主 2','dual2':'双模型 2'}[m]
        data.append(dict(group=g,method=m,n=len(sub),empty_predictions=blank,empty_labels=sum(int(s['empty']) for s in sub),
                         tp=r['tp'],fp=r['fp'],fn=r['fn'],precision=r['precision'],recall=r['recall'],dice=r['dice']))
        if blank==len(sub):flags.append((g,name))
    table(out/'seg_diagnostics.csv',data)
    f=start('05B    /    预测分布','分数提升时，模型实际找回了多少器械像素？',
            '按留出组检查空预测和误检。预测与标注同时为空时 Dice 计 1，若整组没有前景预测，精确率的分母为 0。',
            '每组汇总像素计算精确率和召回率。任一组未定义时，不以 0 填补，跨组等权精确率也标为未定义。',tag)
    values=[]
    for d in data:
        values.append([f"组 {d['group']}   "+{'base':'初始','self2':'自主 2','dual2':'双模型 2'}[d['method']],
          f"{d['empty_predictions']:,} / {d['n']:,}",f"{d['tp']:,}",f"{d['fp']:,}",f"{d['fn']:,}",nice(d['precision']),nice(d['recall']),nice(d['dice'])])
    grid(f,40,159,[138,161,145,150,140,112,113,113],['组别与方法','空预测帧 / 总帧','正确前景','误检像素','漏检像素','精确率','召回率','帧均 Dice'],values,31,[2,5,8],12.6)
    if flags:
        first=flags[0][0]
        dual=next(r for r in data if r['group']==first and r['method']=='dual2')
        message=f"组 {first} 的"+'、'.join(m for g,m in flags if g==first)+f"全判为背景。该组有 {dual['empty_labels']} 帧空标注，需结合非空帧结果解读。"
    else:message='各组均有前景检出。结合误检和漏检像素，判断召回变化的代价。'
    y=159+(len(values)+1)*31
    if len(values)==3 and flags:
        text(f,41,y+47,'A   /   双模型第 2 轮预测出的前景像素',14,TEAL,True)
        n=dual['tp']+dual['fp']
        if n:
            r=dual['tp']/n
            rect(f,40,y+81,1072*r,25,TEAL);rect(f,40+1072*r,y+81,1072*(1-r),25,ORANGE)
            text(f,40,y+133,f'正确检出 {r:.2%}',13,TEAL,True)
            text(f,1112,y+133,f'误检 {1-r:.2%}',13,ORANGE,True,'right')
            text(f,40,y+182,'初始预测全空时，双模型只需检出部分真值就可能提高 Dice。应同时报告误检规模和绝对得分。',13)
    note(f,message)
    return f
