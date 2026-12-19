# 基于 CathAction 数据集的导管导丝分割与碰撞检测：模型性能与泛化分析

[PDF 版](CathAction-report.zh-CN.pdf) · [数据与复现](reproduction.zh-CN.md) · [绘图代码](CathAction_figures_v2.py)

## 摘要

**背景与目的** 血管内介入时，细长的导管和导丝容易与透视背景重叠。医生既要看清器械走行，也要辨认尖端与血管壁的接触状态。本研究检验模型换到新视频后，能否准确描出器械，并定位尖端、识别当前帧标注的接触状态。

**方法** 分割使用 80 条人体透视序列的 5,283 帧。按文件名前缀分组，先整组留出，再固定 8 条未见序列的 244 帧，更换模型的训练来源。碰撞检测使用独立的仿体和动物验证视频，以平均精度均值（mAP）衡量尖端框与状态的联合识别表现。

**结果** 整图训练的跨组平均 Dice 为 34.38%，较图块参考方案高 1.15 个百分点。固定评价帧后，第 2 组同组训练优于跨组训练（59.58% 对 19.11%）。第 3 组按帧平均时跨组领先（同组 35.84%，跨组 53.92%），按序列等权时同组领先（48.19% 对 44.34%）。直接检测的 mAP 在仿体为 0.02944，在动物为 0。

**结论** 训练来源影响器械轮廓的完整性，长视频还会改变组间比较的方向。碰撞检测在仿体上常因尖端框偏离而失分，在动物视频上未形成有效匹配。

**关键词** 血管内介入　X 线透视　导管导丝分割　碰撞检测　泛化

![Instrument segmentation and tip–wall contact.](figures/fig1.png)

**Fig. 1 | Instrument segmentation and tip–wall contact.**

a–c, Boxes mark a gap in the shaft and a missed tip. d, Contact states at the tip. All images and masks are schematic illustrations of the CathAction tasks [1,2].

## 1　引言

血管内介入时，医生一边推进导丝，一边在 X 线透视画面上寻找它的末端。导管和导丝在画面中呈细长的线状影，容易与背景结构的投影重叠。经过弯曲处时，如果中间一段隐入背景，医生就得从几条交叠的细线中辨出器械的走向，再沿着它找到尖端 [1,2]。

分割回答“器械在哪、沿哪条线走”。模型为每个像素判断它属于器械还是背景，把连在一起的器械像素勾画出来。医生沿着轮廓找到末端后，还要判断尖端与周围管壁的位置关系。碰撞检测回答“尖端有没有与血管壁发生接触”。在 CathAction 中，模型需要框出当前帧的尖端，并识别该帧标注的接触状态 [1,2]。

从轮廓到接触判断，单看分割得分会漏掉什么？图 1a–c 中，红框里的缺口把一条器械截成两段，黄框里漏画的末端则使尖端看起来停在更靠后的位置。两处遗漏对整体重合度的影响都可能很小，但后一处足以改变尖端定位。即使完整描出器械，分割掩膜本身也没有给出管壁的位置（图 1d）。这正是两项任务需要分别检验的原因 [7]。

以往研究常用像素重合度衡量器械分割表现 [1,8]。要判断模型换到新视频后是否可靠，还要看这些分数来自哪些画面。同一视频的相邻帧很相似，长视频在逐帧平均时也占更大权重。为此，我们留出完整视频，并比较不同训练来源。换到没见过的视频，或换到不同来源的影像，模型还能否可靠地描出器械、找准尖端并识别接触状态？

## 2　研究问题

**分割方法** 在相同划分下，更换主干、输入或损失函数，哪些改动能提高分割得分？

**视频泛化** 固定评价帧后，同组和跨组训练谁更好？按视频等权会改变结论吗？

**碰撞检测** 在仿体和动物视频中，主要错误是漏检、定位偏差，还是接触状态误判？

![Study design and evaluation splits.](figures/fig2.png)

**Fig. 2 | Study design and evaluation splits.**

a, Three ways of holding out human sequences. b, Training on phantom videos and validation in two domains. Source: study protocols and split audits. Images are schematic.

## 3　研究设计与数据

### 3.1　人体序列、仿体与动物视频

两项任务分别使用像素掩膜和带类别的尖端框（图 2）。人体分割训练包中的图像均为 512 × 512 像素，导管和导丝合为一个前景类。80 条序列按文件名前缀分成三组，5,283 帧中有 58 帧标注为空。第 2 组的单帧前景占比中位数为 1.076%，第 3 组仅为 0.295%（图 3a）。

![Segmentation cohorts and contact class frequencies.](figures/fig3.png)

**Fig. 3 | Segmentation cohorts and contact class frequencies.**

a, Mask area is the median fraction of a frame occupied by the instrument. b, Classes retain their original identifiers. Source: cohort and label audits.

### 3.2　分割如何留出未见视频

早期实验依次留出一整个前缀组，另外两组用于训练。后续开发固定使用第 2、3 组。整组互换时，第 3 组的 862 帧全部用于训练，第 2 组的 1,327 帧全部用于评价，反向实验独立初始化。固定序列时，每组随机留出 4 条完整序列，同组模型和跨组模型在相同帧上评分。每次划分的训练集与评价集之间，帧名、序列号及像素哈希均无重叠。

**表 1　固定评价帧时两种训练来源的构成（V5.3）**

| 评价组 | 留出序列编号 | 评价帧数 | 同组训练帧数 | 跨组训练帧数 |
| --- | --- | --- | --- | --- |
| 第 2 组 | 44、51、57、60 | 150 | 1,177（第 2 组） | 768（第 3 组） |
| 第 3 组 | 63、70、73、78 | 94 | 768（第 3 组） | 1,177（第 2 组） |

### 3.3　碰撞检测如何隔离视频来源

仿体训练和验证清单有 704 个同名项。保留验证清单，从训练端移除共享来源视频的全部 709 帧，再排除 5 帧跨集合像素重复图像。直接检测用 24 个视频的 26,255 帧训练，另 8 个视频的 8,819 帧用于修正实验。仿体验证含 1 个视频的 11,024 帧，动物验证含 3 个视频的 398 帧。类别 1 占比分别为 3.74% 和 68.34%（图 3b）。

## 4　模型与评价方法

### 4.1　哪些改动有助于描出细长器械

先检验上下文信息的作用，再比较主干，最后改变输入或损失（表 2）。U-Net、SegViT 和 SegFormer-B0 均采用本地适配实现 [3–5]。

**表 2　按研究问题组织的分割实验**

| 研究问题 | 共同条件 | 比较与改动 |
| --- | --- | --- |
| 上下文能否补全器械<br>V2 | 三组轮流留出，128 × 128 图块，每批 8 块，800 步 | 比较 U-Net 与 U-Net + Transformer。后者在瓶颈处增加一层四头自注意力，两者使用相同采样顺序。 |
| 选择哪种主干<br>V3 初始配置 | 第 2、3 组互换，192 × 192 图块，每批 4 块，800 步 | 比较 U-Net、SegViT 和 SegFormer-B0。两种 Transformer 采用预训练编码器，并加入原分辨率细节分支。 |
| 训练配置有何影响<br>V3 调优 | 保留 SegFormer-B0、互换方向、批量与步数 | 图块增至 256 × 256，峰值学习率乘 0.65，将交叉熵与 Dice 的组合改为加权交叉熵与 Tversky。 |
| 时间与形状信息有用吗<br>V4 | 固定 V3 调优配置，每次只改变一项 | 分别输入相邻三帧、加重漏检惩罚、加入软 clDice 中心线损失 [6]。三帧模型用前后帧辅助判断当前帧。 |
| 换到新视频表现如何<br>V5.2、V5.3 | 512 × 512 整图，每批 2 帧，每次 3,200 步 | 先整组互换，再按表 1 固定评价帧。四次训练各自从原始 MiT-B0 权重开始。 |

### 4.2　如何评价分割

整图训练采用 AdamW，前 40 步预热，再按余弦曲线降低学习率。损失由 40% 加权二元交叉熵和 60% Tversky 损失组成。每 800 步评价一次，以第 3,200 步为主要结果。16 张已见图的拟合自检见附录。

以 0.50 为前景阈值。逐帧 Dice 等于预测和标注交集像素数的两倍除以二者像素数之和。双空记 1，单空记 0。先在组内按帧平均，再给目标组相同权重。序列等权时，每条视频先求均值，再平均各视频。像素精确率反映画出的部分有多少正确，召回率反映标注的部分有多少被找回 [7]。

### 4.3　如何定位尖端并识别接触状态

无锚框卷积检测器融合局部细节与上下文特征，在 384 × 384 单帧上输出每类尖端的置信度、中心偏移及框宽高。训练 4,000 步后按类进行非极大值抑制，阈值为 0.45，每帧最多保留 5 个候选。以交并比（IoU）衡量框重合度，同类预测与标注按置信度一对一匹配。

在 IoU 0.50 至 0.95 间每隔 0.05 取一个阈值，用 101 个召回点计算插值平均精度（AP），再对阈值与类别求平均得到 mAP。mAP50 只取 IoU 0.50。

## 5　研究结果

### 5.1　相同条件下的主干与单项改动

三组轮流留出时，U-Net 的平均 Dice 为 27.90%，加入 Transformer 后为 22.66%。在两组互换的初始配置中，SegFormer-B0 的平均 Dice 最高，为 28.96%。训练配置调整后升至 33.23%。在该配置上单独加入三帧信息、漏检加权或软 clDice，均未超过调优参考值（图 4）。

![Segmentation comparisons within each protocol.](figures/fig4.png)

**Fig. 4 | Segmentation comparisons within each protocol.**

a, Equal weight per held-out group. b,c, Equal weight per transfer direction. Source: V2–V4 evaluations.

### 5.2　整图训练的平均变化较小，两个方向的变化相反

第 3 组训练、第 2 组评价时，Dice 从图块方案的 29.88% 降至整图方案的 24.35%。反方向从 36.57% 升至 44.42%。两组等权后，V5.2 为 34.38%，比 V3 调优版高 1.15 个百分点。第 2 组训练的模型在 800 步时已达到 44.76%，后续增加步数的收益随方向而异（图 5）。

![Cross-group Dice and pixel-level precision and recall.](figures/fig5.png)

**Fig. 5 | Cross-group Dice and pixel-level precision and recall.**

a, Arrows point from training to evaluation group. The mean weights both directions equally. b, Pooled pixel counts at the final step. Source: V5.2 checkpoint evaluations.

第 3 组模型在第 2 组标注的每 100 个器械像素中只找回约 15 个。反方向的模型能找回约一半，但画出的像素中只有约 38% 命中了标注。两者的主要错误分别是漏画和多画。

### 5.3　同一批画面，训练来源与视频权重如何影响结论

在表 1 的 244 帧上，两模型逐帧配对。第 2 组的 4 条视频均由同组模型领先。第 3 组的 4 条视频中有 3 条也是如此。按组内各帧平均时，第 3 组却出现跨组模型领先的结果（表 3）。

**表 3　固定留出帧上的 Dice 与汇总单位（V5.3，第 3,200 步）**

| 组内权重 | 评价范围 | 同组训练 | 跨组训练 | 差值（百分点） |
| --- | --- | --- | --- | --- |
| 每帧等权 | 第 2 组 | 59.58% | 19.11% | +40.48 |
| 每帧等权 | 第 3 组 | 35.84% | 53.92% | −18.08 |
| 每帧等权 | 两组平均 | 47.71% | 36.51% | +11.20 |
| 每序列等权 | 第 2 组 | 63.14% | 19.02% | +44.12 |
| 每序列等权 | 第 3 组 | 48.19% | 44.34% | +3.85 |
| 每序列等权 | 两组平均 | 55.67% | 31.68% | +23.99 |

差值按同组减跨组计算，使用未舍入的原值。两组平均均给两个目标组相同权重。

![Paired sequence scores and the effect of weighting.](figures/fig6.png)

**Fig. 6 | Paired sequence scores and the effect of weighting.**

a, Each line pairs two models on the same sequence. b, Shading shows the weight of sequence 63 in group 3. Source: V5.3 sequence summaries.

### 为什么第 3 组的结论会反转

序列 63 有 44 帧（图 6a），占第 3 组 94 帧的 46.8%。同组模型在该序列的 Dice 仅为 5.14%，跨组模型为 74.55%。同组模型平均每帧画出约 152 个前景像素，人工标注约 1,805 个，其中 7 帧完全没有画出器械。按帧平均时，这一条长视频的差距抵消了其余三条的同组优势。

每条视频只计一次时，序列 63 的权重降为 25%（图 6b），第 3 组转为同组领先 3.85 个百分点。前一种算法回答“随机取一帧，表现如何”，后一种回答“随机取一条视频，平均表现如何”。

### 5.4　碰撞检测的主要错误来自哪里

仿体直接检测的 mAP50 为 0.09948，mAP 为 0.02944。类别 0 的 AP 为 0.05889，类别 1 约为 0.00000242。动物验证的两类 AP 均为 0（图 7a）。

![Tip localisation and contact classification.](figures/fig7.png)

**Fig. 7 | Tip localisation and contact classification.**

a, Average precision by metric and class. b, Frame counts follow the legend order. Source: validation scores and highest-scoring box analysis.

### 框的位置与状态分别怎样判定

为区分漏检和定位偏差，另取每帧最高分框（图 7b）。置信度低于 0.25 或没有框时计为未检出。其余预测先检查 IoU 是否达到 0.50，达到后再核对类别。按此顺序，仿体有 3,921 帧同时命中位置与状态，5,521 帧框重合不足，1,582 帧未检出。动物的 398 帧均未检出达到置信度要求的框。

仿体中约一半的画面在定位环节失分。通过定位检查的 3,921 帧均判对了类别。动物视频没有候选框进入类别核对环节。

### 5.5　次要消融：修正提示是否带来净收益

自主修正依据当前预测更新，双模型另加复核网络提供错误提示。分割和检测的修正分支分别训练 600 和 1,600 步，均迭代三轮，按预设比较第 2 轮（表 4）。

**表 4　同一初始模型下的第 2 轮修正结果**

| 实验与指标 | 直接输出 | 自主修正 | 双模型修正 |
| --- | --- | --- | --- |
| 初版分割，三组 Dice | 0.65% | 0.65% | 8.90% |
| 混合 U-Net，三组 Dice | 22.66% | 20.83% | 15.56% |
| 仿体检测，mAP | 0.02944 | 0.00024 | 0.00165 |
| 动物检测，mAP | 0 | 0 | 0 |

来源为初版与 V2 分割的三组汇总、碰撞检测最终记录。每行共用同一批评价帧。

初版分割在固定阈值下全部预测为背景，微小的非零 Dice 来自空标注帧。双模型修正找回部分器械。换用混合 U-Net 后，两种修正均低于直接输出。仿体的双模型修正比自主修正高 0.00141，仍低于直接检测。

## 6　讨论

### 6.1　模型看到了器械的哪一部分

仅看整图训练的平均 Dice，两个方向的差别几乎被抵消。第 3 组模型用于第 2 组时，1,327 帧中仅有 2 帧全空，召回率却只有 14.75%。可见，判断一张图里有没有器械，和把器械从头到尾描完整，是两个难度不同的问题。

第 2 组的前景占比中位数约为第 3 组的 3.6 倍。第 3 组常见的较小前景和第 2 组较大的前景，为漏画与多画的方向提供了一个可检验的解释。可以先按器械可见长度分层，再在相近长度的图像间比较不同来源的模型，观察召回差距是否缩小。

### 6.2　与已有研究的联系

CathAction 原始基准中，SegViT 的 Dice 为 63.47% [1]。Robertshaw 等在留出的猪透视视频上报告了 0.809 的二分类 Dice，采用的是 MiT-B5 编码器和对称 U-Net 解码器 [8]。本研究在人体序列上使用轻量 B0 编码器和原分辨率细节分支。将训练来源、评价数据和解码器一同列出，才能看清同名模型背后的实验差别。

### 6.3　从整条器械到一个尖端

器械走行与末端位置需要分别评价。若轮廓只漏掉末端一小段，整条器械的 Dice 仍可能较高，但尖端框已经偏离目标。仿体验证中，5,521 帧的最高分框未达到位置重合要求。下一步最有价值的诊断是把框中心距离、框尺寸误差与定位合格后的类别表现分开统计。

## 7　局限与后续验证

前缀组来自文件命名，患者、机构和设备的对应关系尚未核实。第 2、3 组参与了模型选择，固定留出分析每组只有 4 条序列。仿体和动物验证各有 1、3 个视频，相邻帧高度相关，动物的 398 帧只对应 152 幅像素不同的输入。因此，评估泛化能力时，可供比较的独立视频数远少于帧数。

整图与图块方案同时改变输入范围、采样、批量、步数和学习率进程，1.15 个百分点的差异反映组合设置。后续宜固定其余条件逐项比较，扩大独立视频覆盖，并核实类别编号的含义。碰撞标签描述当前帧接触，未来碰撞、组织损伤与临床获益均需另设结局和验证。

## 8　结论

模型在新视频上的识别表现尚不稳定。同一批画面上，分割得分随训练来源明显变化。序列 63 的高权重足以改变第 3 组的比较方向，因此报告模型表现时应同时列出逐帧与逐序列结果。碰撞检测在仿体上的主要问题是尖端定位偏差，在动物视频上则首先需要提高目标检出能力。

## 参考文献与项目资料

[1]  Huang B, Vo T, Kongtongvattana C, et al. CathAction: A Benchmark for Endovascular Intervention Understanding. arXiv:2408.13126v2, 2024. 见第 IV-C、IV-D 节及表 IV。 [原文](https://arxiv.org/html/2408.13126v2)

[2]  MICCAI 2026 CathAction. Endovascular Intervention Tool Segmentation and Collision Detection. 挑战赛任务定义与数据说明。 [原文](https://endomiccai.github.io/cathation/)

[3]  Ronneberger O, Fischer P, Brox T. U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI, 2015. [原文](https://arxiv.org/abs/1505.04597)

[4]  Zhang B, Tian Z, Tang Q, et al. SegViT: Semantic Segmentation with Plain Vision Transformers. NeurIPS, 2022. [原文](https://arxiv.org/abs/2210.05844)

[5]  Xie E, Wang W, Yu Z, et al. SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers. NeurIPS, 2021. [原文](https://arxiv.org/abs/2105.15203)

[6]  Shit S, Paetzold JC, Sekuboyina A, et al. clDice: A Novel Topology-Preserving Loss Function for Tubular Structure Segmentation. CVPR, 2021. [原文](https://arxiv.org/abs/2003.07311)

[7]  Maier-Hein L, Reinke A, Godau P, et al. Metrics reloaded: recommendations for image analysis validation. Nature Methods, 2024, 21: 195–212. doi:10.1038/s41592-023-02151-z. [原文](https://doi.org/10.1038/s41592-023-02151-z)

[8]  Robertshaw H, Hao Y, Deng W, et al. Toward real-time autonomous navigation: transformer-based catheter tip tracking in fluoroscopy. International Journal of Computer Assisted Radiology and Surgery, 2026, 21: 1071–1079. doi:10.1007/s11548-026-03647-7. [原文](https://doi.org/10.1007/s11548-026-03647-7)

## 附录　核查与复现索引

本报告使用 CathAction 人体分割训练包与碰撞检测公开清单。表 5 列出各项汇总的来源和核查口径，图号与绘图脚本生成的文件顺序一致。

**表 5　研究结果的核查依据**

| 内容 | 项目资料 | 核查口径 |
| --- | --- | --- |
| 图 1–3、表 1 | 任务定义、分割数据核验及检测划分审计 | 按组统计帧数、序列数及类别构成，使用去除跨集合重复后的训练数量。 |
| 图 4、表 4 | 早期三组消融、V3 双方向结果、V4 单项核验 | 每项比较保留原有划分。分割按组等权，修正实验固定第 2 轮。 |
| 图 5–6、表 3 | V5.2、V5.3 的 24 项评估与 8 条序列汇总 | 共复核 10,708 条逐帧评分记录，含不同检查点对同一帧的重复评价。 |
| 图 7、表 4 | 检测指标汇总及最高分框错误分解 | 核对两类 AP、10 个 IoU 阈值的均值与各类错误的帧数合计。 |

### 训练流程自检

另从第 2、3 组各选 8 条序列，每条取一张含器械的图。模型对同样的 16 张图训练并评分，800 步后平均 Dice 为 91.09%。这项检查衡量模型重现已见标注的能力。

复绘　运行 CathAction_figures_v2.py 可生成全部七张图。脚本内含汇总数据，用 NumPy 和 Matplotlib 生成 PNG、SVG 和 PDF。
