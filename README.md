# CathAction · 导管导丝分割与碰撞检测

在 X 线透视视频里，导管和导丝细长且容易与背景重叠。分割用像素掩膜描出器械的走向，碰撞检测在当前帧定位尖端并识别标注的接触状态。本项目分别检验两个模型在未见视频上的表现。

[中文图文报告](docs/report.zh-CN.md) · [PDF 全文](docs/CathAction-report.zh-CN.pdf) · [复现实验](docs/reproduction.zh-CN.md) · [挑战赛](https://endomiccai.github.io/cathation/) · [数据集论文](https://arxiv.org/abs/2408.13126)

![两项任务的数据划分及评价指标，图像为合成示意](docs/figures/fig2.png)

## 主要结果

V5.3 固定 8 条留出序列的 244 帧，比较训练数据来自同组其他序列或另一组时的 Dice。组别由文件名前缀定义，尚未核实其与患者或机构的对应关系。

| 评价组 | 汇总方式 | 同组训练 | 跨组训练 |
| --- | --- | ---: | ---: |
| 第 2 组 | 每帧等权 | 59.58% | 19.11% |
| 第 2 组 | 每序列等权 | 63.14% | 19.02% |
| 第 3 组 | 每帧等权 | 35.84% | 53.92% |
| 第 3 组 | 每序列等权 | 48.19% | 44.34% |

第 3 组中，一条长序列占 44/94 帧。它在逐帧平均时占 46.8% 的权重，按视频平均时只占 25%，两种汇总方式下领先的模型随之改变。

![各序列的配对 Dice 与汇总权重](docs/figures/fig6.png)

- **整组互换实验 V5.2** 的平均 Dice 为 34.38%，图块参考配置为 33.23%。输入范围、采样和训练配置同时调整，差异反映整套设置。
- **碰撞直接检测** 的仿体和动物验证 mAP 分别为 0.02944 和 0。仿体中常见定位偏差，动物视频中没有候选框达到逐帧诊断所用的 0.25 阈值。
- 所有结果来自内部开发或公开验证。接触识别针对当前帧。未使用比赛隐藏测试集。

## 快速复绘

仅复绘报告的七张图需要 Python、NumPy、Matplotlib 和 Pillow，脚本自带汇总数字和几何示意图，无需数据集或模型权重。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r reporting/requirements.txt
.venv/bin/python docs/CathAction_figures_v2.py
```

脚本在 `docs/figures/` 生成 PNG、SVG 和 PDF。完整实验的环境、数据登记和运行顺序见[复现说明](docs/reproduction.zh-CN.md)。

## 代码导航

| 路径 | 内容 |
| --- | --- |
| [base_v3](base_v3/) · [base_v4](base_v4/) | U-Net、SegViT、SegFormer-B0 对照与单项改动 |
| [base_v5/generalization](base_v5/generalization/) | 整组互换、固定留出及配对汇总 |
| [task2](task2/) | 尖端检测、接触状态识别及评价 |
| [v2](v2/) · [segformer](segformer/) | 早期模型与修正消融 |
| [reporting](reporting/) | 本地分析和报告工具 |
| [VS Code tasks](.vscode/tasks.json) | 实验运行入口 |

## 数据与使用范围

请在[数据集官方页面](https://airvlab.github.io/cathaction/docs/download/)登记并遵守使用条款。本仓库只提供研究代码、汇总统计和示意图。原始影像、人工标注、逐帧结果、权重和真实案例报告保留在本地。仓库未附加开源许可证。
