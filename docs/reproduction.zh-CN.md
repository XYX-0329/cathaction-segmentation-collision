# 本地复现

## 只复绘汇总图

从项目根目录运行 [README](../README.md) 的快速复绘命令，即可在 `docs/figures/` 生成图 1–7。图 1 和图 2 的影像由几何曲线及固定随机种子生成。图 3–7 读取脚本内的汇总值。复绘不会下载数据或启动训练。

## 环境及无需数据的检查

使用 macOS 和 Python 3.12；正式运行脚本针对 PyTorch MPS 与 macOS 文件锁。其他平台未进行正式训练验证。以下两个自检只使用合成输入，不读取医学影像。第二项只做很短的 CPU 合成训练，临时权重随测试清除。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python check_model.py
.venv/bin/python task2/test_pipeline.py
```

## 数据

- [官方访问与许可说明](https://airvlab.github.io/cathaction/docs/download/)。先完成登记并核对使用条款，再从官方来源获取人体分割训练包及碰撞检测归档。不可用本仓库替代登记。
- 分割使用 [segmentation_human_train.zip](https://huggingface.co/datasets/airvlab/CathAction/blob/main/segmentation_human_train.zip)，在本机放入 `data/raw/`。依次运行 `audit_data.py`、`data_io.py`、`prepare.py` 进行核验、建索引和建立缓存；这些输出不得提交。
- 检测使用 [collision_detection.zip](https://huggingface.co/datasets/airvlab/CathAction/blob/main/collision_detection.zip)。从项目根目录运行 `.venv/bin/python task2/download.py` 拉取官方归档至本地后校验；完整检查额外需要约 7 GB 空间。类别保留原始数字编号。

## 正式实验与评分

1. 在 VS Code 中打开仓库目录并选择 `.venv/bin/python`。如需跑历史三折分割，先执行数据核验，再运行任务“CATHACTION 长程实验”。
2. 最终人体分割实验选择“CATHACTION V5.2 + V5.3 整图训练与留出验证”。模型使用 [MiT-B0](https://huggingface.co/nvidia/mit-b0)，下载地址、文件名与 SHA-256 在 `base_v3/transfer.py`，将从官方来源获取且校验一致的文件放入 `base_v3/weights/`。分割训练使用完整序列划分；在 800、1600、2400、3200 步评估，以 3200 步为主。训练完成后，可在同一虚拟环境执行 `base_v5/generalization/audit.py` 和 `base_v5/generalization/comparison.py` 复核及生成本地图表。
3. 仿体及动物碰撞检测可在完成历史分割三折后，用“CATHACTION Task 2 串行接续”启动，也可在同样满足准备条件后直接运行 `.venv/bin/python task2/train.py`。复核与初始训练按视频分组，按输入像素哈希排除跨集合重复。mAP 为同类且位置匹配的框在 IoU 0.50 至 0.95 下的平均精度。分割使用 Dice，两个分数不可直接比较。
4. 详细方法及结果见[课程报告](report.zh-CN.md)。本地开发与公开验证结果不等于比赛隐藏测试成绩。检查点只在数据、配置和代码完全匹配时恢复。不要上传数据及任何逐帧产物。
