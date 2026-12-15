# PointNet ModelNet10 点云分类

本项目用 **PointNet** 对 ModelNet10 的 10 类 3D 物体做有监督点云分类，并生成
`test/test_pointcloud` 中 494 个无标签点云的提交文件 `submission.csv`。

在 816 个官方验证样本上，最佳模型的 FP32 准确率为 **92.28%**（753/816），
宏平均 F1 为 0.919；完整训练 120 epoch 约 7.5 分钟（RTX 3060 Laptop）。

## 1. 环境

```powershell
# 任选一个安装了 PyTorch 的 Python 环境
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

本项目实际使用的环境是：

```text
D:\02-APP\29-anaconda\02-app\envs\ws\python.exe
Python 3.8.20 + PyTorch 2.4.1+cu121 + RTX 3060 Laptop
```

如果这个路径在你的机器上不存在，请换成你自己的 Python；`scripts/run_all.ps1`
会自动优先使用上面的路径，找不到时再退回 `python`。

## 2. 数据目录

```
ModelNet10/
├── data/
│   ├── bathtub/ train/ *.off, test/ *.off
│   ├── bed/ ...
│   ├── metadata_remaining.csv     # object_id,class,split,object_path
│   └── ...
├── test/
│   ├── test_pointcloud/           # 494 个待分类 OFF
│   └── class_id_mapping.txt
├── sample_submission.csv
├── config/default.yaml
├── src/
├── scripts/
├── pic/
└── outputs/
```

## 3. 一键运行

在项目根目录执行：

```powershell
# 1) 读取 OFF 网格，表面采样 1024 个点，保存为 npz（约 5~10 分钟）
python scripts/prepare_data.py --config config/default.yaml

# 2) 训练 PointNet（默认 120 epochs，RTX 3060 约 30~40 分钟）
python scripts/train.py --config config/default.yaml

# 3) 在官方验证集上评估
python scripts/evaluate.py --config config/default.yaml

# 4) 生成提交文件 outputs/predictions/submission.csv
python scripts/predict.py --config config/default.yaml

# 5) 生成技术报告所需图片
python scripts/make_figures.py --config config/default.yaml
```

如果原始数据不在项目根目录，给每条命令加 `--data-root "原始数据路径"`。

## 4. 输出文件

| 文件 | 说明 |
|---|---|
| `outputs/preprocessed/train.npz` | 3589 个训练点云 |
| `outputs/preprocessed/val.npz` | 816 个官方测试点云（作为验证集） |
| `outputs/preprocessed/test.npz` | 494 个无标签测试点云 |
| `outputs/checkpoints/best_model.pth` | 验证集准确率最高的模型 |
| `outputs/logs/history.csv` | 每个 epoch 的 loss/accuracy |
| `outputs/logs/eval_metrics.json` | 准确率、每类 P/R/F1、混淆矩阵 |
| `outputs/predictions/submission.csv` | 最终提交文件（id,class_id） |
| `outputs/predictions/test_predictions.csv` | 带类别名与置信度的详细预测 |

## 5. 代码结构

```
src/
├── dataset.py     # OFF 解析、表面采样、归一化、数据增强、Dataset
├── model.py       # T-Net + PointNet 分类网络、正交正则
├── train.py       # 训练/验证循环、学习率调度、保存 checkpoint
├── evaluate.py    # 验证集指标、混淆矩阵、逐样本预测
├── predict.py     # 494 个测试文件推理、生成 submission.csv
└── utils.py       # 配置、随机种子、类别映射等工具
scripts/           # 命令行入口（薄封装）
config/            # YAML 参数
pic/               # 技术报告插图
```

## 6. 复现性说明

- 固定随机种子 `42`；数据采样、增强、DataLoader shuffle 都使用该种子。
- 所有超参数集中在 `config/default.yaml`，不需要改代码。
- 训练日志、最佳模型、评估指标、提交文件全部保存在 `outputs/`，可重复生成。


