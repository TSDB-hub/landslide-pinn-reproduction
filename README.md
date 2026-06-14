# Landslide PINN Reproduction

本仓库复现并改进 Dahal 与 Lombardo 提出的滑坡物理嵌入神经网络：

> A. Dahal and L. Lombardo, “Towards physics-informed neural networks for
> landslide prediction,” *Engineering Geology*, vol. 344, 107852, 2025.

> DOI: <https://doi.org/10.1016/j.enggeo.2024.107852>

作者公开代码：<https://github.com/ashokdahal/PINN>

原始数据：<https://zenodo.org/records/14626080>

本仓库保留官方代码快照，并将 Notebook 整理为可重复执行的 Python 脚本。除主模型
复现外，还包含随机十折、空间十折、岩土参数 Bootstrap、MLP 基线、组合改进模型、
PINN-MLP 后期融合以及 Dropout 单因素消融。

## 主要结果

在固定随机划分测试集上，仓库式 PINN 的 ROC-AUC 为 0.8332；加入
`Dropout=0.05` 后提高至 0.8750。空间十折中，平均 ROC-AUC 从
`0.7070 ± 0.0431` 提高至 `0.7449 ± 0.0566`，十个区域中有九个区域提高。
完整指标、统计检验与适用范围见
[`docs/RESULTS_SUMMARY.md`](docs/RESULTS_SUMMARY.md)。

## 仓库结构

```text
.
├── data/                    # 数据来源、校验值与本地 raw 目录
├── docs/                    # 环境部署、实验说明与结果摘要
├── notebooks/original/      # 官方 Notebook 备份
├── scripts/                 # 训练、验证、Bootstrap、融合和绘图入口
├── src/landslide_pinn/      # 模块化模型、数据与训练代码
├── tests/                   # 数据和模型变体测试
├── vendor/ashokdahal-PINN/  # 官方 GitHub 源码快照
├── environment-gpu.yml      # Linux/WSL2 NVIDIA GPU 环境
├── environment.yml          # CPU 环境
└── requirements*.txt        # Python 依赖
```

原始数据、论文 PDF、训练权重、实验输出压缩包和课程报告不进入 Git 历史。数据从
Zenodo 下载；完整实验归档可作为 GitHub Release 附件单独发布。

## 环境与数据

Windows 11 + NVIDIA GPU 建议在 WSL2 Ubuntu 中执行：

```bash
conda env create -f environment-gpu.yml
conda activate landslide-pinn
python scripts/preflight.py --require-gpu
```

CPU 环境使用：

```bash
conda env create -f environment.yml
conda activate landslide-pinn
python scripts/preflight.py
```

下载并校验数据：

```bash
mkdir -p data/raw
wget -O data/raw/NepalEqUSGSGallen.gpkg \
  "https://zenodo.org/records/14626080/files/NepalEqUSGSGallen.gpkg?download=1"
sha256sum data/raw/NepalEqUSGSGallen.gpkg
python scripts/inspect_data.py
```

预期 SHA-256：

```text
26410160d422e8a9edf955b74bd5670c3b0f676db9661caa897fff0fcd8978ca
```

## 快速复现

训练仓库式 PINN：

```bash
python scripts/train.py \
  --epochs 100 \
  --batch-size 32 \
  --seed 42 \
  --output outputs/main_seed42_bs32
```

运行主要改进 `Dropout=0.05`：

```bash
python scripts/train.py \
  --epochs 100 \
  --batch-size 32 \
  --dropout 0.05 \
  --seed 42 \
  --output outputs/pinn_dropout005_seed42_bs32
```

随机十折、空间十折、Bootstrap、MLP、融合及绘图的完整命令见
[`docs/REPRODUCTION_COMMANDS.md`](docs/REPRODUCTION_COMMANDS.md)。
结果压缩包及其校验值见 [`docs/ARTIFACTS.md`](docs/ARTIFACTS.md)。

## 可重复性说明

- 数据经 `Slp_m > 10` 筛选后共有 14,925 个坡单元，其中滑坡样本 3,227 个。
- 单次划分使用 70%/15%/15% 的分层训练、验证和测试集，随机种子为 42。
- 默认网络为 12 层、每层 64 个单元，Adam 学习率 `1e-4`，正样本权重 5。
- 模型按验证集 AUC 保存最佳权重；所有测试指标均由保存的最佳权重计算。
- 空间十折按数据中的十个空间分区逐区留出，不能与随机十折混同。
- 岩土参数为弱监督潜变量，未经过现场实测参数校验，不应解释为真实测量值。

Notebook 工程化修改见
[`docs/NOTEBOOK_CONVERSION.md`](docs/NOTEBOOK_CONVERSION.md)，工作站部署见
[`docs/WINDOWS11_WSL2_SETUP.md`](docs/WINDOWS11_WSL2_SETUP.md)。
全部说明文档可从 [`docs/README.md`](docs/README.md) 查阅。

## 来源与许可

官方代码快照对应提交 `785d489d3cf8372694311532d71f4bfc6c5f35f8`，其许可文件
保留在 [`vendor/ashokdahal-PINN/LICENSE`](vendor/ashokdahal-PINN/LICENSE)。
使用本仓库时，请同时引用原始论文、官方代码仓库和 Zenodo 数据记录。
