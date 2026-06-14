# 核心实验运行命令

以下命令均在项目根目录执行。Windows 11 + RTX 4080 使用 WSL2 Ubuntu 和
`landslide-pinn` Conda 环境。

## 1. 环境预检

```bash
conda activate landslide-pinn
python scripts/preflight.py --require-gpu
python scripts/inspect_data.py
```

## 2. 仓库式 PINN 主模型

```bash
python scripts/train.py \
  --data data/raw/NepalEqUSGSGallen.gpkg \
  --epochs 100 \
  --batch-size 32 \
  --positive-class-weight 5 \
  --learning-rate 1e-4 \
  --depth 12 \
  --width 64 \
  --seed 42 \
  --output outputs/main_seed42_bs32
```

## 3. 随机十折与空间十折

分开运行便于保存和检查：

```bash
python scripts/cross_validate.py \
  --mode random \
  --folds 10 \
  --epochs 100 \
  --batch-size 32 \
  --seed 42 \
  --output outputs/cv_random_bs32 \
  --resume

python scripts/cross_validate.py \
  --mode spatial \
  --folds 10 \
  --epochs 100 \
  --batch-size 32 \
  --seed 42 \
  --output outputs/cv_spatial_bs32 \
  --resume
```

`--resume` 会跳过已同时保存 `metrics.json` 与 `predictions.csv` 的折。

## 4. 岩土参数 Bootstrap

```bash
python scripts/bootstrap_geotechnical.py \
  --runs 50 \
  --sample-fraction 0.5 \
  --epochs 50 \
  --batch-size 32 \
  --seed 42 \
  --output outputs/bootstrap_geotechnical_bs32 \
  --resume
```

## 5. MLP 基线

```bash
python scripts/train_variant.py \
  --model-type mlp \
  --epochs 100 \
  --batch-size 32 \
  --seed 42 \
  --output outputs/mlp_seed42_bs32
```

## 6. 组合改进 PINN

该实验同时包含触发因素解耦、物理参数显式范围和默认 `Dropout=0.3`，因此只能
解释为组合改动：

```bash
python scripts/train_variant.py \
  --model-type improved_pinn \
  --epochs 100 \
  --batch-size 32 \
  --seed 42 \
  --output outputs/improved_pinn_seed42_bs32
```

## 7. Dropout 单因素消融

除 Dropout 外，其余设置与主模型一致：

```bash
python scripts/train.py \
  --epochs 100 \
  --batch-size 32 \
  --dropout 0.05 \
  --seed 42 \
  --output outputs/pinn_dropout005_seed42_bs32

python scripts/train.py \
  --epochs 100 \
  --batch-size 32 \
  --dropout 0.10 \
  --seed 42 \
  --output outputs/pinn_dropout010_seed42_bs32
```

空间十折验证主要改进：

```bash
python scripts/cross_validate.py \
  --mode spatial \
  --folds 10 \
  --epochs 100 \
  --batch-size 32 \
  --dropout 0.05 \
  --seed 42 \
  --output outputs/cv_spatial_dropout005_bs32 \
  --resume
```

## 8. PINN-MLP 后期融合

融合权重只在验证集上选择：

```bash
python scripts/evaluate_ensemble.py \
  --pinn-weights outputs/main_seed42_bs32/checkpoint/best.weights.h5 \
  --mlp-weights outputs/mlp_seed42_bs32/checkpoint/best.weights.h5 \
  --objective average_precision \
  --weight-step 0.05 \
  --batch-size 32 \
  --seed 42 \
  --output outputs/ensemble_pinn_mlp_seed42
```

## 9. 空间结果绘图

先安装 GIS 可选依赖：

```bash
pip install -r requirements-gis.txt
```

再从训练输出绘图：

```bash
python scripts/plot_results.py \
  --products outputs/main_seed42_bs32/all_products.csv \
  --bootstrap outputs/bootstrap_geotechnical_bs32/geotechnical_summary.csv \
  --output outputs/figures \
  --dpi 300
```

## 10. 自动保存内容

单次训练目录保存运行参数、模型摘要、最佳权重、逐轮历史、测试指标、逐样本预测和
物理中间量。交叉验证目录保存每折权重、历史、指标、预测以及顶层汇总文件。
Bootstrap 保存每次抽样结果、完整样本数组和分位数汇总。不要只保留终端输出。
