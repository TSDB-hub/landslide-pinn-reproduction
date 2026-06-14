# MLP 基线与改进 PINN 实验设计

## 公平比较原则

两组新增实验与 `main_seed42_bs32` 使用相同的：

- 数据与 `Slp_m > 10` 筛选；
- 70%/15%/15% 分层划分；
- 随机种子 42；
- 12 层、每层 64 单元的骨干网络；
- Batch size 32；
- Adam 与初始学习率 `1e-4`；
- 正样本类别权重 5；
- 最多 100 轮并按验证 AUC 保存最佳权重；
- 测试指标和逐样本结果保存格式。

## MLP 基线

MLP 使用全部 12 个数值特征和地质类别，保留相同编码器与隐藏层，将岩土参数和
Newmark 物理层替换为单个 Sigmoid 分类头。

该实验回答：在相同容量和训练协议下，物理层是否优于纯数据驱动输出。

## 改进 PINN

改进包含三个相互配合的设计：

1. 坡度和 PGA 不进入潜在岩土参数网络，只进入后续物理层，避免材料参数吸收几何
   和触发强度。
2. 按论文描述在每个隐藏块加入 Dropout 0.3，缓解已观察到的过拟合。
3. 将 `C/t` 显式限制为 0–20 kPa/m，将内摩擦角限制为 20–50°，替代原仓库
   隐式形成的 28.65–57.30°区间。

该实验回答：提高潜变量的物理语义并加入正则化后，能否改善测试性能、参数边界饱和
和模型解释性。

由于三个设计共同构成“物理参数约束与触发解耦”的改进方案，报告中应称为组合改进，
不能把性能变化单独归因于其中某一个组件。

## 工作站运行顺序

先在项目根目录进行 3 轮冒烟测试：

```bash
conda activate landslide-pinn

python scripts/train_variant.py \
  --model-type mlp \
  --epochs 3 \
  --output outputs/smoke_mlp

python scripts/train_variant.py \
  --model-type improved_pinn \
  --epochs 3 \
  --output outputs/smoke_improved_pinn
```

冒烟测试通过后，运行 100 轮主实验：

```bash
python scripts/train_variant.py \
  --model-type mlp \
  --epochs 100 \
  --batch-size 32 \
  --seed 42 \
  --output outputs/mlp_seed42_bs32

python scripts/train_variant.py \
  --model-type improved_pinn \
  --epochs 100 \
  --batch-size 32 \
  --seed 42 \
  --output outputs/improved_pinn_seed42_bs32
```

然后分别运行空间十折。命令支持断点续跑，重新执行时保留 `--resume`：

```bash
python scripts/cross_validate_variant.py \
  --model-type mlp \
  --mode spatial \
  --folds 10 \
  --epochs 100 \
  --batch-size 32 \
  --output outputs/cv_spatial_mlp_bs32 \
  --resume

python scripts/cross_validate_variant.py \
  --model-type improved_pinn \
  --mode spatial \
  --folds 10 \
  --epochs 100 \
  --batch-size 32 \
  --output outputs/cv_spatial_improved_pinn_bs32 \
  --resume
```

随机十折不是第一优先级。若课程时间允许，再将上述命令中的 `--mode spatial`
改为 `--mode random`，并使用新的输出目录。

## PINN 与 MLP 后期融合

原始 PINN 和 MLP 的错误具有互补性时，可进行概率层面的加权融合。融合权重必须只
根据验证集确定，不能根据测试集结果挑选：

```bash
python scripts/evaluate_ensemble.py \
  --pinn-weights outputs/main_seed42_bs32/checkpoint/best.weights.h5 \
  --mlp-weights outputs/mlp_seed42_bs32/checkpoint/best.weights.h5 \
  --objective average_precision \
  --weight-step 0.05 \
  --output outputs/ensemble_pinn_mlp_seed42
```

脚本将保存验证集权重搜索表、选定权重、测试指标和带两个分量概率的逐样本结果。
由于该思路是在查看现有测试结果后提出，当前单次划分结果应标记为探索性结果；正式
结论需要在空间交叉验证中使用固定规则再次验证。

## 自动保存内容

单次训练目录包含：

- `run_config.json`：完整运行参数；
- `model_summary.txt`：模型结构；
- `checkpoint/best.weights.h5`：验证 AUC 最佳权重；
- `checkpoint/history.csv`：逐轮训练与验证指标；
- `test_metrics.json`：完整测试指标；
- `test_predictions.csv`：逐样本真实标签、概率和分类结果；
- `all_products.csv`：仅改进 PINN 保存，包含岩土参数、位移及中间物理量。

交叉验证目录包含每折独立的权重、历史、指标和预测，同时在顶层汇总：

- `fold_metrics.csv`；
- `predictions.csv`；
- `summary.csv`；
- 各模式目录下的中间汇总文件，可用于断点续跑和完整性检查。
