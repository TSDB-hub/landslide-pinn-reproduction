# 实验室工作站环境部署指南

本指南用于在实验室工作站部署本项目的核心复现环境。默认目标平台为：

- Ubuntu/Linux x86_64
- NVIDIA GPU
- Conda 或 Miniconda
- Python 3.11
- TensorFlow 2.16.1 / Keras 3

如果工作站是 Windows，请优先使用 WSL2；TensorFlow 2.11 以后不再支持
Windows 原生环境的 NVIDIA GPU。

Windows 11 + RTX 4080 的专用步骤见
[`WINDOWS11_WSL2_SETUP.md`](WINDOWS11_WSL2_SETUP.md)。

## 0. 部署原则

1. 不要在系统 Python 或 Conda `base` 环境中安装依赖。
2. 不需要自行安装完整 CUDA Toolkit，先使用
   `tensorflow[and-cuda]` 提供的环境内 CUDA/cuDNN 库。
3. 系统层只需要存在可用的 NVIDIA 驱动。
4. 不要同时加载工作站的 CUDA module 和 pip CUDA 库，除非 GPU 检测失败后明确需要排障。
5. 所有命令都在项目根目录执行。

## 1. 检查工作站

登录工作站后执行：

```bash
uname -a
uname -m
nvidia-smi
df -h .
```

预期结果：

- `uname -m` 输出 `x86_64`。
- `nvidia-smi` 能显示 GPU 名称、驱动版本和显存。
- NVIDIA 驱动建议不低于 `525.60.13`。
- 至少预留 15 GB 磁盘空间，建议 20 GB 以上。

`nvidia-smi` 右上角显示的 `CUDA Version` 是驱动能够支持的最高 CUDA
版本，不等于系统已经安装了对应 CUDA Toolkit。

如果 `nvidia-smi` 不存在、报错或看不到 GPU，先联系工作站管理员处理驱动。
这一步不能通过 Python 环境解决。

## 2. 进入项目目录

将完整项目传到工作站，然后进入项目根目录。例如：

```bash
cd ~/projects/山体滑坡论文复现
pwd
ls
```

应看到：

```text
README.md
environment-gpu.yml
requirements-gpu.txt
scripts/
src/
data/
paper/
```

验证论文、数据和官方源码没有在传输中损坏：

```bash
sha256sum -c SOURCE_MANIFEST.sha256
```

每一项都应显示 `OK`。若某项失败，重新传输对应文件，不要继续训练。

## 3. 准备 Conda

检查 Conda：

```bash
conda --version
```

如果工作站使用环境模块，可能需要先执行：

```bash
module avail
module load miniconda
```

具体模块名称以工作站为准。若 Conda 未安装且个人账户允许安装，可以安装
Miniconda；否则请管理员提供。

确认 Conda 可用后，不要加载 CUDA 模块：

```bash
module list
```

如果列表中已有 `cuda` 或 `cudnn`，建议先卸载：

```bash
module unload cuda
module unload cudnn
```

模块名称可能带版本号，例如 `cuda/12.3`。

## 4. 创建 GPU 环境

在项目根目录执行：

```bash
conda env create -f environment-gpu.yml
conda activate landslide-pinn
```

确认当前解释器属于新环境：

```bash
which python
python --version
python -m pip --version
```

预期：

- Python 为 `3.11.x`。
- `which python` 路径中包含 `envs/landslide-pinn`。

检查依赖冲突：

```bash
python -m pip check
```

预期输出：

```text
No broken requirements found.
```

如果环境创建过程被网络中断，删除后重新创建：

```bash
conda deactivate
conda env remove -n landslide-pinn
conda env create -f environment-gpu.yml
conda activate landslide-pinn
```

## 5. 验证 TensorFlow

检查版本：

```bash
python -c "import tensorflow as tf; print('TensorFlow:', tf.__version__); print('Keras:', tf.keras.__version__)"
```

预期 TensorFlow 为 `2.16.1`。

检查 GPU：

```bash
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

正确结果类似：

```text
[PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]
```

再执行一个 GPU 运算：

```bash
python - <<'PY'
import tensorflow as tf

print("TensorFlow:", tf.__version__)
print("GPUs:", tf.config.list_physical_devices("GPU"))
with tf.device("/GPU:0"):
    a = tf.random.normal((2048, 2048))
    b = tf.random.normal((2048, 2048))
    c = tf.matmul(a, b)
print("Result:", c.shape, float(tf.reduce_mean(c)))
PY
```

运行时另开终端执行：

```bash
watch -n 1 nvidia-smi
```

应能看到 Python 进程和显存占用。

## 6. GPU 无法识别时

### 情况 A：TensorFlow 能导入，但 GPU 列表为空

先确认：

```bash
nvidia-smi
python -m pip show tensorflow
python -m pip list | grep -E 'tensorflow|nvidia|cuda|cudnn'
```

确保安装的是 `tensorflow[and-cuda]==2.16.1` 所带依赖，而不是意外安装了
`tensorflow-cpu`：

```bash
python -m pip uninstall -y tensorflow tensorflow-cpu tensorflow-intel
python -m pip install --no-cache-dir "tensorflow[and-cuda]==2.16.1"
```

重新验证 GPU。

### 情况 B：提示找不到 CUDA 动态库或 `ptxas`

TensorFlow 官方给出的环境内修复方式如下：

```bash
pushd "$(dirname "$(python -c 'import tensorflow; print(tensorflow.__file__)')")"
ln -svf ../nvidia/*/lib/*.so* .
popd

ln -sf "$(find "$(dirname "$(dirname "$(python -c \
  'import nvidia.cuda_nvcc; print(nvidia.cuda_nvcc.__file__)')")")"/*/bin/ \
  -name ptxas -print -quit)" "$CONDA_PREFIX/bin/ptxas"
```

然后重新执行：

```bash
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

### 情况 C：驱动版本过低

若 `nvidia-smi` 显示的驱动低于 `525.60.13`，不要在个人 Conda 环境里尝试
升级驱动。驱动属于系统层，应联系管理员。

### 情况 D：系统 CUDA 与 pip CUDA 冲突

检查：

```bash
echo "$LD_LIBRARY_PATH"
module list
```

先卸载 CUDA/cuDNN 模块，重新激活环境：

```bash
module unload cuda
module unload cudnn
conda deactivate
conda activate landslide-pinn
```

不要一开始就在 `LD_LIBRARY_PATH` 中手工追加多个 CUDA 版本。

## 7. 执行项目预检

GPU检测通过后，在项目根目录运行：

```bash
python scripts/preflight.py --require-gpu
```

它会完成：

1. 读取真实 GeoPackage 数据。
2. 抽取 1,024 条样本。
3. 构建完整物理嵌入网络。
4. 训练 1 个 epoch。
5. 保存并重新加载 `best.weights.h5`。
6. 计算黏聚力、摩擦角、安全系数、临界加速度和易发性。
7. 检查输出是否存在 NaN 或无穷值。

成功时最后会输出：

```json
{
  "status": "ok",
  "tensorflow": "2.16.1",
  "devices": {
    "gpu": ["/physical_device:GPU:0"]
  }
}
```

同时生成：

```text
outputs/preflight/preflight.json
outputs/preflight/checkpoint/best.weights.h5
```

只有这一步通过后才开始长时间实验。

## 8. 小规模训练检查

先运行 3 个 epoch，检查完整输出链：

```bash
python scripts/train.py \
  --epochs 3 \
  --batch-size 128 \
  --output outputs/smoke_main
```

应生成：

```text
outputs/smoke_main/
├── run_config.json
├── model_summary.txt
├── checkpoint/
│   ├── best.weights.h5
│   └── history.csv
├── test_metrics.json
├── test_predictions.csv
└── all_products.csv
```

检查指标文件：

```bash
cat outputs/smoke_main/test_metrics.json
```

3轮训练的指标不用于论文比较，这一步只检查流程。

## 9. 核心复现

建议使用 `tmux`，避免SSH断开导致训练终止：

```bash
tmux new -s landslide-pinn
conda activate landslide-pinn
cd ~/projects/山体滑坡论文复现
```

### 9.1 主模型

```bash
PYTHONUNBUFFERED=1 python scripts/train.py \
  --epochs 100 \
  --batch-size 128 \
  --seed 42 \
  --output outputs/main_seed42 \
  2>&1 | tee outputs/main_seed42.log
```

### 9.2 随机十折交叉验证

```bash
PYTHONUNBUFFERED=1 python scripts/cross_validate.py \
  --mode random \
  --folds 10 \
  --epochs 100 \
  --batch-size 128 \
  --seed 42 \
  --output outputs/cv_random \
  2>&1 | tee outputs/cv_random.log
```

### 9.3 空间十折交叉验证

```bash
PYTHONUNBUFFERED=1 python scripts/cross_validate.py \
  --mode spatial \
  --folds 10 \
  --epochs 100 \
  --batch-size 128 \
  --seed 42 \
  --output outputs/cv_spatial \
  2>&1 | tee outputs/cv_spatial.log
```

### 9.4 岩土参数 Bootstrap

Bootstrap 最耗时，应最后运行：

```bash
PYTHONUNBUFFERED=1 python scripts/bootstrap_geotechnical.py \
  --runs 50 \
  --sample-fraction 0.5 \
  --epochs 50 \
  --batch-size 128 \
  --seed 42 \
  --output outputs/bootstrap \
  2>&1 | tee outputs/bootstrap.log
```

从 `tmux` 暂时退出但保持任务运行：

```text
Ctrl+B，然后按 D
```

重新连接：

```bash
tmux attach -t landslide-pinn
```

## 10. 显存不足

如果出现 `ResourceExhaustedError` 或 OOM，按顺序降低批量大小：

```text
128 -> 64 -> 32 -> 16
```

例如：

```bash
python scripts/train.py --epochs 100 --batch-size 32 --output outputs/main_seed42
```

该模型参数量不大，正常情况下 32 或 128 都应可运行。

若工作站有多个 GPU，指定其中一张：

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/preflight.py --require-gpu
```

正式训练也使用同样前缀。

## 11. 保存环境信息

预检通过后记录环境，便于课程论文复现说明：

```bash
mkdir -p outputs/environment
nvidia-smi > outputs/environment/nvidia-smi.txt
python --version > outputs/environment/python-version.txt
python -m pip freeze > outputs/environment/pip-freeze.txt
conda env export --no-builds > outputs/environment/conda-environment.yml
```

建议同时记录工作站CPU、内存和操作系统：

```bash
lscpu > outputs/environment/lscpu.txt
free -h > outputs/environment/memory.txt
cat /etc/os-release > outputs/environment/os-release.txt
```

## 12. 部署完成判据

必须同时满足以下条件：

- `sha256sum -c SOURCE_MANIFEST.sha256` 全部为 `OK`。
- `python -m pip check` 无依赖冲突。
- TensorFlow版本为 `2.16.1`。
- `tf.config.list_physical_devices("GPU")` 非空。
- `scripts/preflight.py --require-gpu` 返回 `"status": "ok"`。
- 3轮 `smoke_main` 训练生成全部指标和预测文件。

满足后，工作站环境即可用于核心复现。
