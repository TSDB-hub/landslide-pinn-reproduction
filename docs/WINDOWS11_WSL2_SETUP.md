# Windows 11 + RTX 4080 部署指南

本项目使用 TensorFlow 2.16.1。TensorFlow 2.10 是最后一个支持 Windows
原生 NVIDIA GPU 的版本，因此 Windows 11 工作站必须通过 WSL2 运行核心复现。

RTX 4080 可以使用该方案。

## 先判断现有 Conda 在哪里

在 Windows PowerShell 中执行：

```powershell
where.exe conda
wsl -l -v
```

然后进入 Ubuntu：

```powershell
wsl
```

在 WSL2 Ubuntu 中执行：

```bash
which conda
conda --version
```

判断：

- Windows PowerShell 能找到 Conda，但 Ubuntu 中找不到：这是 Windows 版
  Conda，不能直接用于 WSL2，需要在 Ubuntu 中另外安装 Linux 版 Miniconda。
- Ubuntu 中能执行 `conda --version`：可以直接跳到“创建项目环境”。
- `wsl -l -v` 没有 Ubuntu 或版本为 1：先安装或升级 WSL2。

## 1. 检查和安装 WSL2

以管理员身份打开 Windows PowerShell：

```powershell
wsl --status
wsl -l -v
```

如果尚未安装：

```powershell
wsl --install -d Ubuntu-22.04
```

安装完成后重启 Windows，首次启动 Ubuntu 时设置 Linux 用户名和密码。

更新 WSL：

```powershell
wsl --update
wsl --shutdown
```

确认 Ubuntu 使用 WSL2：

```powershell
wsl -l -v
```

如果 Ubuntu 显示版本 1：

```powershell
wsl --set-version Ubuntu-22.04 2
```

实际发行版名称以 `wsl -l -v` 的输出为准。

## 2. 检查 Windows NVIDIA 驱动

在 Windows PowerShell 中运行：

```powershell
nvidia-smi
```

TensorFlow 2.16.1 的 WSL GPU 环境要求 NVIDIA 驱动至少为 `528.33`。RTX
4080 建议安装当前稳定版 NVIDIA Studio Driver 或 Game Ready Driver。

只安装 Windows NVIDIA 驱动。不要在 WSL Ubuntu 中安装 Linux NVIDIA
显示驱动。

进入 Ubuntu 后再次检查：

```powershell
wsl
```

```bash
nvidia-smi
```

Ubuntu 中也应能看到 RTX 4080。

如果 Windows 中可以看到、Ubuntu 中看不到，先执行：

```powershell
wsl --update
wsl --shutdown
```

然后重新进入 Ubuntu。

## 3. 在 WSL2 安装 Miniconda

如果 Ubuntu 内已经能运行 `conda --version`，跳过本节。

在 Ubuntu 中执行：

```bash
sudo apt update
sudo apt install -y wget git build-essential

cd /tmp
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh
```

安装过程中：

1. 阅读并接受许可证。
2. 默认安装到 `~/miniconda3` 即可。
3. 询问是否初始化 Conda 时选择 `yes`。

关闭并重新打开 Ubuntu，或者执行：

```bash
source ~/.bashrc
conda --version
```

注意：Windows 版 Conda 与 WSL2 Linux 版 Conda 是两套独立程序，这是正常的。

## 4. 将项目放到 WSL Linux 文件系统

训练项目建议放在：

```text
/home/<Linux用户名>/projects/山体滑坡论文复现
```

不要长期从 `/mnt/c/`、`/mnt/d/` 直接训练。Windows 挂载盘的小文件读写和
检查点保存通常比 WSL Linux 文件系统慢。

先建立目录：

```bash
mkdir -p ~/projects
```

可以从 Windows 资源管理器打开：

```text
\\wsl$\Ubuntu-22.04\home\<Linux用户名>\projects
```

然后将整个项目文件夹复制进去。发行版名称以 `wsl -l -v` 为准。

也可以在 Ubuntu 中从 Windows 磁盘复制，例如：

```bash
cp -a "/mnt/d/山体滑坡论文复现" ~/projects/
cd ~/projects/山体滑坡论文复现
```

复制后核验：

```bash
pwd
ls
sha256sum -c SOURCE_MANIFEST.sha256
```

所有校验项都应为 `OK`。

## 5. 创建项目环境

在 WSL2 Ubuntu 的项目根目录执行：

```bash
cd ~/projects/山体滑坡论文复现
conda env create -f environment-gpu.yml
conda activate landslide-pinn
```

确认解释器：

```bash
which python
python --version
python -m pip check
```

预期：

- Python 为 3.11.x。
- 路径包含 `envs/landslide-pinn`。
- `pip check` 输出 `No broken requirements found.`。

如果环境名已存在：

```bash
conda env remove -n landslide-pinn
conda env create -f environment-gpu.yml
conda activate landslide-pinn
```

## 6. 验证 RTX 4080

```bash
python -c "import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices('GPU'))"
```

预期包含：

```text
PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')
```

然后运行项目预检：

```bash
python scripts/preflight.py --require-gpu
```

成功标准：

```json
"status": "ok"
```

并且 GPU 列表非空。

## 7. 三轮冒烟训练

```bash
python scripts/train.py \
  --epochs 3 \
  --batch-size 128 \
  --output outputs/smoke_main
```

另开一个 Windows PowerShell 或 Ubuntu 终端监控 GPU：

```powershell
nvidia-smi -l 1
```

完成后应存在：

```text
outputs/smoke_main/test_metrics.json
outputs/smoke_main/all_products.csv
outputs/smoke_main/checkpoint/best.weights.h5
```

到这里，环境部署完成，可以开始100轮主模型复现。

## 不建议的方案

不要在 Windows 原生 Conda 中安装 `tensorflow==2.16.1` 后期待 RTX 4080 被
识别。Windows 原生安装只能使用CPU。

也不建议为了原生 Windows GPU 把项目降级到 TensorFlow 2.10。TensorFlow
2.10、旧版 Keras、CUDA 11.2 与当前项目的 Keras 3 接口不同，会引入额外兼容
问题。

