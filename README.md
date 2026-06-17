# FFT 音频频谱分析仪（课程设计）

基于**自主实现**的基-2 FFT，完成音频分帧加窗、频谱分析与 PyQt 实时可视化。

---

## 环境要求

| 项目 | 要求 |
|------|------|
| Python | 3.9 及以上 |
| 操作系统 | Windows / macOS / Linux |
| 硬件 | 声卡（GUI 播放与麦克风采集需要） |
| 包管理 | 推荐 [Miniconda](https://docs.conda.io/en/latest/miniconda.html) 或 Anaconda |

主要依赖见 `requirements.txt`：numpy、scipy、matplotlib、PyQt5、pyqtgraph、sounddevice、soundfile。

---

## 安装

### 1. 克隆或下载项目

```powershell
cd "c:\Users\39905\Desktop\开发库\FFT"
```

（将路径替换为你本机上的实际项目目录。）

### 2. 创建 Conda 虚拟环境

```powershell
# 创建名为 fft-analyzer 的环境（Python 3.9，与项目要求一致）
conda create -n fft-analyzer python=3.9 -y

# 激活环境（每次打开新终端都需要先执行）
conda activate fft-analyzer
```

激活成功后，命令行前缀会显示 `(fft-analyzer)`。

### 3. 在环境内安装依赖

```powershell
# 确保已激活 conda 环境
conda activate fft-analyzer

# 进入项目目录
cd "c:\Users\39905\Desktop\开发库\FFT"

# 安装 Python 包
pip install -r requirements.txt
```

> **说明**：PyQt5、sounddevice 等通过 pip 安装即可；无需额外 conda channel。

### 4. 验证安装

```powershell
python -c "import numpy, scipy, matplotlib, PyQt5, pyqtgraph, sounddevice, soundfile; print('依赖安装成功')"
```

无报错即表示环境就绪。

---

## 快速开始

以下命令均需在**已激活的 conda 环境**中、**项目根目录**下执行。

### 推荐：首次运行一键准备

```powershell
conda activate fft-analyzer
cd "c:\Users\39905\Desktop\开发库\FFT"

# 生成测试音频 + FFT 验证图 + 离线分析图
python prepare_submission.py
```

执行完成后会生成：

- `audio_samples/` — 测试用 wav（440 Hz 单音、双音等）
- `results/` — 实验截图（供报告引用）

### 启动图形界面（主程序）

```powershell
python gui.py
```

---

## 使用说明

### 统一入口 `main.py`

```powershell
python main.py gui                              # 启动实时频谱 GUI
python main.py validate                         # FFT 正确性验证
python main.py prepare                          # 一键生成提交材料
python main.py gen-audio                        # 仅生成测试 wav
python main.py gen-audio --out-dir my_audio     # 指定输出目录
python main.py analyze audio_samples/A4_440Hz.wav
python main.py analyze audio_samples/A4_440Hz.wav --window rectangular
```

### 各脚本单独运行

| 命令 | 功能 | 输出 |
|------|------|------|
| `python generate_test_audio.py` | 生成合成测试音频 | `audio_samples/*.wav` |
| `python validation.py` | 正弦/方波与 numpy.fft 对比 | `results/*_spectrum.png` |
| `python analyze_audio.py <wav路径>` | 离线分帧加窗频谱分析 | `results/*_analysis.png` |
| `python gui.py` | 实时波形 + 频谱可视化 | 弹出 GUI 窗口 |
| `python prepare_submission.py` | 上述步骤合并执行 | `audio_samples/` + `results/` |

#### 离线分析可选参数

```powershell
python analyze_audio.py audio_samples/A4_440Hz.wav --window hamming --frame 2048 --out results
```

- `--window`：`hamming`（默认）或 `rectangular`
- `--frame`：FFT 点数，默认 2048
- `--out`：图像输出目录

#### FFT 验证可选参数

```powershell
python validation.py --fs 16000 --duration 1.0 --out-dir results
```

---

### GUI 操作指南

1. **打开音频**：点击「打开音频」，选择 wav / flac / ogg 等文件。  
   建议先试：`audio_samples/A4_440Hz.wav`

2. **播放**：点击「播放」，音频从扬声器输出，同时刷新时域波形与频谱。  
   再次点击变为「停止」。

3. **暂停 / 继续**：播放过程中可暂停，频谱停止更新但不重置播放位置。

4. **麦克风**：点击「麦克风」开始实时采集；与文件播放互斥，不能同时使用。

5. **窗函数**：下拉选择「汉明窗」或「矩形窗」。

6. **频率轴**：点击「频率轴: 线性」可在**线性**与**对数**刻度间切换。

7. **主峰标注**：界面底部显示当前帧幅度最大的前 3 个频率（Hz）。

---

## 项目结构

| 文件 | 说明 |
|------|------|
| `fft_core.py` | 自定义基-2 FFT（蝶形运算、补零） |
| `signal_processing.py` | 分帧、汉明/矩形窗、幅度谱、主峰检测 |
| `validation.py` | 合成信号验证（仅此脚本调用 numpy.fft） |
| `analyze_audio.py` | 离线频谱分析与出图 |
| `gui.py` | PyQt5 实时分析仪界面 |
| `generate_test_audio.py` | 生成测试 wav |
| `prepare_submission.py` | 一键生成提交用音频与截图 |
| `main.py` | 命令行统一入口 |
| `设计报告.md` | 完整设计报告（原理、实验、总结） |
| `课设题目.md` | 课程设计要求 |

---

## 课设功能对应

- **FFT 实现**：`fft_core.fft_radix2`，输入自动补零至 \(2^k\)
- **算法验证**：`validation.py`，正弦波 440/1000 Hz、方波 200 Hz
- **频谱分析**：分帧、汉明/矩形窗、幅度谱、主峰标注
- **实时 GUI**：时域波形 + 频域频谱、扬声器播放、麦克风、线性/对数轴、窗函数切换

详细原理与实验分析见 [设计报告.md](设计报告.md)。

---

## 常见问题

### `conda: 无法识别` 或找不到命令

请先安装 [Miniconda](https://docs.conda.io/en/latest/miniconda.html)，安装时勾选「添加到 PATH」，或从开始菜单打开 **Anaconda Prompt** 再执行命令。

### `pip install` 很慢或失败

可尝试国内镜像：

```powershell
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### GUI 无法启动 / 缺少 PyQt5

```powershell
conda activate fft-analyzer
pip install PyQt5 pyqtgraph
```

### 播放或麦克风无声音

- 检查系统默认播放/录音设备是否正常
- Windows 需在「隐私 → 麦克风」中允许应用访问麦克风
- 确认 `sounddevice` 已安装：`pip show sounddevice`

### 没有 `audio_samples` 目录

```powershell
python generate_test_audio.py
# 或
python prepare_submission.py
```

### 每次新开终端都要激活环境

```powershell
conda activate fft-analyzer
```

可将此命令写入日常启动脚本，或在 IDE 中将解释器指向该 conda 环境。

### 退出 Conda 环境

```powershell
conda deactivate
```

---

## 演示视频（可选）

运行 GUI 后录屏即可：

```powershell
conda activate fft-analyzer
python gui.py
```

打开 `audio_samples/A4_440Hz.wav` → 点击播放 → 录制扬声器出声与实时频谱变化。

---

*课程设计 — 数字信号处理 / 基于 FFT 的音频信号频谱分析仪*
