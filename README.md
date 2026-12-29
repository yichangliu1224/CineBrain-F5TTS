# CineBrain · F5-TTS

本项目整理了同一组四秒语音重建实验的 EEG、听觉 ROI fMRI、EEG + fMRI 三条路径。三种模型共用 `run.py`，所有评估共用 `evaluate.py`。在项目根目录执行下方命令，无需安装另一个 F5-TTS 工程。

**本包只含代码、配置、依赖说明和测试。** 数据索引、音频、脑信号、预训练权重、微调权重和历史结果均需另行准备。下文的文件树为放置示意。

## 1. 找到对应实验

| 输入 | 命令参数 | 配置前缀 | 当前推理默认步数 | 历史 ddl_log | 历史 final_log |
|---|---|---|---:|---:|---:|
| EEG | `eeg` | `final_eeg02` | 15,000 | 15,000 | 50,000 |
| 听觉 ROI fMRI | `fmri` | `final_fmria` | 35,000 | 30,000 | 50,000 |
| EEG + fMRI | `brain` | `final_brain_fmria_eeg02` | 10,000 | 20,000 | 50,000 |

历史步数来自 sub_0001 的脚本和日志名，仅用于定位实验。用 `--step` 明确选择新训练生成的 checkpoint。旧权重未随包提供。

- [公共配置](src/f5_tts/configs/common.yaml) 定义网络、优化器和音频参数。[六个实验配置](src/f5_tts/configs/) 保存各自的实验名、训练初始化路径或推理步数。
- [训练与推理入口](src/f5_tts/train/) 沿用 `train_storytelling_{eeg,fmri,brain}_clip.py` 和 `infer_storytelling_{eeg,fmri,brain}_clip.py`。由根目录启动器传入已解析的配置和索引。
- [模型](src/f5_tts/model/) 中 `cfm_*_clip.py` 包含脑信号编码器、对比学习和流匹配。`backbones/dit_*.py` 是三个 DiT 骨干。训练循环和测试生成分别在 `trainer_*_clip.py` 与 `infer_*_clip.py`。
- [评估](metrics/) 对三种模型使用相同的音频和文本配对规则。另保留了 [早期指标函数](metrics/extra/)，包括 PSNR、KL、Pearson 和不同版本的 RMSE。

## 2. 环境和离线验证

完整实验按 Linux、Python 3.10、单进程单张 CUDA GPU 组织。原训练环境使用 PyTorch 2.3.0 + CUDA 11.8。下例中的 Python 环境相互独立，先在项目根目录设置路径。

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install torch==2.3.0 torchaudio==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu118
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python run.py train brain --plan
.venv/bin/python run.py infer eeg --subject 5 --step 15000 --plan
```

`--plan` 只解析配置。测试用临时合成样本、缩小的网络和替身组件，不需要访问服务器。完整实验需要后续准备的文件。默认关闭 W&B 日志，单机直接运行 Python 即可。

需要重新转录时，在另一个环境中安装 Whisper，并确保系统能运行 `ffmpeg`。已有转录文本时可以跳过此环境。

```bash
python3.10 -m venv .venv-asr
.venv-asr/bin/python -m pip install torch==2.6.0
.venv-asr/bin/python -m pip install -r requirements-asr.txt
ffmpeg -version
```

## 3. 数据与权重接口

默认根目录是项目里的 `data/`、`pretrained/`、`runs/`。也可使用三个环境变量，或者逐次指定 `--data`、`--weights`、`--output`。相对参数按当前工作目录解释。

```text
data/
  brain_data/
    sub_0001_train_fmria_eeg02.json
    sub_0001_test_fmria_eeg02.json
  audio_data/audio_wav/<六位编号>.wav
  eeg_data/sub_0001/eeg_02/<窗口编号>.npy
  fMRI_Storytelling/BingeBrain/sub_0001/audio/<窗口编号>.npy
pretrained/
  F5TTS_Base/model_1200000.pt
  vocos-mel-24khz/config.yaml
  vocos-mel-24khz/pytorch_model.bin
runs/
  sub_0001/<eeg|fmri|brain>/
    settings.yaml
    model_<step>.pt
    samples/
    test_samples_<step>/
```

- 索引为 JSON 数组，保留原始顺序。每条含 `audio_path`、`duration`（4）、训练用 `txt`，以及当前模态对应的 `eeg_paths` 或 `fmri_paths`。联合模型需要两组路径。每组包含按时间顺序排列的五个窗口。
- `--index` 可以指定其他位置的单份索引。相对样本路径以数据根目录为基准。遇到旧绝对路径时，程序从 `audio_data`、`eeg_data` 或 `fMRI_Storytelling` 目录名开始映射到新根目录，原索引不写回。其他绝对路径按原值解析。
- 使用已预处理的 NPY 文件。EEG 取前 64 个通道，输入形状为 `[5,64,800]`。听觉 ROI 为 `[5,10850]`。音频混为单声道并重采样至 24 kHz，目标 Mel 形状为 `[100,376]`。本版不包含原始扫描数据预处理、解包或索引重建。
- 两名已检查的被试均为 4,860 条训练和 540 条测试样本。sub_0005 的后半段音频编号有跳转，务必按该被试原索引读取。输出 ID 是测试索引的零基行号。
- 训练读取带 `ema_model_state_dict` 的 F5 Base PT 文件。CLIP 默认采用 OpenCLIP ViT-H-14 的 `laion2b_s32b_b79k` 权重标签。离线训练用 `--clip /path/to/open_clip_pytorch_model.bin` 指定兼容的本地文件，否则 OpenCLIP 可能访问网络。推理只需要已训练模型、Vocos 及测试输入。

## 4. 检查、训练、测试

示例路径可替换成目标服务器上的目录。下列命令不会自动连接原服务器。

```bash
export CINE_DATA=/path/to/data
export CINE_WEIGHTS=/path/to/pretrained
export CINE_OUTPUT=/path/to/runs
PY=.venv/bin/python

$PY run.py train eeg   --subject 1 --check
$PY run.py train fmri  --subject 1 --check
$PY run.py train brain --subject 1 --check
```

`--check` 检查索引、文件路径、窗口数量和必需权重文件是否存在。它不检查权重内容、CLIP 缓存或采集时间同步。检查通过后再运行完整实验。以下三条为独立训练命令，按需分别执行。

```bash
CUDA_VISIBLE_DEVICES=0 $PY run.py train eeg   --subject 1
CUDA_VISIBLE_DEVICES=0 $PY run.py train fmri  --subject 1
CUDA_VISIBLE_DEVICES=0 $PY run.py train brain --subject 1
```

训练默认 300 epochs，batch size 8，预热 2,000 次更新。脑编码器学习率为 0.0001，DiT 为 0.000075。每 1,000 步生成预览，每 5,000 步保存 checkpoint，并在结束时保存最后一步。默认保留全部 checkpoint，含模型和优化器状态，长训练前需要预估磁盘空间。可在公共配置调整 `keep_last_n_checkpoints`，注意保留目标步数。出现非有限损失时中止，避免覆盖有效结果。

按历史 ddl_log 的三个步数演示推理。测试按索引顺序生成 `<id>_gen.wav`、`<id>_gt.wav`。若只检查路径，可在推理命令尾部附加 `--check`。

```bash
CUDA_VISIBLE_DEVICES=0 $PY run.py infer eeg   --subject 1 --step 15000
CUDA_VISIBLE_DEVICES=0 $PY run.py infer fmri  --subject 1 --step 30000
CUDA_VISIBLE_DEVICES=0 $PY run.py infer brain --subject 1 --step 20000
```

自定义模型用 `--checkpoint /path/to/model_20000.pt` 替代 `--step`。训练从基础权重初始化，不自动续训。为防止混入旧输出，训练目录或目标测试目录非空时会停止。需要重复推理时同时使用 `--checkpoint` 和新的 `--output`。可通过 `--workers 0` 调试数据加载，或用 `--batch-size` 调整批量。改变批量或随机状态可能影响历史数值。

## 5. 计算六项指标

以下以联合模型 20k 为例。另两种模型只需修改 `WAV`。每组使用独立输出目录。

```bash
WAV="$CINE_OUTPUT/sub_0001/brain/test_samples_20000"
REPORT="$WAV/metrics"
$PY evaluate.py acoustic --wav "$WAV" --output "$REPORT" --expected 540
.venv-asr/bin/python evaluate.py asr --wav "$WAV" --output "$WAV/text" --expected 540
$PY evaluate.py text --gt "$WAV/text" --gen "$WAV/text" --output "$REPORT" --expected 540
```

- `acoustic` 计算 LSD、MCD、SSIM、RMSE。加 `--plots` 保存 Mel 图。GT 是真实 Mel 经 Vocos 解码得到的音频。采样把参考音频条件置零，保留真实长度，使用 32 步求解和 CFG 2.0。训练文本仅用于 CLIP 监督。
- LSD 在 log10 幅度谱上计算。MCD 对每段的 13 维 MFCC 矩阵独立归一化到 [-1, 1]，沿用原公式，避免直接与其他论文中的 dB MCD 比较。SSIM 使用幅度谱，RMSE 使用归一化 Mel。遇到常量信号导致归一化无定义时会报出样本 ID。
- `asr` 默认使用英语 Whisper Turbo 转录配对音频。可用 `--model` 指定本地 Whisper PT 文件，默认标签在缓存缺失时会触发下载。原历史脚本仅转录生成音频，已有匹配的 GT 文本时加 `--gen-only`。
- `text` 从指定的两个目录读取 `<id>_gt.txt` 和 `<id>_gen.txt`，按每条样本计算 WER/CER 后取算术平均。若复核历史结果，优先指定原实验的 GT 目录。新转录的 GT 与历史参考文本可能有差异。不同被试的 GT 不可混用。
- CSV 保存逐样本结果，JSON 保存样本数、来源和均值。重复运行会更新同名报告。`--expected 540` 强制检查 0 至 539 的完整配对。小样本验证可改为对应数量。
- 旧 `metrics/extra/compute_cer*.py` 实际调用的是 WER，仅保留供历史核查。正式 CER 使用 [get_metrics.py](metrics/get_metrics.py) 中的 `jiwer.cer`。

## 6. 来源与验证边界

来源为 ds_l20 上 F5-fmriTS 工作目录的三组 final 实验及 Eval_stage 评估代码。保留了原 MIT 许可。[源文件哈希](SOURCE_SHA256.txt) 记录读取时的 45 个上游输入，供后续定位版本。该清单针对整理前的文件，不能直接用于校验本地改写后的文件。原项目含 Git 未跟踪代码，单独检出上游提交无法恢复这些实验。

本地版本把路径、检查和启动逻辑集中到根目录，去掉服务器目录切换及自动执行的历史命令。单模态只加载对应信号。训练初始化显式检查 F5 骨干，推理加载时去除仅训练使用的 CLIP 参数并严格检查模型参数。原训练曾出现非有限损失，增加了相应检查。早期 Fusion、视听联合 ROI、其他 EEG 预处理分支不属于这三组 final 预设。

本地验证使用 macOS CPU 和 Python 3.12。三条路径分别用两条合成样本完成缩小模型的一次训练更新、预览、保存、重载和测试生成。测试替代了基础权重、CLIP、Vocos 和 Whisper。另验证了声学指标、文本指标、配对失败、配置选择和路径映射。尚未用真实权重或 CineBrain 样本执行完整 GPU 实验，也未验证重现历史分数。
