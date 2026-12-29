"""Original Eval_stage formulas. MCD uses separate min-max scaling of each MFCC matrix."""

import librosa
import numpy as np
from skimage.metrics import structural_similarity as ssim
from sklearn.metrics import mean_squared_error

n_fft = 1024
hop_length = 256
win_length = 1024
n_mels = 100
target_sample_rate = 24000


# 归一化 [0,1]
def normalize_min_max(data):
    data_min = np.min(data)
    data_max = np.max(data)
    return (data - data_min) / (data_max - data_min)


# 归一化 [-1,1]
def normalize_neg_pos(data):
    data_min = np.min(data)
    data_max = np.max(data)
    return 2 * ((data - data_min) / (data_max - data_min)) - 1


# 计算 Log Spectral Distance
def compute_log_spectral_distance(ref, deg, n_fft=n_fft, hop_length=hop_length, win_length=win_length):
    ref_spec = np.abs(librosa.stft(ref, n_fft=n_fft, hop_length=hop_length, win_length=win_length))
    deg_spec = np.abs(librosa.stft(deg, n_fft=n_fft, hop_length=hop_length, win_length=win_length))
    log_ref = np.log10(ref_spec + 1e-10)
    log_deg = np.log10(deg_spec + 1e-10)
    lsd = np.mean(np.sqrt(np.mean((log_ref - log_deg) ** 2, axis=0)))
    return lsd


# 计算 MCD （归一化）
def compute_mcd(
    ref, deg, sr=target_sample_rate, n_mfcc=13, n_fft=n_fft, hop_length=hop_length, win_length=win_length
):
    ref_mfcc = librosa.feature.mfcc(
        y=ref, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length, win_length=win_length
    )
    deg_mfcc = librosa.feature.mfcc(
        y=deg, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length, win_length=win_length
    )
    ref_mfcc = normalize_neg_pos(ref_mfcc)
    deg_mfcc = normalize_neg_pos(deg_mfcc)
    mcd = np.mean(np.sqrt(2 * np.sum((ref_mfcc - deg_mfcc) ** 2, axis=0)))
    return mcd


# 计算 SSIM
def compute_ssim(ref, deg, n_fft=n_fft, hop_length=hop_length, win_length=win_length):
    ref_spec = np.abs(librosa.stft(ref, n_fft=n_fft, hop_length=hop_length, win_length=win_length))
    deg_spec = np.abs(librosa.stft(deg, n_fft=n_fft, hop_length=hop_length, win_length=win_length))
    return ssim(ref_spec, deg_spec, data_range=ref_spec.max() - ref_spec.min())


# 计算 Mel 频谱图
def compute_mel_spectrogram(y, sr, n_fft, hop_length, win_length, n_mels):
    # 计算Mel频谱图
    mel_spectrogram = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, win_length=win_length, n_mels=n_mels
    )
    # 转换为对数刻度（dB）
    mel_spectrogram_db = librosa.power_to_db(mel_spectrogram, ref=np.max)
    # 归一化处理
    mel_spectrogram_db = normalize_min_max(mel_spectrogram_db)
    return mel_spectrogram_db


# 计算 RMSE
def calculate_rmse(mel1, mel2):
    if mel1.shape != mel2.shape:
        raise ValueError("两个Mel频谱图的形状不一致！")
    mse = mean_squared_error(mel1.flatten(), mel2.flatten())
    rmse = np.sqrt(mse)
    return rmse


def acoustic(folder, output, expected=None, plots=False):
    from pathlib import Path

    from .pairs import pairs, report

    rows = []
    for idx, gt, gen in pairs(folder, folder, "wav", expected):
        ref, _ = librosa.load(gt, sr=target_sample_rate)
        deg, _ = librosa.load(gen, sr=target_sample_rate)
        if ref.shape != deg.shape or ref.size == 0:
            raise ValueError(f"Unmatched audio length at ID {idx}")
        with np.errstate(divide="raise", invalid="raise"):
            try:
                mels = [
                    compute_mel_spectrogram(y, target_sample_rate, n_fft, hop_length, win_length, n_mels)
                    for y in (ref, deg)
                ]
                rows.append(
                    dict(
                        id=idx,
                        LSD=compute_log_spectral_distance(ref, deg),
                        MCD=compute_mcd(ref, deg),
                        SSIM=compute_ssim(ref, deg),
                        RMSE=calculate_rmse(*mels),
                    )
                )
            except FloatingPointError as e:
                raise ValueError(f"Undefined normalization at ID {idx}, check silent/constant signals") from e
        if plots:
            import librosa.display as display
            import matplotlib.pyplot as plt

            dest = Path(output) / "mel"
            dest.mkdir(parents=True, exist_ok=True)
            for label, mel in zip(("gt", "gen"), mels):
                fig, ax = plt.subplots(figsize=(10, 4))
                im = display.specshow(
                    mel, sr=target_sample_rate, hop_length=hop_length, x_axis="time", y_axis="mel", ax=ax
                )
                fig.colorbar(im, ax=ax)
                ax.set_title(f"{idx} {label} | normalized Mel")
                fig.savefig(dest / f"{idx}_{label}_mel.png", bbox_inches="tight")
                plt.close(fig)
    return report(rows, output, "acoustic", str(Path(folder).resolve()))
